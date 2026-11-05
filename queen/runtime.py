"""Generation runtime: prefill → decode → periodic KV compression.

This is the loop every benchmark shares. Two methods are supported: QueEn and the
uncompressed Full-KV baseline.

Schedule
--------
    prefill (uncompressed, inside `with press(model)`)
    decode ...
    cache_len > target_size            -> FIRST compression: DynamicCache -> EvictCache
                                          (dense scoring over the whole prompt; this is
                                          also where QueEn seeds its question-query cache)
    every `compression_interval` new tokens
                                       -> sparse recompression in place on the EvictCache
    decode ...

After the first compression the model runs on a flattened, per-head-variable-length
cache, so attention is swapped to the varlen FlashAttention kernel for the rest of the
sequence and restored on exit.

Sampling on the compressed path is temperature-only multinomial (`softmax(logits / T)`),
with no top-p/top-k. The uncompressed Full-KV baseline uses `model.generate` with the
model-card sampling settings.
"""
from __future__ import annotations

import gc
from dataclasses import dataclass, field
from typing import List, Optional

import torch
from transformers.cache_utils import DynamicCache

from queen.attention import patch_model_attention, restore_model_attention

from queen.press import QueEnPress

__all__ = [
    "GenerationConfig",
    "GenerationResult",
    "build_press",
    "generate",
    "METHODS",
]

METHODS = ("queen", "fullkv")


@dataclass
class GenerationConfig:
    """Decoding settings.

    `temperature` drives the compressed path (temperature-only multinomial sampling).
    `top_p` / `top_k` / `min_p` apply only to the Full-KV baseline, which delegates to
    `model.generate`.
    """

    max_new_tokens: int = 32000
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0


@dataclass
class GenerationResult:
    text: str
    token_ids: List[int] = field(default_factory=list)
    prefill_len: int = 0
    n_compressions: int = 0
    final_cache_len: int = 0
    compression_ratio: float = 0.0


def build_press(
    method: str,
    *,
    refinement_recent_tokens: int = 32,
    window_reuse_size: int = 8,
    refinement_size: int = 32,
) -> Optional[QueEnPress]:
    """Instantiate the press for `method`, or return None for the Full-KV baseline.

    Parameters
    ----------
    refinement_recent_tokens
        How many freshly decoded tokens the driver hands back as the refinement source.
        The refinement builder truncates to `refinement_size`, so values above it do nothing.
    window_reuse_size
        Window-query pool size S.
    refinement_size
        Refinement length E: the observation-window tokens that query refinement re-forwards.

    Note
    ----
    `compression_ratio` MUST start at 0.0: prefill runs inside the press context and a
    non-zero init ratio perturbs prefill-time state. `generate` sets the real budget
    right before the first compression.
    """
    if method == "fullkv":
        return None
    if method != "queen":
        raise ValueError(f"unknown method {method!r} (expected one of {METHODS})")

    press = QueEnPress(
        compression_ratio=0.0,
        refinement_recent_tokens=refinement_recent_tokens,
    )
    press.refinement_size = refinement_size
    press.window_reuse_size = window_reuse_size
    return press


def _sample(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Temperature-only multinomial sampling, or greedy when `temperature <= 0`.

    Greedy is not a benchmark setting — it exists so equivalence tests can compare two
    implementations token by token without the RNG in the way.
    """
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    probs = torch.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def _stop_ids(model) -> List[int]:
    ids = model.generation_config.eos_token_id
    return ids if isinstance(ids, list) else [ids]


@torch.no_grad()
def _generate_fullkv(model, tokenizer, tokens, cfg: GenerationConfig) -> GenerationResult:
    out = model.generate(
        tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        top_k=cfg.top_k,
        min_p=cfg.min_p,
        max_new_tokens=cfg.max_new_tokens,
    )
    gen_ids = out[0, tokens.shape[1]:].tolist()
    return GenerationResult(
        text=tokenizer.decode(gen_ids, skip_special_tokens=True),
        token_ids=gen_ids,
        prefill_len=int(tokens.shape[1]),
        final_cache_len=int(out.shape[1]),
    )


@torch.no_grad()
def generate(
    model,
    tokenizer,
    tokens: torch.Tensor,
    press: Optional[QueEnPress],
    *,
    target_size: int,
    compression_interval: int,
    cfg: GenerationConfig,
    query_text: Optional[str] = None,
    log_every: int = 100,
    verbose: bool = True,
) -> GenerationResult:
    """Generate from `tokens`, compressing the KV cache on the schedule above.

    `press=None` runs the uncompressed Full-KV baseline.

    `query_text` is what QueEn scores against (the source of its question queries). Pass the decoded
    prompt; if omitted it is decoded from `tokens`.
    """
    if press is None:
        return _generate_fullkv(model, tokenizer, tokens, cfg)

    if tokens.shape[0] != 1:
        raise ValueError(
            f"generate() is single-sequence (got batch {tokens.shape[0]}). Batched "
            f"decoding runs on DDCache, which prefills each sequence separately and "
            f"stacks them — see scripts/bench_throughput.py --cache dd."
        )

    def log(msg):
        if verbose:
            print(msg, flush=True)

    if query_text is None:
        query_text = tokenizer.decode(tokens[0], skip_special_tokens=True)

    # ---- Prefill (no compression; ratio is 0.0 here by construction) ----
    cache = DynamicCache()
    with press(model):
        model.model(input_ids=tokens, past_key_values=cache)
    prefill_len = cache.get_seq_length()
    log(f"[queen] prompt={tokens.shape[1]} tok, prefill cache={prefill_len}, "
        f"target/head={target_size}, interval={compression_interval}")

    stop_ids = _stop_ids(model)
    generated_ids: List[int] = []
    is_compressed = False
    original_forwards = None
    n_compressions = 0
    compressed_cache_len = 0

    try:
        for i in range(cfg.max_new_tokens):
            cache_len = cache.get_seq_length()

            if not is_compressed:
                need = cache_len > target_size
            else:
                need = (cache_len - compressed_cache_len) >= compression_interval

            if need:
                recent_ids = generated_ids[-press.refinement_recent_tokens:] if generated_ids else []
                recent_text = (tokenizer.decode(recent_ids, skip_special_tokens=False)
                               if recent_ids else None)
                press._refinement_ids_override = recent_ids or None

                if is_compressed:
                    # ---- Sparse recompression, in place on the EvictCache ----
                    # Pin an exact per-head budget instead of a ratio.
                    press.target_tokens_per_head = target_size
                    cache = press.recompress_cache_sparse(
                        model, cache, tokenizer, query_text, recent_text)
                else:
                    # ---- First compression: DynamicCache -> pruned EvictCache ----
                    press.compression_ratio = 1.0 - (target_size / cache_len)
                    # Question-query reuse: capture the prompt's queries from THIS forward, so the
                    # prompt is re-forwarded exactly once for the whole generation.
                    press.capture_question_query_hooks(model)
                    cache = press.compress_cache_headwise(
                        model, cache, tokenizer, query_text, recent_text)
                    press.finalize_question_queries(model)
                    is_compressed = True
                    original_forwards = patch_model_attention(model, require_flash_attn=False)

                press._refinement_ids_override = None
                compressed_cache_len = cache.get_seq_length()
                n_compressions += 1
                log(f"[queen] compression #{n_compressions} at step {i}: "
                    f"kept {compressed_cache_len} tokens")
                torch.cuda.empty_cache()

            next_input = tokens[:, -1:] if i == 0 else next_token.view(1, 1)
            outputs = model(
                input_ids=next_input,
                past_key_values=cache,
                cache_position=torch.tensor([cache.get_seq_length()], device=model.device),
                num_logits_to_keep=1,
            )
            next_token = _sample(outputs.logits[0, -1], cfg.temperature)
            generated_ids.append(int(next_token.item()))
            if generated_ids[-1] in stop_ids:
                break

            if log_every and i % log_every == 0:
                log(f"[queen] {i + 1} tokens, cache={cache.get_seq_length()}")
                if is_compressed:
                    # The flattened view reallocates each step; without this the CUDA
                    # allocator accumulates tens of GB of unusable free blocks.
                    torch.cuda.empty_cache()
    finally:
        if original_forwards is not None:
            restore_model_attention(model, original_forwards)

    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    result = GenerationResult(
        text=text,
        token_ids=generated_ids,
        prefill_len=prefill_len,
        n_compressions=n_compressions,
        final_cache_len=cache.get_seq_length(),
        compression_ratio=float(press.compression_ratio),
    )
    log(f"[queen] done: {len(generated_ids)} tokens, {n_compressions} compressions")

    del cache
    gc.collect()
    torch.cuda.empty_cache()
    return result
