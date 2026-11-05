#!/usr/bin/env python3
"""Decode-time throughput and peak memory.

Same protocol as the efficiency table: a short prompt followed by a very long decode, so
the KV cache — not the prompt — dominates memory.

    prefill 256   decode 16,384   budget 3,072   interval 256   Qwen3-8B

One batch size per process, exactly like the reference benchmarks: batch sizes are scanned
across separate invocations so an OOM at B=N cannot poison the measurement at B=N-1. OOM
is caught and reported rather than raised, so a sweep script can keep going.

    CUDA_VISIBLE_DEVICES=7 python scripts/bench_throughput.py --method queen --batch_size 1
    CUDA_VISIBLE_DEVICES=7 python scripts/bench_throughput.py --method fullkv    --batch_size 8

Reported: aggregate throughput (`B x decode_len / decode_seconds`), per-sequence
throughput, peak allocated memory, and the final cache size.

Cache backends (`--cache`):

  dd      DDCache — decode writes into a small pre-allocated dense buffer (O(1) per
          token) and are folded into the flat cache once per compression interval. This
          is what the paper's throughput numbers were measured with; use it for anything
          batched.
  flat    single-sequence path (EvictCache + varlen attention). B=1 only.
  auto    dd when batch_size > 1, flat otherwise (default).

Prefill is one forward over [B, L], what a server does (and what the TriAttention
benchmark does), so its activation peak counts toward the max batch. It passes
`logits_to_keep=1`: the default slices to all positions, materialising a
[B, prefill_len, vocab] tensor that only ever has its last row read (2.5 GB at B=48).
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from queen._bootstrap import bootstrap  # noqa: E402

bootstrap()

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402

from queen.attention import (  # noqa: E402
    patch_model_attention,
    patch_model_attention_dd,
    restore_model_attention,
    restore_model_attention_dd,
)
from queen.cache import DDCache, apply_fresh_alloc  # noqa: E402
from queen.runtime import build_press  # noqa: E402

DEVICE = "cuda"


def build_prompt(tokenizer, length: int) -> torch.Tensor:
    text = (
        "You are a helpful assistant. Please write a detailed technical essay "
        "about the history and future of artificial intelligence, covering "
        "machine learning, deep learning, transformers, and large language "
        "models. Discuss the architecture, training, and applications. "
    ) * 200
    return tokenizer(text, return_tensors="pt").input_ids[:, :length]


@torch.no_grad()
def run_dd(model, tokenizer, input_ids, args):
    """DDCache path: batched prefill, then decode against a dense buffer.

    Mirrors the harness the paper's throughput numbers came from. `apply_fresh_alloc()`
    is mandatory here: the default flatten path double-buffers, so `merge_to_flat`
    would allocate a second full cache and OOM at the first recompression.
    """
    apply_fresh_alloc()
    B = input_ids.shape[0]
    single = input_ids[:1].contiguous()
    query_text = tokenizer.decode(single[0], skip_special_tokens=True)

    press = build_press("queen", refinement_recent_tokens=args.refinement_recent_tokens)
    press.target_tokens_per_head = args.budget      # absolute budget, no ratio drift

    torch.cuda.reset_peak_memory_stats(DEVICE)
    torch.cuda.synchronize()

    # ---- Prefill + first compression ----
    # `logits_to_keep=1`: the default (0) slices to ALL positions, so the prefill
    # materialises a [B, prefill_len, vocab] tensor of which only the last row is ever
    # read. At B=48 that is 2.5 GB of pure waste, and it lands inside the peak that
    # decides the max batch.
    t0 = time.perf_counter()
    # One forward over [B, L]. The press handles B>1 here: the prompt cache is a dense
    # DynamicCache (per-head variable length only appears after `prune()`),
    # `from_dynamic_cache` reads `bsz` off it, and the dense scorer thresholds per
    # sequence.
    cache = DynamicCache()
    press.compression_ratio = 0.0
    with press(model):
        out_b1 = model(input_ids=input_ids, past_key_values=cache, logits_to_keep=1)
    press.compression_ratio = max(0.1, min(0.95, 1.0 - args.budget / cache.get_seq_length()))
    cache = press.compress_cache_headwise(model, cache, tokenizer, query_text, None)
    torch.cuda.synchronize()
    prefill_sec = time.perf_counter() - t0
    gc.collect()
    torch.cuda.empty_cache()
    next_token = out_b1.logits[:, -1:].argmax(dim=-1)

    cache.__class__ = DDCache
    cache.dd_init(args.interval + 1)
    print(f"[stage] DDCache ready "
          f"mem={torch.cuda.memory_allocated() / 1e9:.2f}GB", flush=True)

    fwd = patch_model_attention_dd(model, require_flash_attn=True)
    gen = [int(next_token[0, 0].item())]
    n_compressions = 0
    compress_sec = 0.0        # wall-clock spent inside re-compression, excluded from decode

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        for step in range(1, args.decode_len):
            o = model(input_ids=next_token, past_key_values=cache)
            next_token = o.logits[:, -1:].argmax(dim=-1)
            gen.append(int(next_token[0, 0].item()))

            if step % args.interval == 0 and 0 < step < args.decode_len - 1:
                cache.merge_to_flat()           # fold dense into flat BEFORE scoring
                slot_len = (cache.info["len_k"][0] + cache.info["offset"][0]).float()
                eff_len = float(slot_len.max().item())
                if eff_len < args.budget + args.interval:
                    continue                    # not over budget yet
                recent = gen[-press.refinement_recent_tokens:]
                press.compression_ratio = max(0.05, min(0.95, 1.0 - args.budget / eff_len))
                torch.cuda.synchronize()
                t_c = time.perf_counter()
                cache = press.recompress_cache_sparse(
                    model, cache, tokenizer, query_text,
                    tokenizer.decode(recent, skip_special_tokens=False))
                cache.__class__ = DDCache       # reprune returns a flat cache; re-arm DD
                if not hasattr(cache, "_dk"):
                    cache.dd_init(args.interval + 1)
                else:
                    cache._dd_len = 0
                torch.cuda.synchronize()
                compress_sec += time.perf_counter() - t_c
                n_compressions += 1
            if step % 2048 == 0:
                print(f"[step {step}] peak={torch.cuda.max_memory_allocated() / 1e9:.2f}GB",
                      flush=True)
    finally:
        restore_model_attention_dd(model, fwd)
    torch.cuda.synchronize()
    decode_sec = time.perf_counter() - t0

    # `get_seq_length()` on DDCache is the position counter, not the cache size. Fold any
    # pending dense tokens in and count what is actually retained, per sequence.
    cache.merge_to_flat()
    n_layers = len(cache.key_cache)
    retained = sum(int(cache.info["len_k"][l].sum().item()) for l in range(n_layers))
    retained += sum(int(torch.as_tensor(cache.info["offset"][l]).sum().item())
                    for l in range(n_layers))

    result = {
        "method": args.method, "cache": "dd", "B": B,
        "prefill_sec": round(prefill_sec, 2),
        "decode_sec": round(decode_sec, 2),
        "total_tok_s": round(B * args.decode_len / decode_sec, 1),
        "per_seq_tok_s": round(args.decode_len / decode_sec, 2),
        "peak_gb": round(torch.cuda.max_memory_allocated(DEVICE) / 1e9, 2),
        "retained_tokens_total": retained,
        "retained_tokens_per_seq": retained // B,
        "n_compressions": n_compressions,
        "compress_sec": round(compress_sec, 3),
        # The headline number for the per-compression latency table.
        "ms_per_compression": (round(1000 * compress_sec / n_compressions, 1)
                               if n_compressions else None),
        "decode_sec_excl_compress": round(decode_sec - compress_sec, 2),
    }
    del cache
    gc.collect()
    torch.cuda.empty_cache()
    return result


@torch.no_grad()
def run(model, tokenizer, input_ids, args):
    """Prefill, then decode `decode_len` steps, compressing on schedule."""
    B = input_ids.shape[0]
    compress = args.method == "queen"
    press = build_press("queen", refinement_recent_tokens=args.refinement_recent_tokens) if compress else None
    query_text = tokenizer.decode(input_ids[0], skip_special_tokens=True)

    torch.cuda.reset_peak_memory_stats(DEVICE)
    torch.cuda.synchronize()

    cache = DynamicCache()
    t0 = time.perf_counter()
    if compress:
        with press(model):
            out = model(input_ids=input_ids, past_key_values=cache, logits_to_keep=1)
    else:
        out = model(input_ids=input_ids, past_key_values=cache, logits_to_keep=1)
    torch.cuda.synchronize()
    prefill_sec = time.perf_counter() - t0

    next_token = out.logits[:, -1:].argmax(dim=-1)
    gen = [int(next_token[0, 0].item())]
    evict, orig_fwd = None, None
    n_compressions = 0
    last_len = 0          # cache size at the previous compression

    t0 = time.perf_counter()
    try:
        for step in range(1, args.decode_len):
            target = cache if evict is None else evict
            o = model(input_ids=next_token, past_key_values=target)
            next_token = o.logits[:, -1:].argmax(dim=-1)
            gen.append(int(next_token[0, 0].item()))

            if compress:
                cur_len = target.get_seq_length()
                first = evict is None and cur_len > args.budget
                again = evict is not None and (cur_len - last_len) >= args.interval
                if first or again:
                    recent = gen[-press.refinement_recent_tokens:]
                    recent_text = tokenizer.decode(recent, skip_special_tokens=False)
                    press._refinement_ids_override = recent
                    if first:
                        press.compression_ratio = 1.0 - (args.budget / cur_len)
                        press.capture_question_query_hooks(model)
                        evict = press.compress_cache_headwise(
                            model, cache, tokenizer, query_text, recent_text)
                        press.finalize_question_queries(model)
                        del cache
                        orig_fwd = patch_model_attention(model, require_flash_attn=True)
                    else:
                        press.target_tokens_per_head = args.budget
                        evict = press.recompress_cache_sparse(
                            model, evict, tokenizer, query_text, recent_text)
                    press._refinement_ids_override = None
                    last_len = evict.get_seq_length()
                    n_compressions += 1
            if step % 2048 == 0:
                cur = (cache if evict is None else evict).get_seq_length()
                print(f"[step {step}] cache={cur} "
                      f"peak={torch.cuda.max_memory_allocated(DEVICE) / 1e9:.2f}GB", flush=True)
    finally:
        if orig_fwd is not None:
            restore_model_attention(model, orig_fwd)
    torch.cuda.synchronize()
    decode_sec = time.perf_counter() - t0

    final = (cache if evict is None else evict)
    result = {
        "method": args.method,
        "B": B,
        "prefill_sec": round(prefill_sec, 2),
        "decode_sec": round(decode_sec, 2),
        "total_tok_s": round(B * args.decode_len / decode_sec, 1),
        "per_seq_tok_s": round(args.decode_len / decode_sec, 2),
        "peak_gb": round(torch.cuda.max_memory_allocated(DEVICE) / 1e9, 2),
        "final_cache_tokens": int(final.get_seq_length()),
        "n_compressions": n_compressions,
    }
    del final, evict
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", default="queen", choices=("queen", "fullkv"))
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--prefill_len", type=int, default=256)
    p.add_argument("--decode_len", type=int, default=16384)
    p.add_argument("--budget", type=int, default=3072)
    p.add_argument("--interval", type=int, default=256)
    p.add_argument("--refinement_recent_tokens", type=int, default=32,
                   help="Truncated to the refinement size when the refinement pass is built.")
    p.add_argument("--cache", default="auto", choices=("auto", "dd", "flat"),
                   help="Cache backend for --method queen (see module docstring).")
    p.add_argument("--out", default="", help="Append the result as one JSON line here.")
    args = p.parse_args()

    torch.set_grad_enabled(False)
    print(f"Loading {args.model}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype="auto", device_map=DEVICE,
        attn_implementation="flash_attention_2").eval()

    ids = build_prompt(tokenizer, args.prefill_len).to(DEVICE)
    ids = ids.expand(args.batch_size, -1).contiguous()
    print(f"\n{args.method} B={args.batch_size} prefill={args.prefill_len} "
          f"decode={args.decode_len} budget={args.budget} "
          f"interval={args.interval}", flush=True)

    backend = args.cache
    if backend == "auto":
        backend = "dd" if (args.method == "queen" and args.batch_size > 1) else "flat"
    if backend == "flat" and args.method == "queen" and args.batch_size > 1:
        raise SystemExit("--cache flat is single-sequence; use --cache dd for batch_size > 1")
    print(f"cache backend: {backend}", flush=True)

    try:
        r = (run_dd(model, tokenizer, ids, args)
             if (backend == "dd" and args.method == "queen")
             else run(model, tokenizer, ids, args))
        kept = r.get("retained_tokens_per_seq", r.get("final_cache_tokens"))
        print(f"\n[{r['method']} B={r['B']}] prefill={r['prefill_sec']}s "
              f"decode={r['decode_sec']}s total={r['total_tok_s']} tok/s "
              f"per_seq={r['per_seq_tok_s']} tok/s peak={r['peak_gb']}GB "
              f"kept/seq={kept} compressions={r['n_compressions']}"
              + (f" ms/compression={r['ms_per_compression']}"
                 if r.get("ms_per_compression") else ""), flush=True)
    except torch.cuda.OutOfMemoryError as e:
        r = {"method": args.method, "B": args.batch_size, "oom": True,
             "error": str(e)[:160]}
        print(f"\n[{args.method} B={args.batch_size}] OOM", flush=True)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        r = {"method": args.method, "B": args.batch_size, "error":
             f"{type(e).__name__}: {str(e)[:160]}"}

    if args.out:
        with open(args.out, "a") as fh:
            fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
