"""QueEn — the method as ONE self-contained press on top of kvpress `BasePress`.

Targets the kvpress 0.5.4 interface. Only `BasePress` is taken from kvpress; the
head-wise variable-length cache (`queen.cache.EvictCache`) and its varlen attention
kernel (`queen.attention`) ship with this package, because upstream kvpress has no
equivalent — its head-wise compression is emulated with "fake keys" that neutralise
attention without shrinking the cache, which would forfeit the memory reduction that is
the point of per-head budgets.

This class inherits from `BasePress` only; everything else it needs is defined in this file.

THE METHOD
==========
1. **Question-query reuse** — the question's query vectors are captured once (from the
   FIRST compression's refinement forward) and re-scored in every later cycle, so the
   prompt is re-forwarded exactly once.
2. **Window-query reuse** — a fixed-size ring of past-cycle rolling queries, curated by
   layer-wise **diversity selection**: on overflow the most redundant of
   {pool ∪ new_q} is dropped (Q-Q cosine).
3. **Same-position re-RoPE** — every ring entry is re-RoPE'd at the *same* frontier
   slot, removing the per-entry positional decay of a stacked layout.
4. **Single-KV restriction** — the scoring kernel's argmax query ("claim") is free; a key that is
   not the top scorer inside its claim group is demoted by −2.0, but **only when the
   claiming query is a prompt (question-seed) query** (`claim % Qlen < n_seed`).
   Decode-side (rolling-query) claims are exempt.
5. **Exact top-k budget** — `score > thres` under-fills on ties, so the retained set
   is re-selected with a global top-k that matches the budget exactly.

LIFECYCLE (as driven by `queen.runtime.generate`)
-------------------------------------------------
    press = QueEnPress(compression_ratio=0.0, ...)     # 0.0 at prefill is REQUIRED
    with press(model): model.model(input_ids=tokens, past_key_values=DynamicCache())
    ... decode ...
    press.capture_question_query_hooks(model)                       # first compression only
    cache = press.compress_cache_headwise(model, cache, tokenizer, query_text, recent)
    press.finalize_question_queries(model)
    ... decode ...
    cache = press.recompress_cache_sparse(model, cache, tokenizer, query_text, recent)
"""

import logging
import math
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F
from kvpress.presses.base_press import BasePress
from torch import nn
from transformers import AutoTokenizer, DynamicCache, PreTrainedModel, PreTrainedTokenizer
from transformers.models.llama.modeling_llama import rotate_half

from queen.cache import EvictCache
from queen.kernels import fused_varlen_score_argmax, warmup_fused_kernels

logger = logging.getLogger(__name__)

KEEP_VAL = 2.0


def _prerope_query_states(module: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """Q = q_norm(W_q @ h) BEFORE RoPE → [bsz, num_heads, q_len, head_dim].

    Covers Llama-like (q_proj only) and Qwen3/Gemma3 (q_proj + q_norm) attention.
    """
    bsz, q_len, _ = hidden_states.shape
    num_heads = module.config.num_attention_heads
    head_dim = module.head_dim
    if not hasattr(module, "q_proj"):
        raise NotImplementedError(f"QueEnPress does not support {module.__class__}")
    q = module.q_proj(hidden_states).view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
    if hasattr(module, "q_norm"):
        q = module.q_norm(q)
    return q


@dataclass
class QueEnPress(BasePress):
    """Question- and window-query reuse (diversity selection) + same-position re-RoPE + single-KV restriction."""

    compression_ratio: float = 0.0

    target_tokens_per_head: int = 0

    min_seq_length: int = 256

    n_sink: int = 4

    refinement_recent_tokens: int = 32
    refinement_size: int = 32
    window_reuse_size: int = 8

    keep_threshold: float = 1.5

    def _offload(self, tensor):
        """Move a cross-cycle query tensor to pinned host memory (batch-scalable reuse
        scheduling): the pools are needed only every `compression_interval` tokens."""
        if tensor.device.type == "cpu":
            return tensor
        host = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True)
        host.copy_(tensor, non_blocking=True)
        return host

    def _fetch(self, tensor, device):
        """Bring a parked tensor back for the duration of one layer's scoring."""
        if tensor is None or tensor.device == device:
            return tensor
        return tensor.to(device, non_blocking=True)

    def __post_init__(self):
        assert 0 <= self.compression_ratio < 1, "Compression ratio must be in [0, 1)"
        self._reset_internal_parameters()
        self._reset_qcache()

    def _reset_internal_parameters(self):
        """Per-sample scoring state. The driver reuses one press across samples, so this
        must run between them."""
        self.context_length = 0
        self.target_start = 0
        self.target_end = 0
        self.query_text = None
        self.score_val = None
        self._score_len = None
        self.causal_mask_score = None
        self._sparse_snapshot = None
        self._sparse_cache = None
        self._captured_pre_rope = {}

    def _reset_qcache(self):
        """Per-compression query state: the question-query cache and the window-query pool."""
        self._question_queries = {}
        self._window_queries = {}
        self._window_queries_count = {}
        self._window_queries_idx = {}
        self._refinement_ids_override = None

    @contextmanager
    def __call__(self, model: PreTrainedModel):
        """Prefill context — intentionally a no-op.

        QueEn compresses nothing during prefill: it is driven explicitly by
        `compress_cache_headwise` / `recompress_cache_sparse` during decoding. This
        override exists so `with press(model):` does NOT register BasePress's prefill
        compression hooks. On exit it clears per-sample scoring state.
        """
        if self.compression_ratio > 0:
            logger.warning(
                f"Entering the prefill context with compression_ratio={self.compression_ratio} (expected 0.0). "
                "No prefill-time compression is performed."
            )
        try:
            yield
        finally:
            self._reset_internal_parameters()

    def _extract_question_only(self, query_text: str) -> str:
        """Strip system prompt / role markers, keeping only the user's question."""
        idx = query_text.find("Question:")
        if idx >= 0:
            return query_text[idx:].strip()

        extracted = None
        m = re.search(r"<\|im_start\|>user\n(.*?)(?:<\|im_end\|>|$)", query_text, re.DOTALL)
        if m:
            extracted = m.group(1).strip()
        if not extracted:
            m = re.search(r"\[INST\](?:\s*<<SYS>>.*?<</SYS>>\s*)?(.*?)\[/INST\]", query_text, re.DOTALL)
            if m:
                extracted = m.group(1).strip()
        if not extracted:
            m = re.search(
                r"(?:^|\n)user\n(.*?)(?:\nassistant|\n<\|assistant\|>|$)", query_text, re.DOTALL | re.IGNORECASE
            )
            if m:
                extracted = m.group(1).strip()
        if not extracted:
            for marker in ["\nuser\n", "<|user|>", "[INST]", "<|im_start|>user"]:
                if marker.lower() in query_text.lower():
                    parts = re.split(re.escape(marker), query_text, flags=re.IGNORECASE)
                    if len(parts) > 1:
                        content = parts[-1]
                        for end in ["\nassistant", "<|assistant|>", "[/INST]", "<|im_end|>"]:
                            if end.lower() in content.lower():
                                content = re.split(re.escape(end), content, flags=re.IGNORECASE)[0]
                        extracted = content.strip()
                        break
        return extracted if extracted else query_text.strip()

    @staticmethod
    def _per_sequence(value, bsz: int) -> list:
        """Broadcast a scalar input to every sequence, or pass a per-sequence list through.

        `_refinement_ids_override` and `query_text` may be given either as one value
        (all sequences share it) or as a list of length `bsz` (one per sequence). A list
        of token-id lists is recognised by its nesting.
        """
        if (
            isinstance(value, (list, tuple))
            and len(value) == bsz
            and bsz > 1
            and all(isinstance(v, (list, tuple, str)) or v is None for v in value)
        ):
            return list(value)
        return [value] * bsz

    def _build_refinement_ids(
        self,
        tokenizer: PreTrainedTokenizer,
        query_text,
        recent_tokens_text=None,
        bsz: int = 1,
    ) -> List[torch.Tensor]:
        """Build the refinement inputs as a `[bsz, refinement_len]` batch — one refinement pass per sequence.

        Each sequence is refined with ITS OWN recent tokens: sharing one refinement pass would score
        sequence b's cache with sequence 0's reasoning, which is the very coupling the
        method is supposed to avoid.

        Two cases.

        1. Question queries cached (every recompression) → refinement input = recent-N ONLY. The prompt is
           never re-forwarded; its queries come from `_question_queries`.
        2. First compression → refinement input = raw `question_ids + recent_ids` (no template
           wrapping; raw ids avoid a decode/encode round-trip). This is the forward the
           question-query hooks capture.

        Sequences must end up with equal refinement length, since the forward takes one
        tensor. Recent-token refinement inputs are right-aligned to the shortest sequence's length,
        which drops the oldest tokens first and keeps every row at "the most recent k".
        """
        cap = self.refinement_size
        overrides = self._per_sequence(self._refinement_ids_override, bsz)
        recent_texts = self._per_sequence(recent_tokens_text, bsz)
        query_texts = self._per_sequence(query_text, bsz)

        recent_per_seq = []
        for b in range(bsz):
            ids = []
            ov = overrides[b]
            if ov is not None and len(ov) > 0:
                ids = list(ov)
            elif recent_texts[b]:
                ids = tokenizer.encode(recent_texts[b], add_special_tokens=False)
            recent_per_seq.append(ids[-cap:] if len(ids) > cap else ids)

        if self._question_queries and all(len(r) > 0 for r in recent_per_seq):
            k = min(len(r) for r in recent_per_seq)
            rows = [r[-k:] for r in recent_per_seq]
            return [torch.tensor(rows, dtype=torch.long)]

        questions = [self._extract_question_only(q or "") for q in query_texts]

        if all(questions):
            rows = [tokenizer.encode(questions[b], add_special_tokens=False) + recent_per_seq[b] for b in range(bsz)]
            lens = {len(r) for r in rows}
            if len(lens) > 1:
                raise ValueError(
                    f"per-sequence refinement lengths differ ({sorted(lens)}). Batched prefill "
                    f"already requires equal-length prompts; pad the questions to a common "
                    f"length before compressing."
                )
            return [torch.tensor(rows, dtype=torch.long)]

        raise ValueError("no question text to build the first refinement input from")

    def capture_question_query_hooks(self, model: PreTrainedModel):
        """Install q_norm/q_proj hooks so the first compression's refinement forward yields
        the pre-RoPE prompt queries (the question-query seed). Call right before
        `compress_cache_headwise`."""
        self._question_queries_captured = {}
        self._question_query_hooks = []

        def _mk(li):
            def _h(m, i, o):
                self._question_queries_captured[li] = self._offload(o.detach())

            return _h

        for li, layer in enumerate(model.model.layers):
            tgt = getattr(layer.self_attn, "q_norm", None) or getattr(layer.self_attn, "q_proj", None)
            if tgt is not None:
                self._question_query_hooks.append(tgt.register_forward_hook(_mk(li)))

    def finalize_question_queries(self, model: PreTrainedModel):
        """Split the captured probe Q into [question | recent-32]: the question part
        becomes the question-query cache, the recent-32 part seeds ring[0]. Call right after
        `compress_cache_headwise`."""
        for h in getattr(self, "_question_query_hooks", []):
            h.remove()
        self._question_query_hooks = []
        num_heads = model.config.num_attention_heads
        head_dim = getattr(model.config, "head_dim", model.config.hidden_size // num_heads)
        rolling = int(self.refinement_size)
        depth = int(self.window_reuse_size)
        self._question_queries = {}
        self._window_queries = {}
        self._window_queries_count = {}
        self._window_queries_idx = {}
        nseed = 0
        q_only = 0
        device = next(model.parameters()).device
        for li, o in getattr(self, "_question_queries_captured", {}).items():
            o = self._fetch(o, device)
            if o.dim() == 4:
                q = o if o.shape[1] == num_heads else o.transpose(1, 2)
            elif o.dim() == 3:
                b, ql, _ = o.shape
                q = o.view(b, ql, num_heads, head_dim).transpose(1, 2)
            else:
                continue
            q_only = q.shape[2] - rolling if q.shape[2] > rolling else q.shape[2]
            self._question_queries[li] = self._offload(q[:, :, :q_only, :].detach().contiguous())
            if q.shape[2] >= rolling:
                new_q = q[:, :, -rolling:, :].detach()
                bsz = new_q.shape[0]
                pool = torch.zeros(depth, bsz, num_heads, rolling, head_dim, device=new_q.device, dtype=new_q.dtype)
                pool[0] = new_q
                self._window_queries[li] = self._offload(pool)
                self._window_queries_count[li] = 1
                self._window_queries_idx[li] = 1
            del o, q
            nseed += 1
        self._question_queries_captured = {}
        logger.info(f"Window-query pool seeded from the first compression: {nseed} layers")
        if not getattr(self, "_score_kernels_warm", False):
            try:
                start = time.perf_counter()
                warmup_fused_kernels(model.device)
                logger.info(f"Triton scoring kernels warmed in {(time.perf_counter() - start) * 1000:.0f}ms")
            except Exception as e:
                logger.warning(f"Kernel warmup skipped: {e}")
            self._score_kernels_warm = True

    def compress_cache_headwise(
        self,
        model: PreTrainedModel,
        cache: DynamicCache,
        tokenizer: Optional[PreTrainedTokenizer] = None,
        query_text: Optional[str] = None,
        recent_tokens_text: Optional[str] = None,
    ) -> EvictCache:
        """Score the full prompt cache once and convert it to a pruned cache.

        This is the only forward that sees the whole prompt; `capture_question_query_hooks` /
        `finalize_question_queries` around this call turn it into the question-query seed.
        """
        self._reset_qcache()
        valid_mask = self.score_and_get_valid_mask(model, cache, tokenizer, query_text, recent_tokens_text)

        self.score_val = None
        self.causal_mask_score = None
        torch.cuda.empty_cache()

        evict_cache = EvictCache.from_dynamic_cache(cache, model, n_sink=self.n_sink)
        evict_cache.set_valid_mask(valid_mask[..., self.n_sink :])
        evict_cache.prune()
        return evict_cache

    def score_and_get_valid_mask(
        self,
        model: PreTrainedModel,
        cache: DynamicCache,
        tokenizer: Optional[PreTrainedTokenizer] = None,
        query_text: Optional[str] = None,
        recent_tokens_text: Optional[str] = None,
    ) -> torch.Tensor:
        """Dense scoring over an unflattened cache → valid_mask [n_layers, 1, kv_heads, ctx_len]."""
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(model.config.name_or_path, local_files_only=True)
        if query_text is None:
            query_text = self.query_text
            if query_text is None:
                raise ValueError("query_text must be provided or set via prefill")

        ctx_len = cache.get_seq_length()
        bsz = cache.layers[0].keys.shape[0]
        if ctx_len < self.min_seq_length:
            return torch.ones(
                (model.config.num_hidden_layers, bsz, model.config.num_key_value_heads, ctx_len),
                dtype=torch.bool,
                device=model.device,
            )

        self.context_length = ctx_len
        self.target_start = 0
        self.target_end = ctx_len
        self.causal_mask_score = None

        self.score_val = torch.zeros(
            (model.config.num_hidden_layers, bsz, model.config.num_key_value_heads, ctx_len),
            dtype=model.dtype,
            device=model.device,
        )
        self.score_val[..., : self.n_sink] = KEEP_VAL

        refinement_ids_list = self._build_refinement_ids(tokenizer, query_text, recent_tokens_text, bsz=bsz)
        if not refinement_ids_list:
            logger.warning("No refinement input built; keeping everything")
            return torch.ones_like(self.score_val, dtype=torch.bool)
        for i, refinement_ids in enumerate(refinement_ids_list):
            logger.info(f"Dense refinement {i + 1}: shape={tuple(refinement_ids.shape)}")

        hooks = []
        for layer in model.model.layers:
            if getattr(layer, "is_sliding", False):
                continue
            layer.self_attn.rotary_emb = model.model.rotary_emb
            hooks.append(layer.self_attn.register_forward_hook(self.forward_hook_dense, with_kwargs=True))

        original_cache_lens = [cache.layers[li].keys.shape[2] for li in range(len(cache.layers))]
        try:
            with torch.no_grad():
                for refinement_ids in refinement_ids_list:
                    model(input_ids=refinement_ids.to(model.device), past_key_values=cache, num_logits_to_keep=1)
        finally:
            for h in hooks:
                h.remove()
            for li in range(len(cache.layers)):
                orig = original_cache_lens[li]
                cache.layers[li].keys = cache.layers[li].keys[:, :, :orig].contiguous()
                cache.layers[li].values = cache.layers[li].values[:, :, :orig].contiguous()

        score_val = self.score_val
        per_seq = score_val.permute(1, 0, 2, 3).reshape(bsz, -1)
        n = max(int(per_seq.shape[1] * self.compression_ratio) - 1, 0)
        thres = per_seq.sort(dim=1).values[:, n]
        valid_mask = score_val > thres.view(1, bsz, 1, 1)
        kept, total = int(valid_mask.sum().item()), valid_mask.numel()
        thr_txt = ", ".join(f"{t:.4f}" for t in thres.tolist()[:4])
        logger.info(
            f"Dense threshold per seq [{thr_txt}{'...' if bsz > 4 else ''}] "
            f"(ratio={self.compression_ratio:.4f}), retention {kept}/{total} ({kept / max(total, 1):.2%})"
        )
        return valid_mask

    def forward_hook_dense(self, module: nn.Module, inputs, kwargs: dict, output: list):
        """Refinement-forward hook for the unflattened (first-compression) path. Scores, then
        rolls the cache layer back to the pre-probe length."""
        cache = kwargs.get("past_key_values", None) or kwargs.get("past_key_value", None)
        cache_layer = cache.layers[module.layer_idx]
        keys, values = cache_layer.keys, cache_layer.values
        keys, values = self._score_queries_dense(module, kwargs["hidden_states"], keys, values, kwargs)
        cache_layer.keys, cache_layer.values = keys, values
        return output

    def _make_causal_mask(self, attn_weights: torch.Tensor, window_size: int):
        mask = torch.full((window_size, window_size), torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
        cond = torch.arange(mask.size(-1), device=attn_weights.device)
        mask.masked_fill_(cond < (cond + 1).view(mask.size(-1), 1), 0)
        self.causal_mask_score = mask[None, None, None, :, :]

    def _mask_causal(self, attn_weights: torch.Tensor, window_size: int):
        if self.causal_mask_score is None or self.causal_mask_score.size(-1) != window_size:
            self._make_causal_mask(attn_weights, window_size)
        attn_weights[..., -window_size:, -window_size:] += self.causal_mask_score

    def _score_queries_dense(self, module, hidden_states, keys, values, kwargs):
        """attention(Q_probe → K_cache[target span]), max-accumulated into score_val."""
        bsz, q_len, _ = hidden_states.shape
        num_heads = module.config.num_attention_heads
        num_heads_kv = module.config.num_key_value_heads
        head_dim = module.head_dim
        num_kv_groups = num_heads // num_heads_kv

        queries = _prerope_query_states(module, hidden_states)
        cos, sin = kwargs["position_embeddings"]
        queries = (queries * cos.unsqueeze(1)) + (rotate_half(queries) * sin.unsqueeze(1))
        queries = queries.view(bsz, num_heads_kv, num_kv_groups, q_len, head_dim)

        tgt_len = int(self.target_end - self.target_start)
        if tgt_len <= 0:
            return keys[:, :, : self.context_length], values[:, :, : self.context_length]

        sink = min(self.n_sink, self.target_start)
        keys_sub = (
            torch.cat(
                [keys[:, :, :sink], keys[:, :, self.target_start : self.target_end], keys[:, :, -q_len:]],
                dim=2,
            )
            .unsqueeze(2)
            .transpose(-2, -1)
            .contiguous()
        )

        try:
            attn_weights = torch.matmul(queries, keys_sub) / math.sqrt(head_dim)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            logger.warning(
                f"OOM in dense score matmul, falling back to CPU (q={tuple(queries.shape)}, k={tuple(keys_sub.shape)})"
            )
            q_cpu, k_cpu = queries.detach().cpu(), keys_sub.detach().cpu()
            del queries, keys_sub
            torch.cuda.empty_cache()
            attn_weights = (torch.matmul(q_cpu, k_cpu) / math.sqrt(head_dim)).to(hidden_states.device)
            del q_cpu, k_cpu

        self._mask_causal(attn_weights, q_len)
        attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights = attn_weights[..., sink : sink + tgt_len]

        scores = attn_weights.amax(dim=(-3, -2))
        if scores.dim() == 2:
            scores = scores.unsqueeze(0)

        layer_idx = int(module.layer_idx)
        cur = self.score_val[layer_idx][..., self.target_start : self.target_end]
        self.score_val[layer_idx][..., self.target_start : self.target_end] = torch.maximum(cur, scores)

        return keys[:, :, : self.context_length], values[:, :, : self.context_length]

    def recompress_cache_sparse(
        self,
        model: PreTrainedModel,
        cache: EvictCache,
        tokenizer: Optional[PreTrainedTokenizer] = None,
        query_text: Optional[str] = None,
        recent_tokens_text: Optional[str] = None,
    ) -> EvictCache:
        """Re-score and re-prune in place, without unflattening. The varlen attention
        patch stays active throughout. Returns the same cache instance."""
        valid_mask = self.score_and_get_valid_mask_sparse(model, cache, tokenizer, query_text, recent_tokens_text)

        score_len = self._score_len
        self.score_val = None
        self._score_len = None
        self.causal_mask_score = None

        cache.reprune(valid_mask, score_len)
        return cache

    def score_and_get_valid_mask_sparse(
        self,
        model: PreTrainedModel,
        cache: EvictCache,
        tokenizer: Optional[PreTrainedTokenizer] = None,
        query_text: Optional[str] = None,
        recent_tokens_text: Optional[str] = None,
    ) -> torch.Tensor:
        """Refinement forward over the flattened cache. The per-layer hook does the real
        work (question- and window-query reuse scoring and the single-KV restriction); this function sets up
        score_val / KEEP marks and finishes with the exact top-k budget."""
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(model.config.name_or_path, local_files_only=True)
        if query_text is None:
            query_text = self.query_text
            if query_text is None:
                raise ValueError("query_text must be provided")

        n_layers = len(cache.key_cache)
        num_kv_heads = cache.n_heads_kv
        bsz = getattr(cache, "batch_size", 1)

        len_k_list, offset_list = cache.info["len_k"], cache.info["offset"]
        len_k_t = (
            torch.stack(list(len_k_list))
            if isinstance(len_k_list[0], torch.Tensor)
            else torch.tensor(list(len_k_list), device=model.device)
        )
        offset_t = (
            torch.stack(list(offset_list))
            if isinstance(offset_list[0], torch.Tensor)
            else torch.tensor(list(offset_list), device=model.device)
        )
        if offset_t.dim() == 1:
            offset_t = offset_t.unsqueeze(1).expand_as(len_k_t)
        score_len_t = (len_k_t + offset_t).to(torch.int32).reshape(n_layers, bsz, num_kv_heads)
        max_scored = int(score_len_t.max().item())

        self.score_val = torch.zeros(n_layers, bsz, num_kv_heads, max_scored, dtype=model.dtype, device=model.device)
        self._score_len = [score_len_t[l].reshape(-1) for l in range(n_layers)]

        if self.n_sink > 0:
            self.score_val[:, :, :, : self.n_sink] = KEEP_VAL

        self.causal_mask_score = None

        refinement_ids_list = self._build_refinement_ids(tokenizer, query_text, recent_tokens_text, bsz=bsz)

        if refinement_ids_list:
            hooks, q_capture_hooks = [], []
            self._captured_pre_rope = {}

            def make_q_capture_hook(layer_idx):
                def _hook(module, inputs, output):
                    self._captured_pre_rope[layer_idx] = output

                return _hook

            for L, layer in enumerate(model.model.layers):
                if getattr(layer, "is_sliding", False):
                    continue
                attn = layer.self_attn
                attn.rotary_emb = model.model.rotary_emb
                hooks.append(attn.register_forward_hook(self.forward_hook_sparse, with_kwargs=True))
                tgt = getattr(attn, "q_norm", None) or getattr(attn, "q_proj", None)
                if tgt is not None:
                    q_capture_hooks.append(tgt.register_forward_hook(make_q_capture_hook(L)))

            snap = cache.snapshot()
            self._sparse_snapshot = snap
            self._sparse_cache = cache
            try:
                with torch.no_grad():
                    for refinement_ids in refinement_ids_list:
                        model(input_ids=refinement_ids.to(model.device), past_key_values=cache, num_logits_to_keep=1)
                        cache.restore_snapshot(snap)
            finally:
                for h in hooks + q_capture_hooks:
                    h.remove()
                self._captured_pre_rope = {}
                self._sparse_snapshot = None
                self._sparse_cache = None

        return self._exact_topk_mask()

    def forward_hook_sparse(self, module: nn.Module, inputs, kwargs: dict, output: list):
        """Refinement-forward hook for the flattened EvictCache path. Uses the direct cache
        reference — some transformers wrappers strip past_key_values from kwargs."""
        cache = self._sparse_cache
        if not isinstance(cache, EvictCache) or not cache.info.get("flatten", False):
            logger.warning(f"Layer {module.layer_idx} cache is not a flattened EvictCache; skipping")
            return output
        self.score_queries_sparse(module, kwargs["hidden_states"], cache)
        return output

    def score_queries_sparse(self, module, hidden_states, cache):
        bsz, q_len, _ = hidden_states.shape
        num_heads = module.config.num_attention_heads
        num_kv_heads = module.config.num_key_value_heads
        head_dim = module.head_dim
        num_kv_groups = num_heads // num_kv_heads
        layer_idx = int(module.layer_idx)
        refinement_size = self.refinement_size
        n_question_tokens = q_len - refinement_size if q_len >= refinement_size else 0

        queries = self._captured_queries(module, hidden_states)
        device = queries.device

        if n_question_tokens > 0 and layer_idx not in self._question_queries:
            self._question_queries[layer_idx] = self._offload(queries[:, :, :n_question_tokens, :].detach().clone())

        window = queries[:, :, -refinement_size:, :].detach()
        pool_shape = (self.window_reuse_size, bsz, num_heads, refinement_size, head_dim)
        pool, n_windows = self._update_window_pool(layer_idx, window, pool_shape)

        n_slots = bsz * num_kv_heads
        snapshot_lens = self._sparse_snapshot["len_k"][layer_idx] + self._sparse_snapshot["offset"][layer_idx]
        slot_lens = snapshot_lens.to(torch.long).reshape(-1)
        max_slot_len = int(slot_lens.max().item())
        slot_starts = cache.info["cu_len_k"][layer_idx][:n_slots].to(torch.long)

        question_queries = self._fetch(self._question_queries.get(layer_idx), device)
        ordered_pool = pool[:n_windows] if n_windows < self.window_reuse_size else pool
        window_queries = ordered_pool.permute(1, 2, 0, 3, 4).reshape(
            bsz, num_heads, n_windows * refinement_size, head_dim
        )

        n_question = question_queries.shape[2] if question_queries is not None else 0
        all_queries = (
            torch.cat([question_queries, window_queries], dim=2) if question_queries is not None else window_queries
        )
        n_queries = n_question + n_windows * refinement_size

        rotated = self._apply_rope_at_frontier(
            module, all_queries, self._frontier_position(snapshot_lens), n_question, n_windows
        )

        slot_queries = rotated.view(bsz, num_kv_heads, num_kv_groups, n_queries, head_dim)
        slot_queries = slot_queries.reshape(n_slots, num_kv_groups, n_queries, head_dim)

        best_score, best_claim = fused_varlen_score_argmax(
            slot_queries, cache.key_cache[layer_idx], slot_starts, slot_lens
        )
        best_score = torch.where(torch.isinf(best_score), torch.zeros_like(best_score), best_score)
        del rotated, slot_queries

        current = self.score_val[layer_idx, :, :, :max_slot_len]
        self.score_val[layer_idx, :, :, :max_slot_len] = torch.maximum(
            current, best_score.view(bsz, num_kv_heads, max_slot_len)
        )

        self._unified_qlen = n_queries
        self._claim_penalty(layer_idx, slot_lens, best_claim, bsz, num_kv_heads)

        del all_queries, window_queries, best_score, best_claim, pool, question_queries
        self._captured_pre_rope.pop(layer_idx, None)

    def _captured_queries(self, module, hidden_states):
        bsz, q_len, _ = hidden_states.shape
        num_heads = module.config.num_attention_heads
        captured = self._captured_pre_rope.get(int(module.layer_idx))
        if captured is not None and captured.dim() == 4:
            if captured.shape[1] == q_len and captured.shape[2] == num_heads:
                return captured.transpose(1, 2)
            if captured.shape[2] == q_len and captured.shape[1] == num_heads:
                return captured
            return _prerope_query_states(module, hidden_states)
        if captured is not None and captured.dim() == 3 and captured.shape[1] == q_len:
            return captured.view(bsz, q_len, num_heads, module.head_dim).transpose(1, 2)
        return _prerope_query_states(module, hidden_states)

    def _update_window_pool(self, layer_idx, window, pool_shape):
        depth, bsz = pool_shape[0], pool_shape[1]
        offloaded = self._window_queries.get(layer_idx)
        if offloaded is None or offloaded.shape != pool_shape:
            pool = torch.zeros(*pool_shape, device=window.device, dtype=window.dtype)
            self._window_queries_count[layer_idx] = 0
            self._window_queries_idx[layer_idx] = 0
        else:
            pool = self._fetch(offloaded, window.device)

        n_windows = self._window_queries_count[layer_idx]
        if n_windows < depth:
            slot = self._window_queries_idx[layer_idx]
            pool[slot] = window
            self._window_queries_idx[layer_idx] = (slot + 1) % depth
            self._window_queries_count[layer_idx] = min(n_windows + 1, depth)
        else:
            candidates = torch.cat([pool, window.unsqueeze(0)], dim=0)
            keep = self._select_diverse_keep(candidates, depth)
            batch_idx = torch.arange(bsz, device=keep.device).unsqueeze(0).expand(depth, -1)
            pool.copy_(candidates[keep, batch_idx])
            self._window_queries_idx[layer_idx] = 0
            del candidates

        self._window_queries[layer_idx] = self._offload(pool)
        return pool, self._window_queries_count[layer_idx]

    def _frontier_position(self, snapshot_lens):
        seen_tokens = self._sparse_snapshot.get("seen_tokens", None)
        if isinstance(seen_tokens, torch.Tensor):
            return int(seen_tokens.item())
        if seen_tokens is not None:
            return int(seen_tokens)
        return int(snapshot_lens.max().item())

    def _apply_rope_at_frontier(self, module, queries, past_seen, n_question, n_windows):
        window_start = past_seen + n_question
        question_positions = torch.arange(past_seen, window_start, device=queries.device)
        window_positions = torch.arange(window_start, window_start + self.refinement_size, device=queries.device)
        positions = torch.cat([question_positions, window_positions.repeat(n_windows)]).unsqueeze(0)

        cos, sin = module.rotary_emb(queries.new_empty(1, positions.shape[1], 1), positions)
        return (queries * cos.unsqueeze(1)) + (rotate_half(queries) * sin.unsqueeze(1))

    def _pairwise_similarity(self, candidates: torch.Tensor) -> torch.Tensor:
        """Pairwise cosine similarity over candidate ring entries.

        candidates: [N, bsz, num_heads, rolling_size, head_dim] → [N, N], diagonal zeroed.
        """
        cands_mean = candidates.mean(dim=3)
        cands_norm = F.normalize(cands_mean, dim=-1)
        sim = torch.einsum("ibhd,jbhd->ijbh", cands_norm, cands_norm)

        sim_h = sim.mean(dim=-1)

        N = sim_h.shape[0]
        eye = torch.eye(N, device=sim_h.device, dtype=sim_h.dtype).unsqueeze(-1)
        return sim_h * (1.0 - eye)

    def _select_diverse_keep(self, candidates: torch.Tensor, keep_count: int) -> torch.Tensor:
        """Per-sequence diversity selection.

        candidates: [N, B, num_heads, rolling_size, head_dim]
        returns:    [keep_count, B] long — which candidates each sequence keeps.

        Redundancy is the summed similarity to all other candidates; the most
        redundant are dropped. Indices come back in ascending order, so a pool's
        arrival order is preserved apart from the dropped entries.
        """
        N, B = candidates.shape[0], candidates.shape[1]
        device = candidates.device
        if N <= keep_count:
            return torch.arange(N, device=device).unsqueeze(1).expand(-1, B).contiguous()

        redundancy = self._pairwise_similarity(candidates).sum(dim=1)
        drop = redundancy.topk(N - keep_count, dim=0).indices
        keep_mask = torch.ones(N, B, dtype=torch.bool, device=device)
        keep_mask.scatter_(0, drop, False)
        keep = keep_mask.t().nonzero(as_tuple=True)[1].view(B, keep_count)
        return keep.t().contiguous()

    def _claim_penalty(self, layer_idx, head_lens, claim, bsz, num_heads_kv):
        """Demote keys that are non-representative within their claim group — but only
        when the claiming query is a prompt (question-seed) query.

        `head_lens` and `claim` come from the kernel with the sequence and kv-head axes
        collapsed into B*H_kv slots; groups are formed per slot, so a claim group never
        spans two sequences.

        The kernel's claim value is a global query index `g * Qlen + pos`, and the
        unified query tensor is [question seed | ring...], so
        `claim % Qlen < n_seed`  ⇔  "claimed by a prompt query".

        Why the gate: signature/boilerplate spam in a CODE prompt is claimed by prompt
        queries → demoting it concentrates copy attention on the function name. Math
        anchors live in the DECODE-side reasoning and are claimed by rolling queries →
        exempt, so established results are not evicted and re-derived.

        Vectorized across heads: one fused pass, ~1 GPU sync (a per-head loop cost ~288
        syncs / ~49ms per compression event). Semantics:
          - per (head, claim-group) max score = representative → kept as-is
          - non-representatives below `keep_threshold` at snapshot positions
            (idx < lk) are demoted DISTINCTLY by −2.0 (no tie mass → exact budget)
          - heads with L <= 1 and padding positions are untouched.
        """
        try:
            snapshot = self._sparse_snapshot
            if snapshot is None:
                return
            question_queries = self._question_queries or {}
            n_queries = getattr(self, "_unified_qlen", None)
            if layer_idx not in question_queries or not n_queries:
                return
            n_seed = int(question_queries[layer_idx].shape[2])
            if n_seed <= 0:
                return

            n_slots, width = claim.shape
            score_val = self.score_val
            device = score_val.device
            slot_lens = head_lens if torch.is_tensor(head_lens) else torch.as_tensor(head_lens)
            slot_lens = slot_lens.to(device=device, dtype=torch.long).reshape(n_slots, 1)
            snapshot_lens = snapshot["len_k"][layer_idx]
            snapshot_lens = snapshot_lens if torch.is_tensor(snapshot_lens) else torch.as_tensor(snapshot_lens)
            snapshot_lens = snapshot_lens.to(device=device, dtype=torch.long).reshape(n_slots, 1)

            scores = score_val[layer_idx, :bsz, :num_heads_kv, :width].reshape(n_slots, width).float()
            positions = torch.arange(width, device=device).view(1, width)
            valid = positions < slot_lens
            claims = claim[:, :width].long().clamp_(min=0)
            n_claims = int(claims.max().item()) + 1
            group_ids = claims + torch.arange(n_slots, device=device).view(n_slots, 1) * n_claims
            masked_scores = torch.where(valid, scores, torch.full_like(scores, float("-inf")))
            group_max = torch.full((n_slots * n_claims,), float("-inf"), device=device)
            group_max = group_max.scatter_reduce(
                0, group_ids.reshape(-1), masked_scores.reshape(-1), reduce="amax", include_self=True
            )
            is_top = scores >= (group_max[group_ids.reshape(-1)].view(n_slots, width) - 1e-6)

            prompt_claimed = (claims % int(n_queries)) < n_seed

            demote = (
                valid
                & (slot_lens > 1)
                & (positions < snapshot_lens)
                & (scores < self.keep_threshold)
                & (~is_top)
                & prompt_claimed
            )
            score_val[layer_idx, :bsz, :num_heads_kv, :width] = (
                torch.where(demote, scores - 2.0, scores).to(score_val.dtype).view(bsz, num_heads_kv, width)
            )
            if not getattr(self, "_cp_ok", False):
                logger.info(f"Single-KV restriction active (n_seed={n_seed}, n_queries={n_queries})")
                self._cp_ok = True
        except Exception as e:
            if not getattr(self, "_cp_warned", False):
                logger.warning(f"Single-KV restriction skipped: {e}")
                self._cp_warned = True

    def _exact_topk_mask(self) -> torch.Tensor:
        """Top-k over all (layer, head, position) scores, **per sequence**.

        A plain `score > threshold` under-fills whenever scores tie; top-k hits the
        budget exactly. The ranking is global across layers and heads — that is what
        lets heads keep different numbers of tokens — but never across sequences: each
        one gets its own budget, so a long generation cannot eat a short one's cache.
        """
        score_val = self.score_val
        n_layers, bsz, num_kv, max_scored = score_val.shape
        score_len = self._score_len
        lens = (
            score_len
            if torch.is_tensor(score_len)
            else torch.stack([t if torch.is_tensor(t) else torch.as_tensor(t) for t in score_len])
        )
        lens = lens.to(device=score_val.device).reshape(n_layers, bsz, num_kv, 1)
        positions = torch.arange(max_scored, device=score_val.device).view(1, 1, 1, -1)
        valid = positions < lens

        valid_flat = valid.permute(1, 0, 2, 3).reshape(bsz, -1)
        scores_flat = score_val.float().masked_fill(~valid, float("-inf")).permute(1, 0, 2, 3).reshape(bsz, -1)
        valid_per_seq = valid_flat.sum(dim=1)
        n_valid = int(valid_per_seq.sum().item())

        if self.target_tokens_per_head > 0:
            target = self.target_tokens_per_head * num_kv * n_layers
        else:
            target = int((n_valid // bsz) * (1.0 - self.compression_ratio))

        k = min(target, int(valid_per_seq.max().item()))
        topk = torch.topk(scores_flat, k, dim=1).indices
        mask = torch.zeros_like(scores_flat, dtype=torch.bool)
        mask.scatter_(1, topk, True)
        mask &= valid_flat
        mask = mask.view(bsz, n_layers, num_kv, max_scored).permute(1, 0, 2, 3).contiguous()
        return mask
