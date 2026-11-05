# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Variable-length FlashAttention for `EvictCache`.

Once the cache is flattened, per-head sequence lengths differ, so the standard
attention kernels no longer apply. `patch_model_attention` swaps each attention
module's forward for a `flash_attn_varlen_func` path driven by the cache's cumulative
per-head lengths; `restore_model_attention` puts the originals back.

Vendored from the kvpress fork this work was developed on; upstream kvpress has no
equivalent. No kvpress-internal imports (only torch/transformers).
"""
from queen.attention.varlen_patch import (
    create_varlen_attention_forward,
    patch_model_attention,
    restore_model_attention,
)
from queen.attention.varlen_patch_batch import (
    patch_model_attention_batch,
    restore_model_attention_batch,
)
from queen.attention.dd_attention import (
    patch_model_attention_dd,
    restore_model_attention_dd,
)

__all__ = [
    "create_varlen_attention_forward",
    "patch_model_attention",
    "restore_model_attention",
    "patch_model_attention_batch",
    "restore_model_attention_batch",
    "patch_model_attention_dd",
    "restore_model_attention_dd",
]
