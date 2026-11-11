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

from queen.attention.buffered_attention import patch_model_attention_buffered
from queen.attention.varlen_patch import patch_model_attention, restore_model_attention

__all__ = [
    "patch_model_attention",
    "restore_model_attention",
    "patch_model_attention_buffered",
]
