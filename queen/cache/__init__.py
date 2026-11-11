# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Head-wise variable-length KV cache.

`EvictCache` stores each (layer, kv-head) segment contiguously in one flat buffer, so
different heads can retain different numbers of tokens — that is what turns QueEn'
per-head scores into an actual memory reduction.

Vendored from the kvpress fork this work was developed on. Upstream kvpress (0.5.4)
has no equivalent: its head-wise compression is emulated with "fake keys" that
neutralise attention without shrinking the cache.
"""

from queen.cache.buffered_cache import BufferedEvictCache
from queen.cache.evict_cache import EvictCache

__all__ = [
    "EvictCache",
    "BufferedEvictCache",
]
