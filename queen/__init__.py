"""QueEn — query enrichment for KV cache eviction in long reasoning.

Standard eviction scores keys with the queries of the most recent decoded window only.
QueEn enriches those queries without training or calibration:

    Query refinement      an extra forward pass over the current window refines its queries
    Window-query reuse    past-cycle queries are retained by layer-wise diversity selection
    Question-query reuse  the user question's queries are re-scored in every cycle

and a single-KV restriction demotes keys that are redundant *within* the group claimed by the
same prompt query, so budget is not spent on near-duplicates.

Quick start
-----------
>>> from queen import build_press, generate, GenerationConfig
>>> press = build_press("queen")
>>> result = generate(model, tokenizer, tokens, press,
...                   target_size=2048, compression_interval=256,
...                   cfg=GenerationConfig(max_new_tokens=32000))
>>> print(result.text)

Note on imports
---------------
Attributes are resolved lazily (PEP 562). Importing this package must NOT pull in
`kvpress`, because `queen._bootstrap` has to be able to pin which `kvpress` gets
imported *before* anything imports it.
"""
from typing import TYPE_CHECKING

__version__ = "0.1.0"

_LAZY = {
    "QueEnPress": "queen.press",
    "GenerationConfig": "queen.runtime",
    "GenerationResult": "queen.runtime",
    "build_press": "queen.runtime",
    "generate": "queen.runtime",
    "METHODS": "queen.runtime",
}

__all__ = [*_LAZY, "__version__"]


def __getattr__(name: str):
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(_LAZY[name]), name)


def __dir__():
    return sorted(__all__)


if TYPE_CHECKING:  # pragma: no cover - for type checkers / IDEs only
    from queen.press import QueEnPress
    from queen.runtime import (
        METHODS,
        GenerationConfig,
        GenerationResult,
        build_press,
        generate,
    )
