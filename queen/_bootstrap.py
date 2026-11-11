"""Import-path setup — no installation, no environment changes.

QueEn is designed to run **without being installed** and **without touching the
Python environment**. Two things have to be arranged before importing `queen`:

1. the repository root must be importable, and
2. `kvpress` must resolve to the pinned 0.5.4 tree in `third_party/kvpress`, not to
   whatever `kvpress` happens to be installed in the environment.

`bootstrap()` does both by prepending to `sys.path` *inside the current process only*.
Nothing is written to site-packages, no `.pth` file is created, and any other process in
the same environment keeps seeing its own `kvpress`.

Every entrypoint under `scripts/` calls this before importing `queen`. If you import
`queen` yourself, either call `bootstrap()` first or set the equivalent PYTHONPATH:

    PYTHONPATH=/path/to/QueEn/third_party/kvpress:/path/to/QueEn python your_script.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
VENDORED_KVPRESS = REPO_ROOT / "third_party" / "kvpress"


def bootstrap(prefer_vendored_kvpress: bool = True) -> None:
    """Make `queen` importable and pin `kvpress` to the vendored tree.

    Parameters
    ----------
    prefer_vendored_kvpress
        When True (default) `third_party/kvpress` is placed ahead of site-packages, so
        the pinned 0.5.4 API is used. Set False to run against whichever `kvpress` the
        environment already provides — only do that if you know it exposes a compatible
        `BasePress`.

    Raises
    ------
    RuntimeError
        If `kvpress` was already imported from a different location, since re-pointing
        `sys.path` at that point would have no effect and would silently run against the
        wrong version.
    """
    for path in (REPO_ROOT,):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    if not prefer_vendored_kvpress:
        return

    if not VENDORED_KVPRESS.is_dir():
        raise RuntimeError(
            f"Vendored kvpress not found at {VENDORED_KVPRESS}. Unpack the kvpress "
            f"source tree there, or call bootstrap(prefer_vendored_kvpress=False) to "
            f"use the environment's own kvpress."
        )

    already = sys.modules.get("kvpress")
    if already is not None:
        origin = Path(getattr(already, "__file__", "") or "").resolve()
        if VENDORED_KVPRESS not in origin.parents:
            raise RuntimeError(
                f"kvpress was already imported from {origin}; call bootstrap() before "
                f"importing kvpress (or anything that imports it)."
            )
        return

    sys.path.insert(0, str(VENDORED_KVPRESS))
