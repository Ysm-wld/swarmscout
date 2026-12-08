"""Named, independent random streams per run (common random numbers across methods).

Never append in the middle of STREAMS: child seeds are assigned by position, so reordering would
change every stream. New streams go at the end.
"""

from __future__ import annotations

import numpy as np

STREAMS: tuple[str, ...] = ("target", "init", "sensing", "comms", "controller", "failures")


def make_streams(seed: int) -> dict[str, np.random.Generator]:
    children = np.random.SeedSequence(int(seed)).spawn(len(STREAMS))
    return {
        name: np.random.default_rng(child) for name, child in zip(STREAMS, children, strict=True)
    }
