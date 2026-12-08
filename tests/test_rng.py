import ast
from pathlib import Path

import numpy as np

from swarmscout.rng import STREAMS, make_streams

SRC = Path(__file__).resolve().parents[1] / "src" / "swarmscout"


def test_same_seed_same_draws():
    a, b = make_streams(7), make_streams(7)
    for name in STREAMS:
        assert np.array_equal(a[name].random(5), b[name].random(5))


def test_streams_are_independent():
    s = make_streams(7)
    draws = {name: s[name].random(3).tolist() for name in STREAMS}
    assert len({tuple(v) for v in draws.values()}) == len(STREAMS)
    # consuming one stream must not change another
    s1, s2 = make_streams(7), make_streams(7)
    s1["controller"].random(1000)
    assert np.array_equal(s1["target"].random(5), s2["target"].random(5))


def test_no_global_rng_outside_legacy():
    """Only legacy/ may use the global ``random`` module or ``np.random.<fn>`` state."""
    offenders = []
    for path in SRC.rglob("*.py"):
        if "legacy" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import | ast.ImportFrom):
                names = [a.name for a in node.names]
                mod = getattr(node, "module", None)
                if "random" in names or mod == "random":
                    offenders.append(f"{path.name}: imports stdlib random")
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute):
                v = node.value
                is_np_random = (
                    isinstance(v.value, ast.Name) and v.value.id == "np" and v.attr == "random"
                )
                if is_np_random and node.attr not in {"Generator", "SeedSequence", "default_rng"}:
                    offenders.append(f"{path.name}: np.random.{node.attr}")
    assert offenders == []
