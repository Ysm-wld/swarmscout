"""The results notebook must execute top to bottom and contain no simulation logic."""

import json

import pytest

from .conftest import ROOT

NB = ROOT / "notebooks" / "results.ipynb"


def test_notebook_has_no_simulation_logic():
    if not NB.exists():
        pytest.skip("notebook not generated yet (notebooks/build_notebook.py)")
    src = "\n".join("".join(c["source"]) for c in json.loads(NB.read_text())["cells"])
    for forbidden in ("run_scenario", "Simulation(", "run_sweep", "swarmscout.sim"):
        assert forbidden not in src


@pytest.mark.slow
def test_notebook_executes(tmp_path):
    if not (ROOT / "results" / "summary" / "e1_main_summary.csv").exists():
        pytest.skip("no committed summaries yet")
    nbformat = pytest.importorskip("nbformat")
    from nbconvert.preprocessors import ExecutePreprocessor

    nb = nbformat.read(NB, as_version=4)
    ExecutePreprocessor(timeout=120, kernel_name="python3").preprocess(
        nb, {"metadata": {"path": str(ROOT / "notebooks")}}
    )
    errors = [
        o
        for c in nb.cells
        if c.cell_type == "code"
        for o in c.get("outputs", [])
        if o.get("output_type") == "error"
    ]
    assert errors == []
