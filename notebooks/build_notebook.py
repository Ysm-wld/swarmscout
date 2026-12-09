"""Generate notebooks/results.ipynb: a slim, read-only view of the committed results.

The notebook contains NO simulation logic: it reads results/summary/*.csv and shows the figures
in docs/figures (both produced by `swarmscout report`). Regenerate it with this script.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

cells = [
    nbf.v4.new_markdown_cell(
        "# swarmscout: results\n\n"
        "Read-only view of the committed experiment summaries. No simulation runs here: every "
        "number comes from `results/summary/*.csv`, produced by `swarmscout sweep` + "
        "`swarmscout report` (see the README for the exact commands)."
    ),
    nbf.v4.new_code_cell(
        "from pathlib import Path\n"
        "\n"
        "import pandas as pd\n"
        "from IPython.display import Image, display\n"
        "\n"
        "ROOT = Path.cwd() if (Path.cwd() / 'results').exists() else Path.cwd().parent\n"
        "S, F = ROOT / 'results' / 'summary', ROOT / 'docs' / 'figures'\n"
        "pd.set_option('display.precision', 3)\n"
        "sorted(p.name for p in S.glob('*.csv'))"
    ),
    nbf.v4.new_markdown_cell("## E1: main comparison (H1)"),
    nbf.v4.new_code_cell(
        "e1 = pd.read_csv(S / 'e1_main_summary.csv')\n"
        "cols = ['scenario', 'method', 'n_ok', 'obs_rate_k1_mean', 'obs_rate_k1_lo',\n"
        "        'obs_rate_k1_hi', 'obs_rate_k3_mean', 'reacq_median_mean',\n"
        "        'collisions_total_mean']\n"
        "e1[cols]"
    ),
    nbf.v4.new_code_cell("display(Image(F / 'f1_main_comparison.png'))"),
    nbf.v4.new_code_cell(
        "c = pd.read_csv(S / 'e1_main_comparisons.csv')\n"
        "c[c.metric.isin(['obs_rate_k1', 'obs_rate_k3'])][['scenario', 'metric', 'method',\n"
        "  'mean_diff', 'diff_lo', 'diff_hi', 'p_holm', 'p_improve']]"
    ),
    nbf.v4.new_markdown_cell("## E2: communication radius (H2, H3)"),
    nbf.v4.new_code_cell(
        "for k in ('obs_rate_k1', 'obs_rate_k3'):\n"
        "    p = F / f'f2_comm_sweep_{k}.png'\n"
        "    if p.exists():\n"
        "        display(Image(p))"
    ),
    nbf.v4.new_code_cell(
        "p = S / 'e2_comm_comparisons.csv'\npd.read_csv(p) if p.exists() else 'E2 not run'"
    ),
    nbf.v4.new_markdown_cell("## E4: GA tuning, held-out evaluation (H4) and E5: failures (H5)"),
    nbf.v4.new_code_cell(
        "for name in ('f4_tuning.png', 'f5_failures.png'):\n"
        "    if (F / name).exists():\n"
        "        display(Image(F / name))\n"
        "for name in ('e4_heldout_comparisons.csv', 'e5_failures_summary.csv'):\n"
        "    if (S / name).exists():\n"
        "        display(pd.read_csv(S / name))"
    ),
]
nb = nbf.v4.new_notebook(
    cells=cells,
    metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
)
out = Path("notebooks/results.ipynb")
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(out)
