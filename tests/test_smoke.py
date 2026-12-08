import subprocess
import sys

import swarmscout
from swarmscout.cli import main


def test_version_string():
    assert swarmscout.__version__.count(".") == 2


def test_cli_help_exits_zero():
    assert main([]) == 0


def test_console_entry_point_runs():
    r = subprocess.run(
        [sys.executable, "-m", "swarmscout.cli", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0 and "swarmscout" in r.stdout
