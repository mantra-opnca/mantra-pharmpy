"""Where the tests find MANTRA: `MANTRA_ROOT` (its fixtures and schemas) and `MANTRA_BIN` (its CLI).

Without them the adapter is taken to be the submodule at `adapters/pharmpy` of a MANTRA checkout.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ADAPTER = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("MANTRA_ROOT") or ADAPTER.parents[1])


def fixture(name: str) -> dict:
    return json.loads((ROOT / "fixtures" / name).read_text(encoding="utf-8"))


def mantra(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    from mantra_pharmpy.units import _command

    return subprocess.run([*_command(), *map(str, args)], capture_output=True, text=True, encoding="utf-8", check=check)


def adapter_cli(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    """The adapter's CLI under the interpreter running the tests, whatever PharmPy it holds."""
    return subprocess.run(
        [sys.executable, "-m", "mantra_pharmpy.cli", *map(str, args)],
        capture_output=True, text=True, encoding="utf-8", check=check,
    )
