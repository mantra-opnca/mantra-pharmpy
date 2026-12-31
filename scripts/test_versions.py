"""Run the tests on every supported PharmPy version at once, then check the support matrix against them.

The project's own environment is not changed: `uv` builds a separate one per version. Needs a MANTRA
checkout and binary, as the tests do (`MANTRA_ROOT`, `MANTRA_BIN`). Other arguments go to pytest.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ADAPTER = Path(__file__).resolve().parents[1]
VERSIONS = ["2.4.0", "2.2.0"]


def main() -> int:
    environment = {**os.environ, "OMP_NUM_THREADS": "1"}
    workers = max(1, (os.cpu_count() or 2) // (2 * len(VERSIONS)))
    with tempfile.TemporaryDirectory() as folder:
        running = []
        for version in VERSIONS:
            report, log = Path(folder, f"{version}.xml"), Path(folder, f"{version}.txt")
            command = ["uv", "run", "--isolated", "--project", str(ADAPTER), "--extra", "test", "--with",
                       f"pharmpy-core=={version}", "python", "-m", "pytest", "-q", "-n", str(workers),
                       "-p", "no:cacheprovider", f"--junitxml={report}", *(sys.argv[1:] or ["tests"])]
            with log.open("w", newline="\n") as out:
                running.append((version, report, log, subprocess.Popen(
                    command, cwd=ADAPTER, env=environment, stdout=out, stderr=subprocess.STDOUT)))
        failed = False
        for version, _, log, process in running:
            failed |= process.wait() != 0
            text = log.read_text(encoding="utf-8").strip().splitlines()
            print(f"PharmPy {version}: {text[-1] if text else 'no output'}")
            if process.returncode:
                print("\n".join(text))
        reports = [str(report) for _, report, _, _ in running if report.exists()]
        if not sys.argv[1:]:
            failed |= subprocess.run([sys.executable, str(ADAPTER / "scripts/support_matrix.py"), "--check",
                                      "--results", *reports]).returncode != 0
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
