"""The README as written: its Python runs, its commands parse, and the support matrix is current."""

import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from support import ADAPTER, ROOT, adapter_cli, mantra

README = (ADAPTER / "README.md").read_text(encoding="utf-8")
PYTHON = re.findall(r"```python\n(.*?)```", README, re.DOTALL)


@pytest.mark.parametrize("number", range(len(PYTHON)))
def test_readme_python_runs(tmp_path, number):
    (tmp_path / "validation").symlink_to(ROOT / "validation")
    run = subprocess.run([sys.executable, "-c", PYTHON[number]], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8")
    assert run.returncode == 0, run.stderr
    assert run.stdout


def test_readme_commands_and_flags_exist():
    lines = [line for block in re.findall(r"```sh\n(.*?)```", README, re.DOTALL) for line in block.splitlines()]
    commands = [shlex.split(line)[1:] for line in lines if line.startswith("mantra-pharmpy ")]
    offered = set(re.search(r"\{(.*?)\}", adapter_cli("--help").stdout).group(1).split(","))
    assert {c[0] for c in commands} == offered
    helps = {name: adapter_cli(name, "--help").stdout for name in offered}
    for command in commands:
        for flag in (a for a in command if a.startswith("--")):
            assert re.search(rf"{flag}\b", helps[command[0]]), (command[0], flag)
    for flag in re.findall(r"`(--[a-z-]+)`", README):
        assert any(flag in text for text in helps.values()), flag


def test_readme_names_real_mantra_commands():
    catalog = {c["name"]: c for c in json.loads(mantra("commands").stdout)["commands"]}
    named = re.findall(r"`mantra\s+([a-z-]+)(?:\s+--([a-z-]+))?`", README)
    assert ("fit", "held-request") in named
    for command, flag in named:
        names = [name for name in catalog if name == command or name.startswith(f"{command} ")]
        assert names or command == "commands", command
        assert not flag or flag in {a["long"] for a in catalog[command]["arguments"]}


def test_readme_links_resolve():
    anchors = {re.sub(r"[^a-z0-9 -]", "", h.lower()).replace(" ", "-") for h in re.findall(r"^#+ (.*)$", README, re.M)}
    for target in re.findall(r"\]\(([^)]+)\)", README):
        if target.startswith("#"):
            assert target[1:] in anchors, target
        elif not target.startswith("http"):
            assert (ADAPTER / target).exists(), target


def test_support_matrix_is_current_and_cites_real_tests():
    run = subprocess.run([sys.executable, str(ADAPTER / "scripts/support_matrix.py"), "--check"],
                         capture_output=True, text=True, encoding="utf-8")
    assert run.returncode == 0, run.stderr
    matrix = json.loads((ADAPTER / "docs/support-matrix.json").read_text(encoding="utf-8"))
    for section in matrix["sections"]:
        for row in section["rows"]:
            for cell in row["cells"].values():
                for test in cell["tests"]:
                    module, name = test.split("::")
                    assert f"def {name}(" in Path(ADAPTER, "tests", f"{module}.py").read_text(encoding="utf-8"), test
