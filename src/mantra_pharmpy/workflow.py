"""Run MANTRA on a translated model from Python.

`Mantra` calls the `mantra` program and nothing else: no estimator, objective, hold or event document
is inferred from the PharmPy model. The program's own command catalog says which options a command
takes, so an option it does not have is an error here and never reaches a shell.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import units


class RunFailed(RuntimeError):
    """MANTRA exited with an error. `run` holds what it said; there is no result."""

    def __init__(self, run: Run) -> None:
        super().__init__(f"mantra {run.command} failed ({run.returncode}): {run.stderr.strip()}")
        self.run = run


@dataclass
class Run:
    command: str
    arguments: list[str]
    returncode: int
    stderr: str
    result: Any  # the JSON document the command wrote, or `None`

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def require(self) -> Any:
        if not self.ok:
            raise RunFailed(self)
        return self.result


class Mantra:
    """The `mantra` program found by `MANTRA_BIN`, `PATH` or the enclosing checkout.

    `threads` goes to the commands that take it. MANTRA's results do not depend on it.
    """

    def __init__(self, threads: int | None = None) -> None:
        self.program = units._command()
        self.threads = threads
        done = subprocess.run([*self.program, "commands"], capture_output=True, text=True, encoding="utf-8", check=True)
        self.catalog = json.loads(done.stdout)
        self._commands = {c["name"]: c for c in self.catalog["commands"]}

    def options(self, command: str) -> dict[str, dict[str, Any]]:
        """The options of `command` by Python name, as the program lists them."""
        if command not in self._commands:
            raise ValueError(f"mantra has no command {command!r}")
        return {a["id"]: a for a in self._commands[command]["arguments"]}

    def run(self, command: str, *documents: Any, **options: Any) -> Run:
        """Run one command. A dict among `documents` or `options` is written to a file for it;
        `None` leaves an option at the program's default. The exit status is in the returned `Run`."""
        known = self.options(command)
        positional = sorted((a for a in known.values() if a["positional"]), key=lambda a: a["positional"])
        if len(documents) != len(positional):
            raise ValueError(f"mantra {command} takes {[a['id'] for a in positional]}")
        options = {k: v for k, v in options.items() if v is not None}
        if self.threads is not None and "threads" in known:
            options.setdefault("threads", self.threads)
        for name, value in options.items():
            if name not in known or known[name]["positional"]:
                raise ValueError(f"mantra {command} has no option {name!r}")
            allowed = known[name].get("possible_values") or []
            allowed = [v["name"] if isinstance(v, dict) else v for v in allowed]
            if allowed and str(value) not in allowed:
                raise ValueError(f"mantra {command}: {name} is one of {allowed}, not {value!r}")
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)

            def as_argument(value: Any, name: str) -> str:
                if isinstance(value, (dict, list)):
                    path = folder / f"{name}.json"
                    path.write_bytes(json.dumps(value).encode())
                    return str(path)
                return str(value)

            arguments = [as_argument(d, a["id"]) for d, a in zip(documents, positional)]
            for name, value in options.items():
                flag = f"--{known[name]['long']}"
                if known[name]["action"] == "set_true":
                    arguments += [flag] if value else []
                else:
                    arguments += [flag, as_argument(value, name)]
            output = folder / "output.json"
            keep = "output" in known and "output" not in options
            if keep:
                arguments += ["--output", str(output)]
            done = subprocess.run([*self.program, command, *arguments], capture_output=True, text=True, encoding="utf-8")
            text = output.read_text(encoding="utf-8") if keep and output.exists() else done.stdout
            result = None
            if done.returncode == 0 and text.strip():
                try:
                    result = json.loads(text)
                except json.JSONDecodeError:
                    result = text
        return Run(command, arguments, done.returncode, done.stderr, result)

    def inspect(self, package: dict[str, Any]) -> Run:
        return self.run("inspect-model", package)

    def simulate(self, package: dict[str, Any], events: dict[str, Any], *, seed: int | None = None, **options: Any) -> Run:
        return self.run("simulate", package, events, seed=seed, **options)

    def evaluate(
        self, package: dict[str, Any], events: dict[str, Any], *, objective: str, held: dict[str, Any] | None, **options: Any
    ) -> Run:
        """`held` has no default: pass the certificate's `held_parameter_request`, or `None` to hold nothing."""
        return self.run(
            "evaluate-population", package, events, population_objective=objective, held_request=held, **options
        )

    def fit(
        self,
        package: dict[str, Any],
        events: dict[str, Any],
        *,
        objective: str,
        optimizer: str,
        held: dict[str, Any] | None,
        **options: Any,
    ) -> Run:
        """Objective, optimizer and holds are the caller's; a PharmPy estimation step chooses none."""
        return self.run(
            "fit", package, events, population_objective=objective, optimizer=optimizer, held_request=held, **options
        )

    def diagnostics(
        self, package: dict[str, Any], events: dict[str, Any], *, held: dict[str, Any] | None, **options: Any
    ) -> Run:
        return self.run("diagnostics", package, events, held_request=held, **options)
