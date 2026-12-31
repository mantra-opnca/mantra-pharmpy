"""Unit certification for the PharmPy transport (issue #71).

PharmPy has no unit concept, so units cross the adapter as MANTRA metadata. The certificate must
not treat that as either fully trusted or fully lost: every unit-bearing construct is classified
by what actually happened to its spelling and meaning.

* ``unit_preserved`` — the authored UCUM spelling is identical on both sides.
* ``unit_equivalent`` — a different spelling of the same dimension *and* scale (``mg/L`` and
  ``ug/mL``); no number changes.
* ``unit_rescaled`` — the same dimension at a different scale (``L`` and ``mL``). Every number
  in that unit would have to be multiplied by the factor, so this is never accepted without an
  explicit conversion; the factor is reported.
* ``unit_rescaled_by_definition`` — the two units differ by a declared molar mass or potency
  equivalence (issue #240, ``mg{morphine}`` and ``nmol{morphine}``) under the package's unit
  definitions. Like ``unit_rescaled`` it is never accepted; the factor, its basis and the
  definitions' digest are reported.
* ``unsupported`` — the other side has no unit, an unparseable one, or another dimension. Nothing
  is assumed, in particular a missing unit is never defaulted to ``1``.

A package that embeds unit definitions (``scientific_model.unit_definitions``) is compared under
them, so a substance-tagged unit agrees only with the same substance; the definitions themselves
cross as metadata and are certified as one construct, ``units.definitions``.

Equivalence is decided by MANTRA's own unit engine (the ``mantra units`` subcommand) rather than by
a second UCUM implementation in Python, so the adapter and the compiler cannot disagree about what
``mg/L`` means. The engine is only consulted when two spellings differ.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

ACCEPTED_UNIT_CLASSES = frozenset({"unit_preserved", "unit_equivalent"})
_TOLERANCE = 1e-9


class UnitEngineUnavailable(RuntimeError):
    """The MANTRA unit engine could not be run, so two different spellings cannot be compared."""


def _command() -> list[str]:
    explicit = os.environ.get("MANTRA_BIN")
    if explicit:
        return [explicit]
    explicit_root = os.environ.get("MANTRA_ROOT")
    roots = [Path(explicit_root)] if explicit_root else []
    roots.append(Path(__file__).resolve().parents[4])
    for root in roots:
        for candidate in (
            root / "target" / "release" / "mantra",
            root / "target" / "debug" / "mantra",
        ):
            if candidate.exists():
                return [str(candidate)]
    on_path = shutil.which("mantra")
    if on_path:
        return [on_path]
    for root in roots:
        if (root / "Cargo.toml").exists() and shutil.which("cargo"):
            return [
                "cargo",
                "run",
                "-q",
                "--release",
                "-p",
                "mantra-cli",
                "--manifest-path",
                str(root / "Cargo.toml"),
                "--",
            ]
    raise UnitEngineUnavailable(
        "no `mantra` binary found: set MANTRA_BIN or MANTRA_ROOT, or build the workspace"
    )


@lru_cache(maxsize=None)
def compare(source: str, target: str, definitions: str | None = None) -> dict[str, Any]:
    """`mantra units SOURCE --to TARGET` as a dict (validity, dimension, commensurability, factor).

    `definitions` is a unit-definitions document as canonical JSON text (issue #240); with one, the
    comparison is substance-aware and the result carries the declared `conversion`, if any.
    """
    try:
        if definitions is None:
            completed = subprocess.run(
                [*_command(), "units", source, "--to", target],
                check=True,
                capture_output=True,
                text=True, encoding="utf-8",
            )
        else:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "unit-definitions.json"
                path.write_bytes(definitions.encode())
                completed = subprocess.run(
                    [*_command(), "units", source, "--to", target, "--unit-definitions", str(path)],
                    check=True,
                    capture_output=True,
                    text=True, encoding="utf-8",
                )
    except (OSError, subprocess.CalledProcessError) as error:
        raise UnitEngineUnavailable(f"`mantra units` failed: {error}") from error
    return json.loads(completed.stdout)


def _definitions_text(definitions: dict[str, Any] | None) -> str | None:
    return None if definitions is None else json.dumps(definitions, sort_keys=True)


@lru_cache(maxsize=None)
def describe(symbol: str) -> dict[str, Any]:
    """`mantra units SYMBOL`: the parsed dimension and scale of one unit."""
    try:
        completed = subprocess.run(
            [*_command(), "units", symbol], check=True, capture_output=True, text=True, encoding="utf-8"
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise UnitEngineUnavailable(f"`mantra units` failed: {error}") from error
    return json.loads(completed.stdout)["from"]


def is_volume(symbol: str | None) -> bool:
    """Whether `symbol` is a unit of volume (a dimension check, not a spelling match)."""
    if symbol is None:
        return False
    if symbol == "L":
        return True
    info = describe(symbol)
    return bool(info.get("valid")) and info.get("dimension") == describe("L")["dimension"]


def classify(
    construct: str,
    source: str | None,
    target: str | None,
    definitions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The certificate entry for one unit-bearing construct translated `source` -> `target`,
    read under `definitions` (the package's unit definitions, issue #240) where given."""
    entry: dict[str, Any] = {"construct": f"units.{construct}"}
    if source is None or target is None:
        entry["class"] = "unsupported"
        entry["explanation"] = (
            f"unit {'missing on the source side' if source is None else 'lost in translation'}; "
            "no unit was assumed (in particular not `1`)"
        )
        return entry
    if source == target:
        entry["class"] = "unit_preserved"
        entry["explanation"] = f"authored UCUM spelling `{source}` preserved verbatim"
        return entry
    try:
        result = compare(source, target, _definitions_text(definitions))
    except UnitEngineUnavailable as error:
        entry["class"] = "unsupported"
        entry["explanation"] = f"`{source}` became `{target}` and the unit engine is unavailable: {error}"
        return entry
    if not (result["from"].get("valid") and result["to"].get("valid")):
        entry["class"] = "unsupported"
        entry["explanation"] = f"`{source}` -> `{target}`: not both valid UCUM"
    elif not result["commensurable"] and "conversion" in result:
        conversion = result["conversion"]
        entry["class"] = "unit_rescaled_by_definition"
        entry["explanation"] = (
            f"`{source}` -> `{target}` rescales every value by {conversion['factor']:.12g} through "
            f"a declared {conversion['basis']}; an explicit conversion is required"
        )
        entry["factor"] = conversion["factor"]
        entry["basis"] = conversion["basis"]
        entry["unit_definitions"] = result.get("unit_definitions")
    elif not result["commensurable"]:
        entry["class"] = "unsupported"
        entry["explanation"] = (
            f"`{source}` ({result['from']['dimension']}) and `{target}` "
            f"({result['to']['dimension']}) are different dimensions"
        )
    elif abs(result["factor"] - 1.0) <= _TOLERANCE:
        entry["class"] = "unit_equivalent"
        entry["explanation"] = f"`{source}` and `{target}` are the same dimension and scale"
    else:
        entry["class"] = "unit_rescaled"
        entry["explanation"] = (
            f"`{source}` -> `{target}` rescales every value by {result['factor']:.12g}; "
            "an explicit conversion is required"
        )
        entry["factor"] = result["factor"]
    return entry


def unit_map(package: dict[str, Any]) -> dict[str, str | None]:
    """Every authored unit in a MANTRA package, keyed by a stable construct name."""
    model = package.get("scientific_model", {})

    def symbol(unit: Any) -> str | None:
        if isinstance(unit, dict):
            return unit.get("symbol")
        return unit if isinstance(unit, str) else None

    units: dict[str, str | None] = {}
    for p in model.get("parameters", []):
        units[f"parameters.{p['id']}"] = symbol(p.get("unit"))
    for ip in model.get("individual_parameters", []):
        units[f"individual_parameters.{ip['id']}"] = symbol(ip.get("unit"))
    for ep in model.get("endpoints", []):
        if ep.get("unit") is not None:
            units[f"endpoints.{ep['id']}"] = symbol(ep.get("unit"))
    for component in model.get("components", []):
        for state, unit in (component.get("state_units") or {}).items():
            units[f"components.{component['id']}.state.{state}"] = symbol(unit)
    return units


def definitions_of(package: dict[str, Any]) -> dict[str, Any] | None:
    """A package's embedded unit definitions (issue #240), if any."""
    return package.get("scientific_model", {}).get("unit_definitions")


def certify_definitions(source: dict[str, Any] | None, result: dict[str, Any] | None) -> dict[str, Any]:
    """The certificate entry for the unit definitions themselves: preserved only when the round
    trip carries the identical document (compared as canonical JSON, as its digest is)."""
    entry: dict[str, Any] = {"construct": "units.definitions"}
    if source == result:
        entry["class"] = "unit_preserved"
        entry["explanation"] = "the embedded unit definitions are carried unchanged as metadata"
    elif result is None:
        entry["class"] = "unsupported"
        entry["explanation"] = (
            "the unit definitions were lost in translation, so substance-tagged units would read "
            "as UCUM reads them (issue #240)"
        )
    else:
        entry["class"] = "unsupported"
        entry["explanation"] = "the unit definitions changed in translation (issue #240)"
    return entry


def certify(source: dict[str, Any], result: dict[str, Any]) -> list[dict[str, Any]]:
    """One certificate entry per unit-bearing construct of `source`, compared with `result`."""
    definitions = definitions_of(source)
    theirs = unit_map(result)
    entries = []
    for construct, unit in unit_map(source).items():
        entries.append(classify(construct, unit, theirs.get(construct), definitions))
    for construct in theirs.keys() - unit_map(source).keys():
        entries.append(classify(construct, None, theirs[construct], definitions))
    if definitions is not None or definitions_of(result) is not None:
        entries.append(certify_definitions(definitions, definitions_of(result)))
    return entries
