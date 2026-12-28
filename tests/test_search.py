"""The candidates of a search space: the same set PharmPy enumerates, each with a package or a reason."""

import json

import pharmpy.modeling as pm
import pytest
from support import adapter_cli
from test_external_import import ORAL

from mantra_pharmpy import expand_search_space
from mantra_pharmpy.search import candidate_features

SPACE = "ABSORPTION([FO,ZO]);ELIMINATION([FO,MM]);PERIPHERALS(0..1);LAGTIME([OFF,ON])"
UNITS = ORAL | {
    "POP_QP1": "L/h", "QP1": "L/h", "POP_VP1": "L", "VP1": "L", "POP_CLMM": "L/h", "CLMM": "L/h",
    "POP_KM": "mg/L", "KM": "mg/L", "POP_MDT": "h", "MDT": "h", "duration_CENTRAL": "h",
}


@pytest.fixture(scope="module")
def expanded():
    return expand_search_space(pm.create_basic_pk_model("oral"), SPACE, unit_overrides=UNITS)


def test_every_candidate_is_accounted_for(expanded):
    packages, manifest = expanded
    entries = manifest["candidates"]
    assert manifest["source_expression"] == SPACE
    assert len(entries) == 16 == sum(manifest["counts"].values())
    assert set(packages) == {e["id"] for e in entries if e["status"] == "translated"}
    assert all(e["status"] == "translated" or e["reason"] for e in entries)
    assert manifest["counts"]["translated"] == 16, [e for e in entries if e["status"] != "translated"]
    assert len({e["package_sha256"] for e in entries}) == 16
    assert not {"rank", "best", "ofv"} & {k for e in entries for k in e}


def test_the_set_is_the_one_pharmpy_searches():
    """PharmPy's exhaustive search: its base model plus each combination of the features it lacks."""
    from pharmpy.mfl import ModelFeatures

    try:
        from pharmpy.tools.modelsearch.algorithms import all_combinations
    except ImportError:
        from pharmpy.tools.mfl.helpers import all_combinations
    base = {"Absorption": "ABSORPTION(FO)", "Elimination": "ELIMINATION(FO)", "Peripherals": "PERIPHERALS(0)",
            "LagTime": "LAGTIME(OFF)"}
    model = pm.create_basic_pk_model("oral")
    functions = {(type(f).__name__, str(f)): None for f in ModelFeatures.create(SPACE).expand(model)
                 if str(f) not in base.values()}
    theirs = {frozenset((base | {k: v for k, v in combo}).values()) for combo in all_combinations(functions)}
    theirs.add(frozenset(base.values()))
    ours = {frozenset(map(str, c)) for c in candidate_features(model, SPACE)}
    assert ours == theirs


def test_a_candidate_without_a_package_keeps_its_reason():
    model = pm.create_basic_pk_model("oral")
    packages, manifest = expand_search_space(model, "ABSORPTION([FO,WEIBULL]);PERIPHERALS(0..1)", unit_overrides=ORAL)
    by_features = {tuple(e["features"]): e for e in manifest["candidates"]}
    assert by_features["ABSORPTION(FO)", "PERIPHERALS(0)"]["status"] == "translated"
    missing_unit = by_features["ABSORPTION(FO)", "PERIPHERALS(1)"]
    assert missing_unit["status"] == "refused" and "POP_QP1" in missing_unit["reason"]
    assert len(manifest["candidates"]) == 4 and len(packages) == 1
    with pytest.raises(ValueError, match="only structural PK features"):
        expand_search_space(model, "IIV([CL],EXP)")


def test_command_line(tmp_path):
    from mantra_pharmpy.cli import _write_pharmpy_model

    _write_pharmpy_model(pm.create_basic_pk_model("oral"), tmp_path / "m.json")
    (tmp_path / "units.json").write_bytes(json.dumps(UNITS).encode())
    run = adapter_cli("expand-search", tmp_path / "m.json", "--mfl", "PERIPHERALS(0..1)", "--units",
                      tmp_path / "units.json", "--output-directory", tmp_path / "out")
    assert run.returncode == 0, run.stderr
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "candidate_1.model.json", "candidate_2.model.json", "manifest.json"]
