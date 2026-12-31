"""Unit certification of the PharmPy transport (issue #71)."""

import copy
import json
from pathlib import Path

import pytest

pytest.importorskip("pharmpy")

from support import ROOT
from mantra_pharmpy import units  # noqa: E402
from mantra_pharmpy.adapter import export_envelope, import_envelope  # noqa: E402
from mantra_pharmpy.from_pharmpy import from_pharmpy  # noqa: E402
from mantra_pharmpy.ir import dump_mantra_ir, load_mantra_ir  # noqa: E402
from mantra_pharmpy.to_pharmpy import to_pharmpy  # noqa: E402



def _package(endpoint_unit: str | None = "mg/L") -> dict:
    package = json.loads((ROOT / "fixtures" / "one_compartment_oral.model.json").read_text(encoding="utf-8"))
    if endpoint_unit is not None:
        package["scientific_model"]["endpoints"][0]["unit"] = {"symbol": endpoint_unit}
    return package


def _classes(entries):
    return {e["construct"]: e["class"] for e in entries if e["construct"].startswith("units.")}


def test_the_envelope_certifies_every_unit_as_preserved_and_carries_the_endpoint_unit():
    package = _package()
    envelope = export_envelope(package)
    classes = _classes(envelope["translation"])
    assert classes["units.parameters.CL"] == "unit_preserved"
    assert classes["units.individual_parameters.V_i"] == "unit_preserved"
    assert classes["units.endpoints.DV"] == "unit_preserved"
    assert envelope["scientific_model"]["scientific_model"]["endpoints"][0]["unit"] == {
        "symbol": "mg/L"
    }
    rebuilt, certificate = import_envelope(envelope)
    assert certificate["accepted"] is True
    assert rebuilt == package


def test_spellings_are_classified_by_dimension_and_scale_not_by_string():
    equivalent = units.classify("parameters.C", "mg/L", "ug/mL")
    assert equivalent["class"] == "unit_equivalent"
    rescaled = units.classify("parameters.V", "L", "mL")
    assert rescaled["class"] == "unit_rescaled"
    assert rescaled["factor"] == pytest.approx(1000.0)
    other_dimension = units.classify("parameters.CL", "L/h", "L")
    assert other_dimension["class"] == "unsupported"
    assert units.classify("parameters.X", "flurble", "L")["class"] == "unsupported"
    # Only preserved and equivalent translations are accepted; a rescale needs an explicit conversion.
    assert equivalent["class"] in units.ACCEPTED_UNIT_CLASSES
    assert rescaled["class"] not in units.ACCEPTED_UNIT_CLASSES


def test_a_lost_or_missing_unit_is_never_defaulted():
    assert units.classify("parameters.CL", None, "L/h")["class"] == "unsupported"
    assert units.classify("parameters.CL", "L/h", None)["class"] == "unsupported"
    source, result = _package(), copy.deepcopy(_package())
    result["scientific_model"]["parameters"][0]["unit"] = {"symbol": "mL/min"}
    del result["scientific_model"]["endpoints"][0]["unit"]
    classes = _classes(units.certify(source, result))
    assert classes["units.parameters.CL"] == "unit_rescaled"  # L/h -> mL/min, factor 60000
    assert classes["units.endpoints.DV"] == "unsupported"


def test_dump_refuses_to_assume_a_missing_unit_unless_the_caller_reports_it():
    ir = load_mantra_ir(_package())
    ir.parameters[0].unit = None
    with pytest.raises(ValueError, match="no unit"):
        dump_mantra_ir(ir)
    missing: list[str] = []
    package = dump_mantra_ir(ir, missing_units=missing)
    assert missing == [f"parameters.{ir.parameters[0].id}"]
    assert package["scientific_model"]["parameters"][0]["unit"] == {"symbol": "1"}


def test_a_model_that_did_not_come_from_mantra_reports_its_missing_units_as_unsupported():
    model, _ = to_pharmpy(_package())
    foreign = model.replace(description="")
    package, certificate = from_pharmpy(foreign)
    classes = _classes(certificate["entries"])
    assert classes["units.parameters.CL"] == "unsupported"
    assert classes["units.individual_parameters.CL_i"] == "unsupported"
    assert certificate["accepted"] is False


def test_volume_is_recognised_by_dimension():
    assert units.is_volume("L") and units.is_volume("mL") and units.is_volume("dL")
    assert not units.is_volume("mg") and not units.is_volume(None)


def _opioids() -> dict:
    return json.loads((ROOT / "fixtures" / "opioids.unit-definitions.json").read_text(encoding="utf-8"))


def test_a_conversion_through_a_declared_definition_is_classified_and_never_accepted():
    # Issue #240: under the package's definitions a molar or potency rescale is its own class.
    definitions = _opioids()
    molar = units.classify("parameters.C", "mg{morphine}/L", "nmol{morphine}/L", definitions)
    assert molar["class"] == "unit_rescaled_by_definition"
    assert molar["basis"] == "molar_mass"
    assert molar["factor"] == pytest.approx(1e6 / 285.34)
    assert molar["unit_definitions"]
    potency = units.classify("parameters.D", "mg{hydromorphone}", "mg{morphine}", definitions)
    assert potency["class"] == "unit_rescaled_by_definition"
    assert potency["basis"] == "equivalence"
    assert potency["factor"] == pytest.approx(4.0)
    # Two substances neither of which is the other's reference never convert.
    assert (
        units.classify("parameters.E", "mg{hydromorphone}", "mg{oxycodone}", definitions)["class"]
        == "unsupported"
    )
    # A plain rescale of one substance is still a rescale; a respelling is still equivalent.
    assert (
        units.classify("parameters.F", "mg{morphine}", "ug{morphine}", definitions)["class"]
        == "unit_rescaled"
    )
    assert (
        units.classify("parameters.G", "mg{morphine}/L", "ug{morphine}/mL", definitions)["class"]
        == "unit_equivalent"
    )
    for entry in (molar, potency):
        assert entry["class"] not in units.ACCEPTED_UNIT_CLASSES


def test_embedded_unit_definitions_cross_the_round_trip_and_are_certified():
    package = _package("nmol{morphine}/L")
    package["scientific_model"]["unit_definitions"] = _opioids()
    for p in package["scientific_model"]["parameters"]:
        if p["id"] == "SIGMA_ADD":
            p["unit"] = {"symbol": "nmol{morphine}/L"}
    envelope = export_envelope(package)
    classes = _classes(envelope["translation"])
    assert classes["units.definitions"] == "unit_preserved"
    assert envelope["scientific_model"]["scientific_model"]["unit_definitions"] == _opioids()
    rebuilt, certificate = import_envelope(envelope)
    assert certificate["accepted"] is True
    assert rebuilt == package
    # Definitions lost in translation are not certified.
    lost = units.certify_definitions(_opioids(), None)
    assert lost["class"] not in units.ACCEPTED_UNIT_CLASSES
