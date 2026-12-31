"""The audit's P0 cases (issue #1): an edit of the source changes what MANTRA computes as it should,
or is refused with a certificate that names it. Expected values are closed forms, not adapter output."""

import json
import math

import pharmpy.modeling as pm
import pytest
import sympy
from pharmpy.model import (
    Assignment,
    CompartmentalSystem,
    CompartmentalSystemBuilder,
)
from support import adapter_cli, fixture
from support import mantra as run_mantra

from mantra_pharmpy import TranslationRefused, from_pharmpy, to_pharmpy

CONTROL = """$PROBLEM simple
$INPUT ID TIME AMT DV
$DATA simple.csv IGNORE=@
$SUBROUTINE ADVAN1 TRANS2
$PK
CL=THETA(1)
V=THETA(2)
S1={s1}
$ERROR
{error}
$THETA (0,4)
$THETA (0,20)
$SIGMA 0.04
$ESTIMATION METHOD=1 INTERACTION
$TABLE ID TIME DV FILE=sdtab
"""
UNITS = {
    "THETA_1": "L/h", "CL": "L/h", "THETA_2": "L", "V": "L", "S1": "L", "SIGMA_1_1": "1",
    "endpoints.DV": "mg/L",
}


def control(directory, error="IPRED=F\nY=IPRED*(1+EPS(1))", s1="V"):
    (directory / "simple.csv").write_bytes("ID,TIME,AMT,DV\n1,0,100,0\n1,1,0,4\n".encode())
    path = directory / "simple.mod"
    path.write_bytes(CONTROL.format(error=error, s1=s1).encode())
    return path


def oral():
    return to_pharmpy(fixture("one_compartment_oral.model.json"))[0]


def simulate(package, directory, times, dose=100.0, administration="iv", **fields):
    """Typical predictions of MANTRA itself (`simulate` runs at zero random effects)."""
    records = [
        {"subject": "1", "time": 0.0, "order": 0, "source_row": 0, "kind": "dose",
         "administration": administration, "amount": dose, **fields}
    ] if dose else []
    records += [
        {"subject": "1", "time": float(t), "order": None, "source_row": i + 1, "kind": "observation", "value": 1.0}
        for i, t in enumerate(times)
    ]
    events = {"schema_version": "mantra.events/v1alpha5",
              "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}
    (directory / "m.json").write_bytes(json.dumps(package).encode())
    (directory / "e.json").write_bytes(json.dumps(events).encode())
    rows = json.loads(run_mantra("simulate", directory / "m.json", directory / "e.json").stdout)
    return [r["prediction"] for r in rows if r["record_state"] == "observed"]


def oral_curve(t, dose=100.0, cl=4.0, v=20.0, ka=1.0):
    if t <= 0:
        return 0.0
    k = cl / v
    return dose * ka / (v * (ka - k)) * (math.exp(-k * t) - math.exp(-ka * t))


def rebuild(model, *, central=None, depot=None):
    """The oral model's system with compartments replaced by the given `Compartment.replace` fields."""
    system = model.statements.ode_system
    builder = CompartmentalSystemBuilder(system)
    for name, fields in (("CENTRAL", central), ("DEPOT", depot)):
        if fields:
            found = builder.find_compartment(name)
            if "lag_time" in fields:
                builder.set_lag_time(found, fields["lag_time"])
                found = builder.find_compartment(name)
            if "bioavailability" in fields:
                builder.set_bioavailability(found, fields["bioavailability"])
    return with_system(model, CompartmentalSystem(builder))


def with_system(model, system):
    s = model.statements
    return model.replace(statements=s.before_odes + system + s.after_odes)


# --- the prediction -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "s1", "scale"),
    [
        ("IPRED=F\nY=IPRED*(1+EPS(1))", "V", 1.0),
        ("IPRED=2*F\nY=IPRED*(1+EPS(1))", "V", 2.0),
        ("IPRED=F\nY=IPRED*(1+EPS(1))", "V/1000", 1000.0),
        ("Y=F*(1+EPS(1))", "V", 1.0),
        ("Y=F+F*EPS(1)", "V", 1.0),
        ("W=F\nCONC=F\nY=CONC+W*EPS(1)", "V", 1.0),
    ],
)
def test_the_source_prediction_is_the_mantra_prediction(tmp_path, error, s1, scale):
    package, certificate = from_pharmpy(pm.read_model(control(tmp_path, error, s1)), unit_overrides=UNITS)
    assert certificate["status"] == "verified" and certificate["accepted"] is True
    times = [1.0, 6.0]
    expected = [scale * 5.0 * math.exp(-0.2 * t) for t in times]
    assert simulate(package, tmp_path, times) == pytest.approx(expected, rel=1e-6)


# --- dosing -------------------------------------------------------------------------------------


def test_lag_time_moves_the_curve(tmp_path):
    package, certificate = from_pharmpy(rebuild(oral(), depot={"lag_time": sympy.Integer(2)}))
    assert certificate["accepted"] is True
    typical = {p["id"]: p["value"] for p in package["scientific_model"]["parameters"]}
    curve = lambda t: oral_curve(t, cl=typical["CL"], v=typical["V"], ka=typical["Ka"])  # noqa: E731
    times = [1.0, 1.9, 2.5, 6.0]
    assert simulate(package, tmp_path, times, administration="extravascular") == pytest.approx(
        [curve(t - 2.0) for t in times], rel=1e-6, abs=1e-12
    )


def test_bioavailability_scales_the_curve(tmp_path):
    whole, _ = from_pharmpy(oral())
    half, certificate = from_pharmpy(rebuild(oral(), depot={"bioavailability": sympy.Rational(1, 2)}))
    assert certificate["accepted"] is True
    times = [0.5, 2.0, 12.0]
    a = simulate(whole, tmp_path, times, administration="extravascular")
    b = simulate(half, tmp_path, times, administration="extravascular")
    assert b == pytest.approx([x / 2 for x in a], rel=1e-9)


def test_an_estimated_lag_reaches_the_dose(tmp_path):
    units = {"POP_MDT": "h", "MDT": "h"}
    early, certificate = from_pharmpy(pm.add_lag_time(oral()), unit_overrides=units)
    assert certificate["accepted"] is True
    late = json.loads(json.dumps(early))
    parameter = next(p for p in late["scientific_model"]["parameters"] if p["id"] == "POP_MDT")
    parameter["value"] += 1.0
    times = [3.0]
    assert simulate(early, tmp_path, times, administration="extravascular") != pytest.approx(
        simulate(late, tmp_path, times, administration="extravascular"), rel=1e-3
    )


def test_sequential_zero_order_absorption_infuses_the_depot(tmp_path):
    model = pm.set_seq_zo_fo_absorption(oral())
    package, certificate = from_pharmpy(
        model, unit_overrides={"POP_MDT": "h", "MDT": "h", "duration_DEPOT": "h", "endpoints.DV": "mg/L"}
    )
    assert certificate["accepted"] is True
    typical = {p["id"]: p["value"] for p in package["scientific_model"]["parameters"]}
    duration = 2 * typical["POP_MDT"]

    # The mean of the bolus curve over the infusion window, by Simpson's rule.
    def expected(t, n=400):
        end = min(duration, t)
        weights = [1 if i in (0, n) else (4 if i % 2 else 2) for i in range(n + 1)]
        curve = [oral_curve(t - end * i / n, cl=typical["CL"], v=typical["V"], ka=typical["Ka"]) for i in range(n + 1)]
        return sum(w * c for w, c in zip(weights, curve)) * end / n / 3 / duration

    times = [duration / 2, duration, duration + 3.0]
    assert simulate(package, tmp_path, times) == pytest.approx([expected(t) for t in times], rel=1e-5)


def test_zero_order_input_is_a_term_of_the_equation(tmp_path):
    bolus = to_pharmpy(fixture("two_compartment_iv_bolus.model.json"))[0]
    name = bolus.statements.ode_system.compartment_names[0]
    plain, _ = from_pharmpy(bolus)
    fed, certificate = from_pharmpy(pm.set_zero_order_input(bolus, name, 5))
    assert json.dumps(plain) != json.dumps(fed)
    assert certificate["accepted"] is True or certificate["status"] == "incomplete"
    # With no loss yet at t = 0 the amount grows at the input's rate.
    slope = simulate(fed, tmp_path, [1e-3], dose=1e-9)[0] / 1e-3
    assert slope == pytest.approx(5.0, rel=1e-2)


def test_an_initial_amount_is_an_initial_state(tmp_path):
    package, certificate = from_pharmpy(pm.set_initial_condition(oral(), "CENTRAL", 5))
    assert certificate["accepted"] is True
    assert "A_CENTRAL" not in {p["id"] for p in package["scientific_model"]["individual_parameters"]}
    typical = {p["id"]: p["value"] for p in package["scientific_model"]["parameters"]}
    k, v = typical["CL"] / typical["V"], typical["V"]
    got = simulate(package, tmp_path, [1e-9, 3.0], dose=1e-9, administration="extravascular")
    assert got == pytest.approx([5 / v, 5 / v * math.exp(-3 * k)], rel=1e-6)


# --- the observation law ------------------------------------------------------------------------


def _with_error_scale(piecewise):
    model = oral()
    statements = []
    for statement in model.statements:
        if isinstance(statement, Assignment) and statement.symbol.name == "Y":
            f = sympy.Symbol("IPRED")
            y = f + piecewise(f) * sympy.Symbol("SIGMA_PROP") * sympy.Symbol("EPS_PROP")
            y += sympy.Symbol("SIGMA_ADD") * sympy.Symbol("EPS_ADD")
            statement = Assignment.create("Y", y)
        statements.append(statement)
    return model.replace(statements=type(model.statements)(statements))


def test_a_guard_that_is_not_at_zero_is_refused():
    model = _with_error_scale(lambda f: sympy.Piecewise((999, f < 1), (f, True)))
    with pytest.raises(TranslationRefused, match="IPRED|A_CENTRAL|scale") as refused:
        from_pharmpy(model)
    assert refused.value.certificate["entries"][-1]["construct"] == "dependent_variables.Y"


def test_a_zero_guard_is_rewritten_and_said_to_be():
    package, certificate = from_pharmpy(
        _with_error_scale(lambda f: sympy.Piecewise((sympy.Float(2.225e-16), sympy.Eq(f, 0)), (f, True)))
    )
    assert certificate["accepted"] is True
    entry = next(e for e in certificate["entries"] if e["construct"].endswith("zero_guard"))
    assert entry["class"] == "equivalent_rewrite" and "exactly 0" in entry["explanation"]


def test_a_sparse_dvid_is_carried():
    model = oral().replace(dependent_variables={"Y": 7})
    _, certificate = from_pharmpy(model)
    assert certificate["endpoint_binding"] == [{"symbol": "Y", "dvid": 7, "endpoint": "DV"}]


# --- domains ------------------------------------------------------------------------------------


def _parameter(package, name):
    return next(p for p in package["scientific_model"]["parameters"] if p["id"] == name)


def test_an_unbounded_parameter_with_a_positive_start_is_real():
    package, _ = from_pharmpy(pm.set_lower_bounds(oral(), {"CL": -float("inf")}))
    assert _parameter(package, "CL")["domain"] == "real"


def test_a_variance_bound_becomes_a_standard_deviation_bound():
    model = pm.set_upper_bounds(pm.set_additive_error_model(oral()), {"sigma": 0.25})
    package, certificate = from_pharmpy(model, unit_overrides={"sigma": "mg/L"})
    assert certificate["accepted"] is True
    sigma = _parameter(package, "sigma")
    assert sigma["domain"]["bounded"]["upper"] if isinstance(sigma["domain"], dict) else sigma["upper"] == 0.5
    assert sigma["value"] == pytest.approx(math.sqrt(float(model.parameters["sigma"].init)))


def test_a_start_on_an_open_bound_is_refused():
    model = pm.set_upper_bounds(oral(), {"CL": 10.0})
    model = model.replace(parameters=model.parameters.set_initial_estimates({"CL": 10.0}))
    with pytest.raises(TranslationRefused, match="open interval"):
        from_pharmpy(model)


# --- metadata, units, certificate ---------------------------------------------------------------


def test_stale_metadata_does_not_hide_an_edit():
    """The description still says one-compartment; the model object has a peripheral."""
    package, _ = from_pharmpy(pm.add_peripheral_compartment(oral()))
    assert package["scientific_model"]["components"][0]["kind"] == "mammillary_linear"


@pytest.mark.parametrize("description", ["", "MANTRA-METADATA:{not json", "MANTRA-METADATA:[1]"])
def test_missing_or_broken_metadata_is_no_metadata(description):
    model = oral().replace(description=description)
    package, certificate = from_pharmpy(model)
    assert certificate["status"] == "incomplete" and certificate["accepted"] is False
    assert package["scientific_model"]["components"][0]["kind"] == "one_compartment_linear"


def test_a_nonsense_unit_is_refused():
    with pytest.raises(ValueError):
        from_pharmpy(oral(), unit_overrides={"CL": "xxxNONSENSE"})


def test_transit_compartments_have_a_prediction_mantra_compiles():
    package, certificate = from_pharmpy(
        pm.set_transit_compartments(oral(), 3),
        unit_overrides={"POP_MDT": "h", "MDT": "h", "endpoints.DV": "mg/L"},
    )
    assert certificate["accepted"] is True
    assert package["scientific_model"]["components"][0]["kind"] == "generic_ode"


def test_analysis_requests_are_listed_as_not_transferred():
    model = pm.add_estimation_step(oral(), "FOCE", interaction=True)
    _, certificate = from_pharmpy(model)
    assert certificate["accepted"] is True
    assert "FOCE" in json.dumps(certificate["not_transferred"])
    assert "estimation" in certificate["scope"]


def test_every_feature_of_an_accepted_source_has_a_target():
    _, certificate = from_pharmpy(oral())
    assert certificate["source_accounting"]
    assert all(row["target"] for row in certificate["source_accounting"])


def test_without_a_mantra_binary_nothing_is_verified(monkeypatch):
    from mantra_pharmpy import units, verify

    def missing():
        raise units.UnitEngineUnavailable("no mantra")

    verify.compile_check.cache_clear()
    monkeypatch.setattr(units, "_command", missing)
    try:
        _, certificate = from_pharmpy(oral())
    finally:
        verify.compile_check.cache_clear()
    assert certificate["accepted"] is False and certificate["verification"]["compiled"] is None


# --- the check itself ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda m: m["components"][0].update(clearance="V_i"),
        lambda m: m["endpoints"][0]["likelihood"].update(sigma_add="SIGMA_PROP", sigma_prop="SIGMA_ADD"),
        lambda m: m.update(dose_values={"lag": {"source": "literal", "value": 1.0}}),
        lambda m: m["components"][0].update(initial_state={"central": {"source": "literal", "value": 1.0}}),
        lambda m: m["individual_parameters"][0].update(expression={"op": "fixed", "id": "CL"}),
    ],
)
def test_the_verifier_refuses_a_wrong_package(corrupt):
    from mantra_pharmpy.errors import Refusal
    from mantra_pharmpy.verify import verify_package

    model = oral()
    package, _ = from_pharmpy(model)
    arguments = dict(variances=set(), state_names={"DEPOT": "depot", "CENTRAL": "central"}, occasions=None,
                     administration_ids=None, added={}, compile_package=False)
    verify_package(model, package, **arguments)
    corrupt(package["scientific_model"])
    with pytest.raises(Refusal, match="disagrees"):
        verify_package(model, package, **arguments)


def _kernel(kind, **properties):
    package = fixture("one_compartment_oral.model.json")
    model = package["scientific_model"]
    amount, rate = {"symbol": "mg"}, {"symbol": "mg/h"}
    extra = {"VMAX": (30.0, rate), "KM": (15.0, amount), "K0": (4.0, rate)}
    used = [name for name in extra if name in properties.values()]
    model["parameters"] = [p for p in model["parameters"] if p["id"] in ("V", "SIGMA_ADD", "SIGMA_PROP")] + [
        {"id": n, "value": extra[n][0], "unit": extra[n][1], "domain": "positive", "role": "structural"} for n in used
    ]
    model["random_effects"] = [{"id": "IIV", "effects": ["ETA_V"], "covariance": [[0.09]]}]
    model["individual_parameters"] = [
        {"id": "V_i", "unit": {"symbol": "L"}, "expression": {"op": "multiply", "args": [
            {"op": "fixed", "id": "V"}, {"op": "exp", "arg": {"op": "random_effect", "id": "ETA_V"}}]}}
    ] + [{"id": f"{n}_i", "unit": extra[n][1], "expression": {"op": "fixed", "id": n}} for n in used]
    model["components"] = [{"kind": kind, "id": "PK", "volume": "V_i", **{k: f"{v}_i" for k, v in properties.items()}}]
    return package


@pytest.mark.parametrize(
    ("kind", "properties", "rate"),
    [
        ("one_compartment_michaelis_menten", {"vmax": "VMAX", "km": "KM"}, lambda a: 30.0 * a / (15.0 + a)),
        ("one_compartment_zero_order_elimination", {"k0": "K0"}, lambda a: 4.0),
    ],
)
def test_a_nonlinear_kernel_exports_as_the_law_mantra_runs(tmp_path, kind, properties, rate):
    """MANTRA's own amount-time curve satisfies the differential equation the export states."""
    package = _kernel(kind, **properties)
    model, certificate = to_pharmpy(package)
    assert certificate["accepted"] is True
    volume, h = 20.0, 1e-3
    times = [2.0 - h, 2.0, 2.0 + h]
    a0, a1, a2 = (c * volume for c in simulate(package, tmp_path, times))
    assert (a0 - a2) / (2 * h) == pytest.approx(rate(a1), rel=1e-5)
    system = model.statements.ode_system
    exported = system.eqs[0].rhs._sympy_()
    amount = system.find_compartment("CENTRAL").amount._sympy_()
    values = {p.name: p.init for p in model.parameters}
    exported = exported.subs({amount: a1, "VMAX_i": values.get("VMAX", 0), "KM_i": values.get("KM", 0),
                              "K0_i": values.get("K0", 0)})
    assert -float(exported) == pytest.approx(rate(a1), rel=1e-9)
    assert from_pharmpy(model)[0]["scientific_model"] == package["scientific_model"]


# --- the command line ---------------------------------------------------------------------------


def test_cli_without_units_fails_and_writes_no_package(tmp_path):
    source = control(tmp_path)
    out, certificate, draft = tmp_path / "out.json", tmp_path / "cert.json", tmp_path / "draft.json"
    done = adapter_cli("import-model", source, "-o", out, "--certificate", certificate, check=False)
    assert done.returncode == 1 and not out.exists()
    assert "THETA_1" in done.stderr
    assert json.loads(certificate.read_text(encoding="utf-8"))["status"] == "incomplete"
    done = adapter_cli("import-model", source, "-o", out, "--draft-output", draft, check=False)
    assert done.returncode == 1 and draft.exists() and not out.exists()


def test_cli_refusal_writes_the_certificate_only(tmp_path):
    source = control(tmp_path, "IPRED=F\nIF (IPRED.LT.1) THEN\nW=999\nELSE\nW=IPRED\nENDIF\nY=IPRED+W*EPS(1)")
    out, certificate = tmp_path / "out.json", tmp_path / "cert.json"
    done = adapter_cli("import-model", source, "-o", out, "--certificate", certificate, check=False)
    assert done.returncode == 1 and not out.exists()
    written = json.loads(certificate.read_text(encoding="utf-8"))
    assert written["status"] == "refused" and written["entries"][-1]["class"] == "unsupported"


def test_cli_with_units_writes_a_verified_package(tmp_path):
    source, units, out = control(tmp_path), tmp_path / "units.json", tmp_path / "out.json"
    units.write_bytes(json.dumps(UNITS).encode())
    adapter_cli("import-model", source, "-o", out, "--units", units)
    run_mantra("inspect-model", out)
