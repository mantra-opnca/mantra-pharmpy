"""A dataset's rows into MANTRA records: what is kept, what is refused, and that a bound data set
gives each subject the likelihood an independent evaluator gives it."""

import json

import pharmpy.modeling as pm
import pytest
from reference import Reference, normal_nll, prior_nll
from support import adapter_cli
from support import mantra as run_mantra
from test_external_import import PHENO, WEIGHT

from mantra_pharmpy import BindingRefused, bind, from_pharmpy, propose_binding

UNITS = {"time": "h", "amount": "mg", "concentration": "mg/L"}
HEAD = "ID,TIME,AMT,RATE,EVID,MDV,ADDL,II,SS,CMT,DV,WGT"
STREAM = """$PROBLEM p
$INPUT ID TIME AMT RATE EVID MDV ADDL II SS CMT DV WGT
$DATA d.csv IGNORE=@{filters}
$SUBROUTINE ADVAN1 TRANS2
$PK
CL=THETA(1)*WGT*EXP(ETA(1))
V=THETA(2)
S1=V
$ERROR
Y=F*(1+EPS(1))
$THETA (0,0.05) (0,20)
$OMEGA 0.09
$SIGMA 0.04
"""
MODEL_UNITS = {"THETA_1": "L/h/kg", "CL": "L/h", "THETA_2": "L", "V": "L", "S1": "L", "SIGMA_1_1": "1",
               "endpoints.DV": "mg/L"}
VARYING = {"WGT": {"kind": "time_varying", "unit": "kg", "imputation": "step_backward"}}


def imported(tmp_path, rows, filters="", stream=STREAM):
    (tmp_path / "d.csv").write_bytes(("\n".join([HEAD, *rows]) + "\n").encode())
    (tmp_path / "m.mod").write_bytes(stream.replace("{filters}", filters).encode())
    model = pm.read_model(tmp_path / "m.mod")
    return model, from_pharmpy(model, unit_overrides=MODEL_UNITS, covariates=VARYING)


def compare_subjects(tmp_path, model, package, events, eta, covariates, tolerance):
    """MANTRA's conditional NLL of every subject of `events` against the reference on `model.dataset`."""
    effects = [e for b in package["scientific_model"]["random_effects"] for e in b["effects"]]
    omega = package["scientific_model"]["random_effects"][0]["covariance"]
    vector = [eta * (-1) ** i for i in range(len(effects))]
    subjects = sorted({r["subject"] for r in events["records"]})
    (tmp_path / "model.json").write_bytes(json.dumps(package).encode())
    (tmp_path / "events.json").write_bytes(json.dumps(events).encode())
    (tmp_path / "point.json").write_bytes(json.dumps(
        {"schema_version": "mantra.evaluation-point/v1alpha1", "eta": {s: vector for s in subjects}}).encode())
    out = json.loads(run_mantra("evaluate-point", tmp_path / "model.json", tmp_path / "events.json", "--point",
                                tmp_path / "point.json", "--chart", "natural").stdout)
    got = {s["subject"]: s["conditional_nll"] for s in out["subjects"]}
    reference = Reference(model, {}, dict(zip(effects, vector)))
    assert set(got) == {str(i) for i in model.dataset["ID"].unique()}
    for subject, block in model.dataset.groupby("ID"):
        rows = [(float(r.TIME), {c: float(getattr(r, c)) for c in covariates}) for r in block.itertuples()]
        doses = [(float(r.TIME) + k * float(getattr(r, "II", 0)), "CENTRAL", float(r.AMT))
                 for r in block.itertuples() if r.AMT > 0 for k in range(int(getattr(r, "ADDL", 0)) + 1)]
        observed = [r for r in block.itertuples() if r.AMT == 0 and not getattr(r, "MDV", 0)]
        states = reference.predictions(rows, doses, [float(r.TIME) for r in observed])
        total = prior_nll(vector, omega)
        for r, state in zip(observed, states):
            mean, variance = reference.law(state, {c: float(getattr(r, c)) for c in covariates}, float(r.TIME))
            total += normal_nll(float(r.DV), mean, variance)
        assert got[str(subject)] == pytest.approx(total, rel=tolerance), subject


def test_pheno_binds_and_scores_every_subject(tmp_path):
    model = pm.load_example_model("pheno")
    model = model.replace(dataset=model.dataset[model.dataset["ID"] <= 3])
    package, certificate = from_pharmpy(model, unit_overrides=PHENO, covariates=WEIGHT)
    proposal = propose_binding(model, certificate, {"units": UNITS})
    assert proposal.complete, (proposal.ledger["unresolved"], proposal.ledger["refused"])
    events, _ = bind(proposal)
    compare_subjects(tmp_path, model, package, events, 0.15, ["WGT", "APGR"], 1e-8)
    # Every line of the source file is accounted for, and the other subjects' rows are named as removed.
    lines = [r["line"] for r in proposal.ledger["rows"]] + [r["line"] for r in proposal.ledger["unfiltered_lines"]]
    assert sorted(lines) == list(range(1, max(lines) + 1))
    assert any(r["state"] == "removed" for r in proposal.ledger["rows"])


def test_a_repeated_covariate_value_is_kept_for_step_backward(tmp_path):
    """`bind-data` writes a series where it changes, so 90 kg would reach back over a row that says 70."""
    rows = ["1,0,100,0,1,1,0,0,0,1,0,70", "1,5,0,0,0,0,0,0,0,1,3,70", "1,12,0,0,0,0,0,0,0,1,1.5,140",
            "2,0,100,0,1,1,1,6,0,1,0,60", "2,5,0,0,0,0,0,0,0,1,3,60", "2,8,0,0,0,0,0,0,0,1,4,60",
            "2,20,0,0,0,0,0,0,0,1,1.5,30"]
    model, (package, certificate) = imported(tmp_path, rows)
    proposal = propose_binding(model, certificate, {"units": UNITS})
    assert proposal.ledger["restored_series_values"]
    events, _ = bind(proposal)
    compare_subjects(tmp_path, model, package, events, 0.2, ["WGT"], 1e-7)


def test_a_compartment_number_comes_from_the_control_stream(tmp_path):
    model, (_, certificate) = imported(tmp_path, ["1,0,100,0,1,1,0,0,0,2,0,70", "1,5,0,0,0,0,0,0,0,1,3,70"])
    ledger = propose_binding(model, certificate, {"units": UNITS}).ledger
    assert [u["decision"] for u in ledger["unresolved"]] == ["compartments"]
    assert propose_binding(model, certificate, {"units": UNITS, "compartments": {"2": "CENTRAL"}}).complete


def test_filters_and_edits_are_in_the_ledger(tmp_path):
    rows = ["1,0,100,0,1,1,0,0,0,1,0,70", "1,5,0,0,0,0,0,0,0,1,3,70", "C1,6,0,0,0,0,0,0,0,1,3,70",
            "1,7,0,0,0,0,0,0,0,1,999,70", "1,9,0,0,0,0,0,0,0,1,0.3,70"]
    model, (_, certificate) = imported(tmp_path, rows, " IGNORE=(DV.EQ.999)")
    ledger = propose_binding(model, certificate, {"units": UNITS}).ledger
    assert {r["line"]: r["state"] for r in ledger["unfiltered_lines"]} == {1: "ignored", 4: "ignored", 5: "filtered"}
    assert [r["line"] for r in ledger["rows"]] == [2, 3, 6]

    halved = pm.transform_blq(model, method="m5", lloq=1.0)
    ledger = propose_binding(halved, certificate, {"units": UNITS}).ledger
    row = next(r for r in ledger["rows"] if r["line"] == 6)
    assert row["changed"] == {"DV": {"source": "0.3", "effective": "0.5"}}
    assert "No value below a limit was made a censored record" in ledger["notes"][0]

    dropped = pm.transform_blq(model, method="m1", lloq=1.0)
    ledger = propose_binding(dropped, certificate, {"units": UNITS}).ledger
    assert [(r["line"], r["state"]) for r in ledger["rows"]] == [(2, "kept"), (3, "kept"), (6, "removed")]


def test_rows_keep_their_lines_when_pharmpy_renumbers_them(tmp_path):
    """Subject 1 has no observation, so PharmPy drops it; M1 then deletes by a new `$DATA` filter and
    leaves the old labels on the rows that stay."""
    rows = ["1,0,100,0,1,1,0,0,0,1,0,70", "2,0,100,0,1,1,0,0,0,1,0,71", "2,5,0,0,0,0,0,0,0,1,3,72",
            "2,9,0,0,0,0,0,0,0,1,0.3,73"]
    model, (_, certificate) = imported(tmp_path, rows)
    ledger = propose_binding(model, certificate, {"units": UNITS}).ledger
    assert [(r["line"], r["state"]) for r in ledger["rows"]] == [(2, "removed"), (3, "kept"), (4, "kept"), (5, "kept")]
    proposal = propose_binding(pm.transform_blq(model, method="m1", lloq=1.0), certificate, {"units": UNITS})
    assert [(r["line"], r["state"]) for r in proposal.ledger["rows"]] == [
        (2, "removed"), (3, "kept"), (4, "kept"), (5, "removed")]
    assert not any("changed" in r for r in proposal.ledger["rows"])

    renumbered = model.dataset.iloc[::-1].reset_index(drop=True)
    ledger = propose_binding(model.replace(dataset=renumbered), certificate, {"units": UNITS}).ledger
    assert "row_lineage" in {u["decision"] for u in ledger["unresolved"]}


@pytest.mark.parametrize(
    ("row", "why"),
    [
        ("1,12,100,0,1,1,0,12,1,1,0,70", "steady-state"),
        ("1,12,0,0,3,1,0,0,0,1,0,70", "a reset"),
        ("1,12,100,0,4,1,0,0,0,1,0,70", "a reset with a dose"),
        ("1,12,0,0,2,1,0,0,0,1,0,70", "other-type"),
    ],
)
def test_a_row_mantra_cannot_bind_is_refused_by_line(tmp_path, row, why):
    model, (_, certificate) = imported(tmp_path, ["1,0,100,0,1,1,0,0,0,1,0,70", "1,5,0,0,0,0,0,0,0,1,3,70", row])
    proposal = propose_binding(model, certificate, {"units": UNITS})
    assert proposal.profile is None
    assert proposal.ledger["refused"][0]["line"] == 4 and why in proposal.ledger["refused"][0]["why"]
    with pytest.raises(BindingRefused, match="line 4"):
        bind(proposal)


@pytest.mark.parametrize(("code", "why"), [(-2.0, "modelled duration"), (-1.0, "modelled rate")])
def test_a_negative_rate_needs_a_model_source(tmp_path, code, why):
    """PharmPy reads such a file as a model with `D1` or `R1`; where the model has neither, the row
    asks for a quantity nothing computes."""
    model, (_, certificate) = imported(tmp_path, ["1,0,100,0,1,1,0,0,0,1,0,70", "1,5,0,0,0,0,0,0,0,1,3,70"])
    data = model.dataset.copy()
    data.loc[1, "RATE"] = code
    ledger = propose_binding(
        model.replace(dataset=data), certificate, {"units": UNITS}
    ).ledger
    assert ledger["refused"][0]["line"] == 2 and why in ledger["refused"][0]["why"]


def test_what_is_not_declared_is_asked_for(tmp_path):
    model, (_, certificate) = imported(tmp_path, ["1,0,100,0,1,1,0,0,0,1,0,70", "1,5,0,0,0,0,0,0,0,1,3,."])
    asked = {u["decision"] for u in propose_binding(model, certificate).ledger["unresolved"]}
    assert asked >= {"units.time", "units.amount", "units.concentration", "missing_as_read.WGT"}
    decisions = {"units": UNITS, "missing_as_read": ["WGT"]}
    assert propose_binding(model, certificate, decisions).complete


def test_moxo_rows_that_reset_or_assume_steady_state_are_refused():
    from test_external_import import pm as modeling

    model = modeling.load_example_model("moxo")
    units = {"POP_CL": "L/h", "POP_V": "L", "POP_KA": "1/h", "LAG": "h", "SIGMA_1_1": "1", "CL": "L/h", "V": "L",
             "KA": "1/h", "ALAG1": "h", "K": "1/h", "S2": "L", "endpoints.DV": "mg/L"}
    _, certificate = from_pharmpy(model, unit_overrides=units)
    proposal = propose_binding(model, certificate, {"units": UNITS})
    assert not proposal.complete
    assert any("steady-state" in r["why"] or "reset" in r["why"] for r in proposal.ledger["refused"])


def test_command_line(tmp_path):
    imported(tmp_path, ["1,0,100,0,1,1,0,0,0,1,0,70", "1,5,0,0,0,0,0,0,0,1,3,70"])
    for name, value in (("units", MODEL_UNITS), ("covariates", VARYING),
                        ("decisions", {"units": UNITS})):
        (tmp_path / f"{name}.json").write_bytes(json.dumps(value).encode())
    path = tmp_path.joinpath
    adapter_cli("import-model", path("m.mod"), "-o", path("model.json"), "--units", path("units.json"),
                "--covariates", path("covariates.json"), "--certificate", path("certificate.json"))
    outputs = ["--ledger-output", path("ledger.json"), "--profile-output", path("profile.json"),
               "--csv-output", path("data.csv"), "--events-output", path("events.json")]
    done = adapter_cli("propose-binding", path("m.mod"), "--certificate", path("certificate.json"), *outputs, check=False)
    assert done.returncode == 1 and path("ledger.json").exists() and not path("profile.json").exists()
    adapter_cli("propose-binding", path("m.mod"), "--certificate", path("certificate.json"),
                "--decisions", path("decisions.json"), *outputs)
    run_mantra("evaluate-population", path("model.json"), path("events.json"))
