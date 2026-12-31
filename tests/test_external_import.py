"""Models that never carried MANTRA metadata, compared with an independent evaluator record by record.

Each observation becomes its own subject with the doses and covariates before it, so
`mantra evaluate-point` gives that one record's contribution at a stated eta."""

import json

import pharmpy.modeling as pm
import pytest
import sympy
from reference import Reference, normal_nll, prior_nll
from support import mantra as run_mantra

from mantra_pharmpy import TranslationRefused, from_pharmpy

PK = {"POP_CL": "L/h", "POP_VC": "L", "CL": "L/h", "VC": "L", "V": "L", "sigma": "1", "endpoints.DV": "mg/L"}
ORAL = PK | {"POP_MAT": "h", "MAT": "h"}
DUAL = ORAL | {"POP_BIO": "1", "BIO": "1", "F_BIO": "1"}
WEIGHT = {"WGT": {"kind": "time_invariant", "unit": "kg"}, "APGR": {"kind": "time_invariant", "unit": "1"}}
PHENO = {
    "POP_CL": "L/h/kg", "POP_VC": "L/kg", "COVAPGR": "1", "SIGMA": "1", "TVCL": "L/h", "TVV": "L", "CL": "L/h",
    "VC": "L", "V": "L", "S1": "L", "endpoints.DV": "mg/L",
}


def from_text(tmp_path, text, data="ID,TIME,AMT,DV,WGT\n1,0,100,0,70\n1,1,0,4,70\n"):
    (tmp_path / "d.csv").write_bytes(data.encode())
    path = tmp_path / "m.mod"
    path.write_bytes(text.encode())
    return pm.read_model(path)


def check(tmp_path, model, *, units, doses, times, rows=None, covariates=None, ids=None, etas=(0.0, 0.2, -0.3),
          moved=1.0, series=(), tolerance=1e-5):
    """`doses` are `(time, compartment, administration, amount, record fields)`; `rows` are
    `(time, {column: value})`. Every parameter of the point is the start times `moved`."""
    package, certificate = from_pharmpy(model, unit_overrides=units, covariates=covariates, administration_ids=ids)
    assert certificate["status"] == "verified", certificate["entries"]
    scientific = package["scientific_model"]
    rows = rows or [(max(times), {})]
    declared = covariates or {}

    def declaration(name):
        return {"id": name, "value": {"type": "numeric", "unit": declared[name]["unit"], "lower": None, "upper": None},
                "missingness": {"policy": "forbidden"}}

    records, subjects = [], []
    endpoints = certificate["endpoint_binding"]
    for t in times:
        for bound in endpoints:
            subject = f"{t}/{bound['endpoint']}"
            subjects.append((subject, t, bound))
            for name, spec in declared.items():
                if spec["kind"] == "time_invariant":
                    records.append({"subject": subject, "time": 0.0, "order": None, "kind": "covariate_value",
                                    "covariate": name, "value": rows[0][1][name]})
                else:
                    records += [{"subject": subject, "time": time, "order": 0, "kind": "series_event",
                                 "series": name, "value": values[name]} for time, values in rows]
            records += [{"subject": subject, "time": time, "order": 1, "kind": "dose", "administration": administration,
                         "amount": amount, **fields} for time, _, administration, amount, fields in doses]
            records.append({"subject": subject, "time": t, "order": 2, "kind": "observation", "value": 3.0,
                            **({"endpoint": bound["endpoint"]} if len(endpoints) > 1 else {})})
    records.sort(key=lambda r: (r["subject"], r["time"], r["order"] or 0))
    for i, record in enumerate(records):
        record["source_row"] = i
    events = {"schema_version": "mantra.events/v1alpha5",
              "units": {"time": "h", "amount": "mg", "concentration": "mg/L"}, "records": records}
    invariant = [declaration(n) for n, s in declared.items() if s["kind"] == "time_invariant"]
    varying = [declaration(n) for n, s in declared.items() if s["kind"] == "time_varying"]
    events |= {"covariates": invariant} if invariant else {}
    events |= {"series": varying} if varying else {}
    effects = [e for block in scientific["random_effects"] for e in block["effects"]]
    omega = scientific["random_effects"][0]["covariance"]
    residuals = {p["id"] for p in scientific["parameters"] if p["role"] == "residual"}
    source = {p.name: float(p.init) * (moved if p.name not in {str(s) for d in model.random_variables for s in d.free_symbols} else 1.0)
              for p in model.parameters}
    point_parameters = {p["id"]: p["value"] * (1.0 if p["id"] in residuals else moved) for p in scientific["parameters"]}
    (tmp_path / "model.json").write_bytes(json.dumps(package).encode())
    (tmp_path / "events.json").write_bytes(json.dumps(events).encode())
    for eta in etas:
        vector = [eta * (-1) ** i for i in range(len(effects))]
        point = {"schema_version": "mantra.evaluation-point/v1alpha1", "parameters": point_parameters,
                 "eta": {subject: vector for subject, _, _ in subjects}}
        (tmp_path / "point.json").write_bytes(json.dumps(point).encode())
        out = json.loads(run_mantra("evaluate-point", tmp_path / "model.json", tmp_path / "events.json",
                                    "--point", tmp_path / "point.json", "--chart", "natural").stdout)
        got = {s["subject"]: s["conditional_nll"] for s in out["subjects"]}
        reference = Reference(model, source, dict(zip(effects, vector)))
        states = reference.predictions(rows, [(t, c, a) for t, c, _, a, _ in doses], times)
        prior = prior_nll(vector, omega)
        for subject, t, bound in subjects:
            values = next((c for time, c in rows if time >= t), rows[-1][1])
            mean, variance = reference.law(states[times.index(t)], values, t, bound["symbol"])
            assert variance > 0
            expected = normal_nll(3.0, mean, variance)
            assert got[subject] - prior == pytest.approx(expected, rel=tolerance, abs=tolerance), (subject, eta)
    return package, certificate


BOLUS = [(0.0, "CENTRAL", "iv", 100.0, {})]
TABLET = [(0.0, "DEPOT", "extravascular", 100.0, {})]
TIMES = [0.5, 2.0, 11.9, 12.1, 30.0]


def test_minimal_control_stream(tmp_path):
    model = from_text(tmp_path, """$PROBLEM p
$INPUT ID TIME AMT DV WGT
$DATA d.csv IGNORE=@
$SUBROUTINE ADVAN1 TRANS2
$PK
CL=THETA(1)*EXP(ETA(1))
V=THETA(2)*EXP(ETA(2))
S1=V
$ERROR
Y=F*(1+EPS(1))+EPS(2)
$THETA (0,4) (0,20)
$OMEGA BLOCK(2) 0.09 0.02 0.04
$SIGMA 0.04 0.01
""")
    units = {"THETA_1": "L/h", "CL": "L/h", "THETA_2": "L", "V": "L", "S1": "L", "SIGMA_1_1": "1",
             "SIGMA_2_2": "mg/L", "endpoints.DV": "mg/L"}
    package, _ = check(tmp_path, model, units=units, doses=BOLUS + [(12.0, "CENTRAL", "iv", 50.0, {})], times=TIMES,
                       moved=1.2, tolerance=1e-9)
    assert package["scientific_model"]["endpoints"][0]["likelihood"]["kind"] == "combined_normal"


def test_basic_iv(tmp_path):
    check(tmp_path, pm.create_basic_pk_model("iv"), units=PK, doses=BOLUS, times=TIMES, moved=1.1, tolerance=1e-9)


def test_basic_oral(tmp_path):
    check(tmp_path, pm.create_basic_pk_model("oral"), units=ORAL,
          doses=[(0.0, "DEPOT", "iv", 100.0, {}), (12.0, "DEPOT", "iv", 40.0, {})], times=TIMES, moved=1.1)


def test_basic_dual_route(tmp_path):
    model = pm.create_basic_pk_model("ivoral")
    if len({d.admid for n in ("DEPOT", "CENTRAL") for d in model.statements.ode_system.find_compartment(n).doses}) == 1:
        # PharmPy 2.4.0 gives both doses one ID; which records go where is then the caller's to say.
        with pytest.raises(TranslationRefused, match="administration_ids"):
            from_pharmpy(model, unit_overrides=DUAL)
    check(tmp_path, model, units=DUAL, ids={"DEPOT": 1, "CENTRAL": 2}, times=TIMES,
          doses=[(0.0, "DEPOT", "extravascular", 100.0, {}), (12.0, "CENTRAL", "iv", 50.0, {})])


def test_infusion_and_peripheral(tmp_path):
    model = from_text(tmp_path, """$PROBLEM p
$INPUT ID TIME AMT RATE DV WGT
$DATA d.csv IGNORE=@
$SUBROUTINE ADVAN3 TRANS4
$PK
CL=THETA(1)*EXP(ETA(1))
V1=THETA(2)
Q=THETA(3)
V2=THETA(4)
D1=THETA(5)
S1=V1
$ERROR
Y=F+F*EPS(1)
$THETA (0,4) (0,20) (0,2) (0,30) (0,1.5)
$OMEGA 0.09
$SIGMA 0.04
""", data="ID,TIME,AMT,RATE,DV,WGT\n1,0,100,-2,0,70\n1,1,0,0,4,70\n")
    assert type(model.statements.ode_system.find_compartment("CENTRAL").doses[0]).__name__ == "Infusion"
    units = {f"THETA_{i}": u for i, u in enumerate(("L/h", "L", "L/h", "L", "h"), 1)}
    units |= {"CL": "L/h", "V1": "L", "Q": "L/h", "V2": "L", "D1": "h", "S1": "L", "SIGMA_1_1": "1", "endpoints.DV": "mg/L"}
    package, _ = check(tmp_path, model, units=units, doses=[(0.0, "CENTRAL", "iv", 100.0, {})],
                       times=[0.5, 1.4, 1.6, 6.0, 24.0], tolerance=1e-7)
    assert "duration" in package["scientific_model"]["dose_values"]


def test_nonlinear_elimination(tmp_path):
    model = pm.set_michaelis_menten_elimination(pm.create_basic_pk_model("iv"))
    units = PK | {"POP_CLMM": "L/h", "CLMM": "L/h", "POP_KM": "mg/L", "KM": "mg/L"}
    check(tmp_path, model, units=units, doses=BOLUS, times=TIMES, moved=1.1)


def test_differential_equations(tmp_path):
    model = from_text(tmp_path, """$PROBLEM p
$INPUT ID TIME AMT DV WGT
$DATA d.csv IGNORE=@
$SUBROUTINE ADVAN13 TOL=9
$MODEL COMP=(CENTRAL DEFDOSE) COMP=(TISSUE)
$PK
KE=THETA(1)*EXP(ETA(1))
K12=THETA(2)
K21=THETA(3)
V=THETA(4)
$DES
DADT(1)=-KE*A(1)-K12*A(1)+K21*A(2)
DADT(2)=K12*A(1)-K21*A(2)
$ERROR
IPRED=A(1)/V
Y=IPRED+EPS(1)
$THETA (0,0.2) (0,0.1) (0,0.05) (0,20)
$OMEGA 0.09
$SIGMA 0.04
""")
    units = {"THETA_1": "1/h", "THETA_2": "1/h", "THETA_3": "1/h", "THETA_4": "L", "KE": "1/h", "K12": "1/h",
             "K21": "1/h", "V": "L", "SIGMA_1_1": "mg/L", "endpoints.DV": "mg/L"}
    check(tmp_path, model, units=units, doses=BOLUS, times=TIMES, moved=1.1)


@pytest.mark.parametrize("apgar", [4.0, 5.0, 7.0])
def test_pheno(tmp_path, apgar):
    check(tmp_path, pm.load_example_model("pheno"), units=PHENO, covariates=WEIGHT, tolerance=1e-9,
          rows=[(200.0, {"WGT": 1.4, "APGR": apgar})], doses=[(0.0, "CENTRAL", "iv", 25.0, {}), (12.5, "CENTRAL", "iv", 3.5, {})],
          times=[2.0, 12.4, 12.6, 112.5], moved=1.05)


def test_a_covariate_must_be_declared():
    with pytest.raises(TranslationRefused, match="WGT"):
        from_pharmpy(pm.load_example_model("pheno"), unit_overrides=PHENO)
    with pytest.raises(TranslationRefused, match="imputation"):
        from_pharmpy(pm.load_example_model("pheno"), covariates=WEIGHT | {"WGT": {"kind": "time_varying", "unit": "kg"}})


def test_a_time_varying_covariate(tmp_path):
    model = from_text(tmp_path, """$PROBLEM p
$INPUT ID TIME AMT DV WGT
$DATA d.csv IGNORE=@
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
""")
    units = {"THETA_1": "L/h/kg", "CL": "L/h", "THETA_2": "L", "V": "L", "S1": "L", "SIGMA_1_1": "1",
             "endpoints.DV": "mg/L"}
    # NONMEM holds a row's covariate over the interval that ends at the row.
    check(tmp_path, model, units=units, doses=BOLUS, times=[2.0, 5.0, 7.0, 12.0], tolerance=1e-7,
          covariates={"WGT": {"kind": "time_varying", "unit": "kg", "imputation": "step_backward"}},
          rows=[(0.0, {"WGT": 70.0}), (5.0, {"WGT": 90.0}), (12.0, {"WGT": 40.0})])


def test_two_dependent_variables_without_metadata(tmp_path):
    model = pm.set_direct_effect(pm.create_basic_pk_model("iv"), "linear")
    units = PK | {"POP_B": "1", "B": "1", "POP_SLOPE": "L/mg", "SLOPE": "L/mg", "sigma1": "1", "endpoints.DV_2": "1"}
    package, certificate = from_pharmpy(model, unit_overrides=units)
    assert [b["endpoint"] for b in certificate["endpoint_binding"]] == ["DV", "DV_2"], certificate["entries"]
    check(tmp_path, model, units=units, doses=BOLUS, times=TIMES)


def test_moxo_occasions(tmp_path):
    """Two occasions, indicator coding, a lag. MANTRA's likelihood at its own conditional modes, which
    differ by occasion, against the reference at the same effects."""
    model = pm.load_example_model("moxo")
    units = {"POP_CL": "L/h", "POP_V": "L", "POP_KA": "1/h", "LAG": "h", "SIGMA_1_1": "1", "CL": "L/h", "V": "L",
             "KA": "1/h", "ALAG1": "h", "K": "1/h", "S2": "L", "endpoints.DV": "mg/L"}
    package, certificate = from_pharmpy(model, unit_overrides=units)
    assert certificate["status"] == "verified", certificate["entries"]
    binding = certificate["occasion_binding"]
    assert binding["column"] == "VISI" and list(map(str, binding["categories"])) == ["3", "8"]
    blocks = package["scientific_model"]["random_effects"]
    assert [len(b["effects"]) for b in blocks] == [3, 2]

    records, observed = [], []
    for start, visit, scale in ((0.0, "3", 1.0), (24.0, "8", 1.4)):
        records.append({"time": start, "order": 1, "kind": "series_event", "series": binding["series_id"], "value": visit})
        records.append({"time": start, "order": 2, "kind": "dose", "amount": 200.0,
                        "administration": certificate["administration_binding"][0]["administration"]})
        for after, value in ((0.5, 0.4), (2.0, 1.1), (8.0, 0.7), (20.0, 0.2)):
            records.append({"time": start + after, "order": None, "kind": "observation", "value": value * scale})
            observed.append((start + after, value * scale, float(visit)))
    records = [{"subject": "1", "source_row": i, **r} for i, r in enumerate(records)]
    events = {"schema_version": "mantra.events/v1alpha5",
              "units": {"time": "h", "amount": "mg", "concentration": "mg/L"},
              "series": [binding["events_series_declaration"]], "records": records}
    (tmp_path / "model.json").write_bytes(json.dumps(package).encode())
    (tmp_path / "events.json").write_bytes(json.dumps(events).encode())
    run_mantra("evaluate-population", tmp_path / "model.json", tmp_path / "events.json", "--output", tmp_path / "out.json")
    subject = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["subjects"][0]
    mode = subject["mode"]
    first, second = mode[3:5], mode[5:7]
    assert max(abs(a - b) for a, b in zip(first, second)) > 0.01  # the occasions are told apart
    etas = dict(zip([f"ETA_{i}" for i in range(1, 8)], [*mode[:3], first[0], second[0], first[1], second[1]]))
    reference = Reference(model, {}, etas)
    # The occasion changes just after 24 h, so the interval before it keeps the first occasion's effects.
    rows = [(24.0, {"VISI": 3.0}), (48.0, {"VISI": 8.0})]
    states = reference.predictions(rows, [(0.0, "DEPOT", 200.0), (24.0, "DEPOT", 200.0)], [t for t, _, _ in observed])
    expected = prior_nll(mode[:3], blocks[0]["covariance"])
    expected += sum(prior_nll(kappa, blocks[1]["covariance"]) for kappa in (first, second))
    expected += sum(normal_nll(value, *reference.law(state, {"VISI": visit}, time))
                    for state, (time, value, visit) in zip(states, observed))
    assert subject["conditional_nll"] == pytest.approx(expected, rel=1e-5)


def test_a_linearized_model_is_refused_by_name():
    with pytest.raises(TranslationRefused, match="no compartmental system") as refused:
        from_pharmpy(pm.load_example_model("pheno_linear"))
    assert refused.value.certificate["entries"][-1]["construct"] == "statements.ode_system"


@pytest.mark.parametrize(
    ("record", "name"),
    [("$PRIOR NWPRI\n$THETAP 4 FIX\n$THETAPV 1 FIX\n", "PRIOR"), ("$MIX\nNSPOP=2\nP(1)=0.5\nP(2)=0.5\n", "MIX")],
)
def test_a_record_pharmpy_does_not_model_is_refused(tmp_path, record, name):
    model = from_text(tmp_path, f"""$PROBLEM p
$INPUT ID TIME AMT DV WGT
$DATA d.csv IGNORE=@
$SUBROUTINE ADVAN1 TRANS2
{record}$PK
CL=THETA(1)
V=THETA(2)
S1=V
$ERROR
Y=F+EPS(1)
$THETA (0,4) (0,20)
$SIGMA 0.04
""")
    with pytest.raises(TranslationRefused, match=name):
        from_pharmpy(model)
