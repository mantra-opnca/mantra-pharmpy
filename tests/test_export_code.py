"""Generated NONMEM, nlmixr2 and rxode2 text: read back, and run in R where rxode2 is installed."""

import json
import math
import shutil
import subprocess

import pytest
from reference import Reference
from support import adapter_cli, fixture
from test_roundtrip import _two_assay_package

from mantra_pharmpy import TranslationRefused, export_code, to_pharmpy

NAMES = ["one_compartment_oral", "mammillary_three_compartment", "two_compartment_iv_bolus_correlated_etas",
         "one_compartment_iv_bolus_michaelis_menten"]


def package_of(name):
    return _two_assay_package() if name == "two_assay" else fixture(f"{name}.model.json")


def has_rxode2():
    return bool(shutil.which("Rscript")) and subprocess.run(
        ["Rscript", "-e", "library(rxode2); library(nlmixr2est)"], capture_output=True).returncode == 0


@pytest.mark.parametrize("name", [*NAMES[:3], "two_assay"])
def test_nonmem_text_reads_back_as_the_same_model(name):
    code, report = export_code(package_of(name), "nonmem")
    assert report["status"] == "read_back"
    assert "MANTRA" not in code.replace("mantra_model", "") and "$EST" not in code
    # A parameter named CL must not become the PK variable CL.
    assert "THETA(1) =" not in code
    assert report["parameter_names"]["CL"] == "POP_CL"
    # The importer refuses one Y that selects its error by DVID, and does not guess the unit of an
    # endpoint that is an amount. The report says so; the equations were compared either way.
    expected = {"two_assay": "refused", "two_compartment_iv_bolus_correlated_etas": "incomplete"}
    assert report["read_back"]["import"] == expected.get(name, "verified"), report["read_back"]


def test_text_that_reads_back_differently_is_refused(monkeypatch):
    import mantra_pharmpy.code_export as module

    write = module._write
    monkeypatch.setattr(module, "_write", lambda *a: write(*a).replace("EXP(ETA_CL)", "EXP(2*ETA_CL)"))
    with pytest.raises(TranslationRefused, match="equations") as caught:
        export_code(fixture("one_compartment_oral.model.json"), "nonmem")
    assert caught.value.certificate["status"] == "refused"


def test_what_pharmpy_cannot_write_is_refused_by_name():
    with pytest.raises(TranslationRefused, match="nonmem writer"):
        export_code(fixture("one_compartment_iv_bolus_michaelis_menten.model.json"), "nonmem")
    with pytest.raises(TranslationRefused, match="undefined for this error model"):
        export_code(_two_assay_package(), "nlmixr")
    with pytest.raises(ValueError, match="target is one of"):
        export_code(fixture("one_compartment_oral.model.json"), "monolix")


DRIVER = """
suppressMessages({library(rxode2); library(nlmixr2est)})
a <- commandArgs(TRUE); job <- jsonlite::fromJSON(a[1])
source(job$code)
m <- if (job$target == "nlmixr") rxode2(mantra_model)$simulationModel else mantra_model
out <- as.data.frame(rxSolve(m, unlist(job$parameters), as.data.frame(job$events), addDosing=FALSE, atol=1e-12, rtol=1e-12))
write(jsonlite::toJSON(out, digits=NA), job$out)
"""


@pytest.mark.skipif(not has_rxode2(), reason="rxode2 and nlmixr2est are not installed")
@pytest.mark.parametrize("target", ["nlmixr", "rxode"])
@pytest.mark.parametrize("name", NAMES)
def test_r_text_gives_the_same_predictions_and_residual_error(tmp_path, name, target):
    package = package_of(name)
    code, report = export_code(package, target)
    assert report["status"] == "not_checked"
    (tmp_path / "code.R").write_bytes(code.encode())
    (tmp_path / "driver.R").write_bytes(DRIVER.encode())
    model, _ = to_pharmpy(package)
    system = model.statements.ode_system
    dosed = [c for c in system.compartment_names if system.find_compartment(c).doses]
    assert len(dosed) == 1
    infused = type(system.find_compartment(dosed[0]).doses[0]).__name__ == "Infusion"
    rate = 50.0 if infused else 0.0
    times = [0.5, 1.5, 3.0, 8.0, 24.0]
    events = {"ID": [1] * 6, "TIME": [0.0, *times], "AMT": [100.0] + [0.0] * 5, "EVID": [1] + [0] * 5,
              "CMT": [system.compartment_names.index(dosed[0]) + 1] * 6, "RATE": [rate] + [0.0] * 5}
    etas = {n: 0.25 * (-1) ** i for i, n in enumerate(model.random_variables.etas.names)}
    epsilons = list(model.random_variables.epsilons.names)
    fixed = {report["parameter_names"][p.name]: float(p.init) for p in model.parameters
             if not p.name.startswith("OMEGA_")}

    def solve(label, effects, unit):
        if target == "nlmixr":
            noise = {"rxerr.Y": float(unit is not None)}
        else:
            variances = [report["parameter_names"][str(d.get_variance(n))] for d in model.random_variables.epsilons
                         for n in d.names]
            noise = {v: float(i == unit) for i, v in enumerate(variances)}
        job = {"target": target, "code": str(tmp_path / "code.R"), "out": str(tmp_path / f"{label}.out"),
               "parameters": fixed | effects | noise, "events": events}
        (tmp_path / f"{label}.json").write_bytes(json.dumps(job).encode())
        run = subprocess.run(["Rscript", str(tmp_path / "driver.R"), str(tmp_path / f"{label}.json")],
                             capture_output=True, text=True)
        assert run.returncode == 0, run.stderr
        rows = json.loads((tmp_path / f"{label}.out").read_text())
        return [r["sim" if target == "nlmixr" else "Y"] for r in rows]

    # The source's equations at nonzero effects, by the independent evaluator.
    amount = [(0.0, dosed[0], 100.0)]
    reference = Reference(model, {}, etas)
    row = {"AMT": 100.0, "RATE": rate}
    states = reference.predictions([(24.0, row)], amount, times)
    law = [reference.law(s, row, t) for s, t in zip(states, times)]
    mean = solve("mean", etas, None)
    assert mean == pytest.approx([m for m, _ in law], rel=1e-6)
    if target == "nlmixr":
        noisy = solve("noise", etas, 0)
        assert [n - m for n, m in zip(noisy, mean)] == pytest.approx([math.sqrt(v) for _, v in law], rel=1e-5)
    else:
        parts = [solve(f"noise{i}", etas, i) for i in range(len(epsilons))]
        spread = [math.sqrt(sum((p[k] - mean[k]) ** 2 for p in parts)) for k in range(len(times))]
        assert spread == pytest.approx([math.sqrt(v) for _, v in law], rel=1e-5)


def test_command_line(tmp_path):
    source = tmp_path / "model.json"
    source.write_bytes(json.dumps(fixture("one_compartment_oral.model.json")).encode())
    run = adapter_cli("export-code", source, "--target", "nonmem", "--output", tmp_path / "m.mod",
                      "--report", tmp_path / "report.json")
    assert run.returncode == 0, run.stderr
    assert "$SUBROUTINES ADVAN2" in (tmp_path / "m.mod").read_text()
    assert json.loads((tmp_path / "report.json").read_text())["status"] == "read_back"
    source.write_bytes(json.dumps(fixture("one_compartment_iv_bolus_michaelis_menten.model.json")).encode())
    run = adapter_cli("export-code", source, "--target", "nonmem", "--output", tmp_path / "no.mod",
                      "--report", tmp_path / "report.json", check=False)
    assert run.returncode == 1 and "nonmem writer" in run.stderr
    assert not (tmp_path / "no.mod").exists()
    assert json.loads((tmp_path / "report.json").read_text())["status"] == "refused"
