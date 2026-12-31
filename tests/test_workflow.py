"""Bind, evaluate and fit from Python, and what a PharmPy result object may and may not carry."""

import copy
import json
import math

import pharmpy.modeling as pm
import pytest
from support import ROOT, fixture
from test_data_binding import UNITS
from test_external_import import PHENO, WEIGHT

from mantra_pharmpy import (
    Mantra,
    RunFailed,
    bind,
    from_pharmpy,
    propose_binding,
    to_modelfit_results,
    to_pharmpy,
)

LAPLACE = {"objective": "marginal-integral", "optimizer": "rtr"}


@pytest.fixture(scope="module")
def pheno():
    """`pheno` through import, binding and fit: one run for the whole module."""
    model = pm.load_example_model("pheno")
    package, certificate = from_pharmpy(model, unit_overrides=PHENO, covariates=WEIGHT)
    proposal = propose_binding(model, certificate, {"units": UNITS})
    events, _ = bind(proposal)
    run = Mantra(threads=2).fit(package, events, held=certificate["held_parameter_request"], **LAPLACE)
    return model, certificate, proposal, run


def test_pheno_fits_and_returns_in_the_source_scale(pheno):
    model, certificate, proposal, run = pheno
    fit = run.require()
    converted = to_modelfit_results(fit, model, certificate, proposal.ledger)
    results, field = converted.results, converted.availability
    assert fit["converged"] is True and results.minimization_successful is True
    # The source's names, and its residual variance rather than MANTRA's standard deviation.
    assert list(results.parameter_estimates.index) == list(model.parameters.names)
    fitted = {p["id"]: p["value"] for p in fit["model"]["parameters"]}
    assert results.parameter_estimates["SIGMA"] == pytest.approx(fitted["SIGMA"] ** 2)
    # The source's own starts are its published estimates.
    for name in ("POP_CL", "POP_VC", "SIGMA"):
        assert results.parameter_estimates[name] == pytest.approx(float(model.parameters[name].init), rel=0.05)
    # Delta method, checked on the relative scale: RSE(s^2) = 2 RSE(s).
    summary = {s["descriptor"]["parameter"]: s["natural"] for s in fit["uncertainty"]["parameter_summaries"]}
    rse = summary["SIGMA"]["standard_deviation"] / summary["SIGMA"]["estimate"]
    assert results.relative_standard_errors["SIGMA"] == pytest.approx(2 * rse, rel=1e-9)
    assert results.covstep_successful is True

    assert results.ofv is None
    assert field["ofv"]["status"] == "unavailable" and "LaplaceContinuous" in field["ofv"]["note"]
    assert converted.objective["name"] == "LaplaceContinuous"
    assert all(entry["note"] or entry["status"] == "set" for entry in field.values())

    observed = model.dataset[model.dataset["AMT"] == 0]
    assert list(results.predictions.index) == list(observed.index)
    assert list(results.residuals["RES"] + results.predictions["PRED"]) == pytest.approx(list(observed["DV"]))
    assert set(results.individual_estimates.index) == set(model.dataset["ID"])


def _converted(pheno, **changes):
    model, certificate, proposal, run = pheno
    fit = copy.deepcopy(run.require())
    for path, value in changes.items():
        target = fit
        *parents, last = path.split("__")
        for key in parents:
            target = target[key]
        target[last] = value
    return to_modelfit_results(fit, model, certificate, proposal.ledger)


@pytest.mark.parametrize(
    ("changes", "why"),
    [
        ({"converged": False}, "did not converge"),
        ({"uncertainty__qualification__qualified": False}, "does not qualify"),
        ({"uncertainty__counts": {"requested": 100, "evaluated": 100, "successful": 93, "failed": 7}}, "7 of 100"),
        ({"uncertainty": None}, "no uncertainty"),
    ],
)
def test_a_covariance_that_is_not_qualified_is_not_passed_on(pheno, changes, why):
    converted = _converted(pheno, **changes)
    assert converted.results.covariance_matrix is None and converted.results.standard_errors is None
    assert converted.results.covstep_successful is False
    assert why in converted.availability["standard_errors"]["note"]
    assert converted.results.parameter_estimates is not None


def test_a_fit_stopped_early_is_not_successful():
    package = json.loads((ROOT / "validation/basic/fixtures/simple_initial.model.json").read_text(encoding="utf-8"))
    events = json.loads((ROOT / "validation/basic/fixtures/simple_population.events.json").read_text(encoding="utf-8"))
    model, _ = to_pharmpy(package)
    _, certificate = from_pharmpy(model)
    fit = Mantra(threads=2).fit(package, events, held=None, max_iterations=1, **LAPLACE).require()
    assert fit["converged"] is False
    results = to_modelfit_results(fit, model, certificate).results
    assert results.minimization_successful is False and results.covariance_matrix is None


def test_a_failed_run_has_no_result():
    mantra = Mantra()
    package = fixture("one_compartment_oral.model.json")
    events = fixture("one_compartment_oral.events.json")
    events["records"][1]["value"] = "not a number"
    run = mantra.fit(package, events, held=None, **LAPLACE)
    assert not run.ok and run.result is None and run.stderr
    with pytest.raises(RunFailed):
        run.require()
    with pytest.raises(ValueError, match="not a `mantra fit` result"):
        to_modelfit_results(run.result, to_pharmpy(package)[0], {})


def test_requests_are_explicit_and_checked_against_the_program():
    mantra = Mantra()
    package = fixture("one_compartment_oral.model.json")
    events = fixture("one_compartment_oral.events.json")
    with pytest.raises(TypeError):
        mantra.fit(package, events)
    with pytest.raises(ValueError, match="no option 'interaction'"):
        mantra.run("fit", package, events, interaction=True)
    with pytest.raises(ValueError, match="is one of"):
        mantra.fit(package, events, objective="foce", optimizer="rtr", held=None)
    assert mantra.inspect(package).ok
    assert math.isfinite(mantra.evaluate(package, events, objective="marginal-integral", held=None).require()["objective"])
    assert mantra.diagnostics(package, events, held=None).require()["residuals"]


def test_a_seed_and_a_hold_reach_the_program():
    package = fixture("one_compartment_oral.model.json")
    events = fixture("one_compartment_oral.events.json")
    draw = {"with_variability": True, "replicates": 3}

    def drawn(threads, seed):
        report = Mantra(threads=threads).simulate(package, events, seed=seed, **draw).require()
        assert report.pop("provenance")["seed"] == seed  # which also records the thread count
        return report

    assert drawn(4, 7) == drawn(1, 7) != drawn(1, 8)

    package = json.loads((ROOT / "validation/basic/fixtures/simple_initial.model.json").read_text(encoding="utf-8"))
    events = json.loads((ROOT / "validation/basic/fixtures/simple_population.events.json").read_text(encoding="utf-8"))
    model = pm.fix_parameters(to_pharmpy(package)[0], ["CL"])
    package, certificate = from_pharmpy(model)
    fit = Mantra(threads=2).fit(package, events, held=certificate["held_parameter_request"], **LAPLACE).require()
    results = to_modelfit_results(fit, model, certificate).results
    assert results.parameter_estimates["CL"] == float(model.parameters["CL"].init)
    assert "CL" not in results.standard_errors.index and "V" in results.standard_errors.index
