"""A MANTRA fit as a PharmPy `ModelfitResults`, with a report of every field.

Values go back in the source's own scale and names (a residual variance where the source has one).
A field MANTRA does not compute, or computes under another definition, stays unset and the report
says why.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import pandas as pd
from pharmpy.model import Model
from pharmpy.workflows.results import ModelfitResults


@dataclass
class ConvertedFit:
    results: ModelfitResults
    availability: dict[str, dict[str, str]]  # field -> {"status": "set" | "unavailable", "note": ...}
    objective: dict[str, Any]  # MANTRA's own named objective


_NEVER = {
    "ofv_iterations": "MANTRA's objective per iteration is not NONMEM's OFV",
    "parameter_estimates_iterations": "the fit result does not list every iterate's natural values",
    "parameter_estimates_sdcorr": "not computed here; the source scale is in `parameter_estimates`",
    "standard_errors_sdcorr": "not computed here; the source scale is in `standard_errors`",
    "precision_matrix": "not reported by MANTRA in the source's parameters",
    "minimization_successful_iterations": "a MANTRA fit is one stage",
    "estimation_runtime": "not part of a MANTRA fit result",
    "estimation_runtime_iterations": "not part of a MANTRA fit result",
    "runtime_total": "not part of a MANTRA fit result",
    "individual_ofv": "MANTRA's subject terms belong to its own named objective",
    "individual_estimates_covariance": "MANTRA reports standard errors of the modes, not covariances",
    "derivatives": "not part of a MANTRA fit result",
    "termination_cause": "MANTRA's stop test has no NONMEM equivalent",
    "termination_cause_iterations": "MANTRA's stop test has no NONMEM equivalent",
    "function_evaluations": "MANTRA counts objective, gradient and metric evaluations apart",
    "function_evaluations_iterations": "MANTRA counts objective, gradient and metric evaluations apart",
    "significant_digits": "MANTRA computes no significant digits",
    "significant_digits_iterations": "MANTRA computes no significant digits",
    "log_likelihood": "the objective is named, and an approximation of the marginal likelihood",
    "evaluation": "a MANTRA fit is one stage",
    "gradients": "MANTRA's gradient is in its own chart",
    "gradients_iterations": "MANTRA's gradient is in its own chart",
    "individual_eta_samples": "a fit draws no random effects",
    "condition_number": "MANTRA's is of its metric in its own chart, not of the correlation matrix",
    "eps_shrinkage": "MANTRA reports one IWRES shrinkage, not one per epsilon",
}


def to_modelfit_results(
    fit: dict[str, Any], model: Model, certificate: dict[str, Any], ledger: dict[str, Any] | None = None
) -> ConvertedFit:
    """`fit` is the document `mantra fit` wrote for the package `certificate` belongs to. With the
    data `ledger`, predictions and residuals are indexed by the PharmPy dataset's own row labels."""
    if not isinstance(fit, dict) or "model" not in fit or "converged" not in fit:
        raise ValueError("this is not a `mantra fit` result; a failed run has none to convert")
    values: dict[str, Any] = {}
    note: dict[str, str] = {}

    names, scale = _source_names(fit["model"], model, certificate)
    estimates = {}
    for parameter in fit["model"]["parameters"]:
        source = certificate["source_map"]["parameters"].get(parameter["id"], parameter["id"])
        value = float(parameter["value"])
        estimates[source] = value**2 if scale.get(parameter["id"]) == "variance" else value
    absent = []
    for block in fit["model"]["random_effects"]:
        for i, a in enumerate(block["effects"]):
            for j, b in enumerate(block["effects"][: i + 1]):
                source = names.get(_cell(a, b))
                if source is not None:
                    estimates[source] = float(block["covariance"][i][j])
                elif block["covariance"][i][j] != 0:
                    absent.append(f"{block['id']}[{a},{b}]")
    unit_scale = [p.name for p in model.parameters if p.name not in estimates and p.fix]
    estimates |= {name: float(model.parameters[name].init) for name in unit_scale}
    ordered = [p.name for p in model.parameters if p.name in estimates]
    values["parameter_estimates"] = pd.Series({n: estimates[n] for n in ordered}, name="estimates")
    held = [p.name for p in model.parameters if p.fix]
    note["parameter_estimates"] = "in the source's names and scale" + (f"; held: {', '.join(held)}" if held else "")
    if absent:
        note["parameter_estimates"] += f"; no source parameter for {', '.join(absent)}"

    objective_name = (fit.get("population_evaluation") or {}).get("objective_name") or fit.get("objective_name")
    note["ofv"] = (
        f"MANTRA minimized {objective_name or 'its own objective'}; its value is in `objective` and is not a "
        "NONMEM OFV"
    )
    values["minimization_successful"] = bool(fit["converged"])
    note["minimization_successful"] = "MANTRA's own convergence flag"

    _uncertainty(fit, names, scale, certificate, estimates, values, note)
    _subjects(fit, model, ledger, values, note)

    messages = []
    if not fit["converged"]:
        messages.append("the MANTRA fit did not converge")
    messages += [str(d.get("message", d)) if isinstance(d, dict) else str(d) for d in fit.get("boundary_diagnostics", [])]
    known = {f.name for f in fields(ModelfitResults)}
    for name in ("warning_messages", "warnings"):
        if name in known:
            values[name] = tuple(messages) if name == "warning_messages" else (messages or None)
            note[name] = "nonconvergence and boundary diagnostics"
            break
    availability = {}
    for name in sorted(known - {"__version__"}):
        if name in values and values[name] is not None:
            availability[name] = {"status": "set", "note": note.get(name, "")}
        else:
            values.pop(name, None)
            availability[name] = {
                "status": "unavailable", "note": note.get(name) or _NEVER.get(name, "MANTRA has no counterpart")
            }
    return ConvertedFit(
        ModelfitResults(**values),
        availability,
        {"name": objective_name, "value": fit.get("objective"), "scale": "negative log likelihood"},
    )


def _cell(a: str, b: str) -> frozenset[str]:
    return frozenset((a, b))


def _source_names(
    package: dict[str, Any], model: Model, certificate: dict[str, Any]
) -> tuple[dict[frozenset[str], str], dict[str, str]]:
    """The PharmPy covariance parameter of each cell, and which residual parameters are variances."""
    names: dict[frozenset[str], str] = {}
    effects = {v: k for k, v in certificate["source_map"]["random_effects"].items()}
    for dist in model.random_variables.etas:
        members = list(dist.names)
        for i, a in enumerate(members):
            for j, b in enumerate(members):
                cell = dist.variance if len(members) == 1 else dist.variance[i, j]
                if str(cell) in model.parameters.names:
                    names[_cell(effects.get(a, a), effects.get(b, b))] = str(cell)
    return names, certificate.get("parameter_scales", {})


def _uncertainty(
    fit: dict[str, Any], names: dict[frozenset[str], str], scale: dict[str, str], certificate: dict[str, Any],
    estimates: dict[str, float], values: dict[str, Any], note: dict[str, str],
) -> None:
    outputs = ("covariance_matrix", "correlation_matrix", "standard_errors", "relative_standard_errors")
    report = fit.get("uncertainty")
    why = None
    if not fit["converged"]:
        why = "the fit did not converge"
    elif not report:
        why = f"the fit has no uncertainty: {fit.get('uncertainty_unavailable') or 'none was requested'}"
    elif not (report.get("qualification") or {}).get("qualified"):
        metric = (report.get("qualification") or {}).get("metric")
        why = f"MANTRA does not qualify it (status {report.get('status')}, metric {metric})"
    elif (report.get("counts") or {}).get("failed"):
        counts = report["counts"]
        why = f"{counts['failed']} of {counts['requested']} uncertainty draws failed"
    elif not report.get("natural_matrix_summary"):
        why = "the report has no covariance of the natural parameters"
    if why is None:
        summary = report["natural_matrix_summary"]
        labels, jacobian, kept = [], [], []
        # A held parameter or structural zero has no uncertainty; MANTRA lists it with variance 0.
        held = {
            p["parameter"] for p in report["parameters"] if p["derivation"]["kind"] in ("held_fixed", "fixed_zero")
        }
        for i, name in enumerate(summary["parameters"]):
            if name in held:
                continue
            source = _summary_name(name, names, certificate)
            if source is None:
                why = f"no source parameter for {name}"
                break
            labels.append(source)
            kept.append(i)
            # Var(s^2) = (2 s)^2 Var(s), s the residual standard deviation MANTRA fitted.
            jacobian.append(2 * estimates[source] ** 0.5 if scale.get(name) == "variance" else 1.0)
    values["covstep_successful"] = why is None
    note["covstep_successful"] = "whether a qualified covariance is given" + (f": {why}" if why else "")
    if why is not None:
        note.update(dict.fromkeys(outputs, why))
        return
    j = np.asarray(jacobian)
    covariance = np.asarray(summary["covariance"], dtype=float)[np.ix_(kept, kept)] * np.outer(j, j)
    errors = np.sqrt(np.diag(covariance))
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = covariance / np.outer(errors, errors)
    values["covariance_matrix"] = pd.DataFrame(covariance, labels, labels)
    values["correlation_matrix"] = pd.DataFrame(correlation, labels, labels)
    values["standard_errors"] = pd.Series(errors, labels, name="SE")
    typical = np.asarray([estimates[n] for n in labels])
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.where(typical != 0, errors / np.abs(typical), np.nan)
    values["relative_standard_errors"] = pd.Series(relative, labels, name="RSE")
    method = f"{summary.get('method')}; {report['provenance']['metric'].get('kind')} of {report['provenance']['metric'].get('objective')}"
    note.update(dict.fromkeys(outputs, method))


def _summary_name(name: str, names: dict[frozenset[str], str], certificate: dict[str, Any]) -> str | None:
    head, _, rest = name.partition("[")
    if head in ("omega_variance", "omega_covariance", "omega") and rest.endswith("]"):
        parts = rest[:-1].split(",")
        return names.get(_cell(parts[0], parts[-1]))
    return certificate["source_map"]["parameters"].get(name)


def _subjects(
    fit: dict[str, Any], model: Model, ledger: dict[str, Any] | None, values: dict[str, Any], note: dict[str, str]
) -> None:
    report = fit.get("diagnostics")
    outputs = ("individual_estimates", "predictions", "residuals", "eta_shrinkage")
    if not isinstance(report, dict) or not report.get("subjects"):
        note.update(dict.fromkeys(outputs, "the fit result has no diagnostics"))
        return
    effects = [e for block in fit["model"]["random_effects"] for e in block["effects"]]
    first = report["subjects"][0]
    if len(first["eta"]) == len(effects):
        identity = lambda s: int(s) if s.lstrip("-").isdigit() else s  # noqa: E731
        values["individual_estimates"] = pd.DataFrame(
            [s["eta"] for s in report["subjects"]], [identity(s["subject"]) for s in report["subjects"]], effects
        )
        values["individual_estimates"].index.name = "ID"
        values["individual_estimates"].sort_index(inplace=True)
        note["individual_estimates"] = "conditional modes under the fitted model"
    else:
        note["individual_estimates"] = "the model has occasion effects; MANTRA's modes are per subject and occasion"
    if report.get("eta_shrinkage"):
        values["eta_shrinkage"] = pd.DataFrame(
            {"sd": {r["name"]: r["sd_shrinkage_fraction"] for r in report["eta_shrinkage"]},
             "variance": {r["name"]: r["var_shrinkage_fraction"] for r in report["eta_shrinkage"]}}
        )
        note["eta_shrinkage"] = "1 - SD(modes) / omega and 1 - Var(modes) / omega^2"
    rows = [r for r in report.get("residuals", []) if r["record_state"] == "observed"]
    if not rows:
        note.update(predictions="no observed record", residuals="no observed record")
        return
    if ledger is not None:
        labels = {r["normalized_row"]: r["row"] for r in ledger["rows"] if "normalized_row" in r}
        place = {row: i for i, row in enumerate(labels)}
        rows.sort(key=lambda r: place[r["source_row"]])  # MANTRA groups by subject, in the order of the names
        index: Any = pd.Index([labels[r["source_row"]] for r in rows], name="row")
        where = "by dataset row"
    else:
        index = pd.MultiIndex.from_tuples([(r["subject"], r["time"]) for r in rows], names=["ID", "TIME"])
        where = "by subject and time; pass the data ledger to index by dataset row"
    values["predictions"] = pd.DataFrame(
        {"PRED": [r["pred"] for r in rows], "IPRED": [r["ipred"] for r in rows], "CPRED": [r["cpred"] for r in rows]}, index
    )
    values["residuals"] = pd.DataFrame(
        {k.upper(): [r[k] for r in rows] for k in ("res", "ires", "wres", "iwres", "cwres")}, index
    )
    note["predictions"] = f"MANTRA's PRED, IPRED and CPRED, {where}"
    definition = (report.get("provenance") or {}).get("residual_definitions", "")
    note["residuals"] = f"MANTRA's definitions, not NONMEM's, {where}: {definition}"
