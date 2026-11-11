"""Cross-runtime prediction and likelihood fingerprinting between MANTRA and PharmPy.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any
import pandas as pd

from pharmpy.model import Model
import pharmpy.modeling as pm


def _evaluate_pharmpy_ode_numeric(
    model: Model,
    times: list[float],
    dose: float,
    etas: dict[str, float] | None = None,
    ipred_name: str = "IPRED",
) -> list[float]:
    """Numerically evaluate predictions for a PharmPy model with an ODE system.

    Substitutes parameter values into before_odes and the ODE equations,
    then integrates using scipy.integrate.solve_ivp.
    """
    import numpy as np
    import scipy.integrate
    import sympy

    # 1. Structural parameter values from model.parameters
    param_vals = {p.symbol: float(p.init) for p in model.parameters}

    # 2. Evaluate before_odes individual parameters
    indiv_vals = dict(param_vals)
    for s in model.statements.before_odes:
        val = s.expression.subs(indiv_vals)
        if etas:
            val = val.subs({sympy.Symbol(k): v for k, v in etas.items()})
        val = val.subs({sym: 0.0 for sym in val.free_symbols if sym.name.startswith("ETA_")})
        indiv_vals[s.symbol] = float(val)

    # 3. Extract ODE system
    odes = model.statements.ode_system
    if odes is None or not odes.eqs:
        raise ValueError("Model does not have ODE equations")

    state_funcs = [eq.lhs.args[0] for eq in odes.eqs]
    state_syms = [sympy.Symbol(f.name) for f in state_funcs]
    func_to_sym = {f: s for f, s in zip(state_funcs, state_syms)}

    rhs_exprs = [eq.rhs.subs(indiv_vals).subs(func_to_sym) for eq in odes.eqs]
    t_sym = sympy.Symbol("t")
    f_lambdified = sympy.lambdify([t_sym, state_syms], rhs_exprs, "numpy")

    def ode_func(t, y):
        res = f_lambdified(t, list(y))
        return [float(res)] if isinstance(res, (int, float)) else [float(x) for x in res]

    # 4. Initial conditions
    y0 = [0.0] * len(state_syms)
    dose_idx = 0
    for idx, f in enumerate(state_funcs):
        c_name = f.name.replace("A_", "")
        comp = odes.find_compartment(c_name)
        if comp and comp.doses:
            dose_idx = idx
            break
    y0[dose_idx] = dose

    max_t = max(times) if times else 1.0
    try:
        sol = scipy.integrate.solve_ivp(
            ode_func,
            (0.0, max(max_t, 1.0)),
            y0,
            t_eval=times,
            method="Radau",
            rtol=1e-12,
            atol=1e-14,
        )
    except Exception:
        sol = scipy.integrate.solve_ivp(
            ode_func,
            (0.0, max(max_t, 1.0)),
            y0,
            t_eval=times,
            method="RK45",
            rtol=1e-10,
            atol=1e-12,
        )

    # 5. Evaluate after_odes (IPRED)
    pred_stmt = None
    for s in model.statements.after_odes:
        if str(s.symbol) in (ipred_name, "PRED"):
            pred_stmt = s
            break

    if pred_stmt is None:
        return [float(sol.y[0, i]) for i in range(len(times))]

    preds = []
    for step_idx in range(len(times)):
        state_step_vals = {s: sol.y[i, step_idx] for i, s in enumerate(state_syms)}
        state_func_vals = {f: sol.y[i, step_idx] for i, f in enumerate(state_funcs)}
        step_env = dict(indiv_vals)
        step_env.update(state_func_vals)
        step_env.update(state_step_vals)
        pred_val = float(pred_stmt.expression.subs(step_env))
        preds.append(pred_val)

    return preds


def evaluate_pharmpy_predictions(
    model: Model,
    times: list[float],
    dose: float,
    etas: dict[str, float] | None = None,
    dvid: int = 1,
) -> list[float]:
    """Evaluate predictions on a PharmPy Model given observation times and a dose.

    `dvid` selects which dependent variable's prediction (`IPRED` for DVID 1, `IPRED_<dvid>`
    beyond) a multi-endpoint model returns (issue #46). PharmPy's own prediction evaluators read
    the first dependent variable only, so any multi-DV model is integrated numerically here.
    """
    multi = len(model.dependent_variables) > 1
    if dvid != 1 and not multi:
        raise ValueError(f"dvid {dvid} requested from a single-endpoint model")
    if multi and not 1 <= dvid <= len(model.dependent_variables):
        raise ValueError(f"dvid {dvid} is not one of the model's {len(model.dependent_variables)} DVIDs")
    if multi:
        if not pm.has_odes(model):
            raise ValueError("multi-endpoint prediction evaluation requires an ODE-based model")
        ipred_name = "IPRED" if dvid == 1 else f"IPRED_{dvid}"
        return _evaluate_pharmpy_ode_numeric(model, times, dose, etas, ipred_name)
    if pm.has_odes(model):
        num_comps = len(model.statements.ode_system.eqs) if model.statements.ode_system else 0
        if num_comps <= 2 and pm.has_linear_odes(model):
            try:
                eval_model = pm.solve_ode_system(model)
                df = pd.DataFrame(
                    {
                        "ID": [1] * len(times),
                        "TIME": times,
                        "t": times,
                        "AMT": [dose] * len(times),
                        "EVID": [0] * len(times),
                        "DV": [0.0] * len(times),
                    }
                )
                if etas:
                    etas_df = pd.DataFrame(etas, index=[1])
                    series = pm.evaluate_individual_prediction(eval_model, etas=etas_df, dataset=df)
                else:
                    series = pm.evaluate_population_prediction(eval_model, dataset=df)
                return [float(x) for x in series.tolist()]
            except Exception:
                return _evaluate_pharmpy_ode_numeric(model, times, dose, etas)
        else:
            return _evaluate_pharmpy_ode_numeric(model, times, dose, etas)
    else:
        df = pd.DataFrame(
            {
                "ID": [1] * len(times),
                "TIME": times,
                "t": times,
                "AMT": [dose] * len(times),
                "EVID": [0] * len(times),
                "DV": [0.0] * len(times),
            }
        )
        if etas:
            etas_df = pd.DataFrame(etas, index=[1])
            series = pm.evaluate_individual_prediction(model, etas=etas_df, dataset=df)
        else:
            series = pm.evaluate_population_prediction(model, dataset=df)
        return [float(x) for x in series.tolist()]


def compute_prediction_fingerprint(
    model: Model,
    times: list[float],
    dose: float,
    etas: dict[str, float] | None = None,
    dvid: int = 1,
) -> dict[str, Any]:
    """Compute a deterministic SHA-256 fingerprint for PharmPy predictions.

    A multi-endpoint model's fingerprint is taken per DVID; a `dvid` of 1 on a single-endpoint model
    hashes exactly what it always has.
    """
    preds = evaluate_pharmpy_predictions(model, times, dose, etas, dvid)
    payload: dict[str, Any] = {
        "times": times,
        "dose": dose,
        "etas": etas or {},
        "predictions": preds,
    }
    if len(model.dependent_variables) > 1:
        payload["dvid"] = dvid
    content = json.dumps(payload, sort_keys=True)
    fp_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return {
        "model": model.name,
        "dose": dose,
        "times": times,
        "predictions": preds,
        "fingerprint": fp_hash,
    }


def compare_predictions(
    mantra_preds: list[float],
    pharmpy_preds: list[float],
    atol: float = 1e-10,
    rtol: float = 1e-8,
) -> dict[str, Any]:
    """Compare MANTRA and PharmPy prediction vectors."""
    if len(mantra_preds) != len(pharmpy_preds):
        return {
            "passed": False,
            "reason": f"length mismatch: {len(mantra_preds)} vs {len(pharmpy_preds)}",
            "max_abs_diff": float("inf"),
            "max_rel_diff": float("inf"),
        }

    max_abs_diff = 0.0
    max_rel_diff = 0.0
    for m, p in zip(mantra_preds, pharmpy_preds):
        diff = abs(m - p)
        max_abs_diff = max(max_abs_diff, diff)
        scale = max(abs(m), abs(p), 1e-12)
        max_rel_diff = max(max_rel_diff, diff / scale)

    passed = max_abs_diff <= atol or max_rel_diff <= rtol
    return {
        "passed": passed,
        "max_abs_diff": max_abs_diff,
        "max_rel_diff": max_rel_diff,
    }
