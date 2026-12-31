"""Cross-runtime prediction and likelihood fingerprinting between MANTRA and PharmPy.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any
import pandas as pd

from pharmpy.model import Model
import pharmpy.modeling as pm


from .iov import category_sympy_literal


def _detect_iov_occ_symbols(model: Model) -> list[str]:
    """Return any dataset occasion column symbols referenced in before_odes Piecewise conditions."""
    import sympy

    cols: list[str] = []
    before_odes = getattr(model.statements, "before_odes", ())
    for stmt in before_odes:
        expr = getattr(stmt, "expression", None)
        if expr is None:
            continue
        expr_sym = expr._sympy_() if hasattr(expr, "_sympy_") else expr
        for pw in expr_sym.atoms(sympy.Piecewise):
            for _, cond in pw.args:
                if isinstance(cond, sympy.Eq):
                    for side in (cond.lhs, cond.rhs):
                        if side.is_Symbol and str(side) not in cols:
                            cols.append(str(side))
    return cols


def _eval_before_odes_env(
    model: Model,
    param_vals: dict[Any, float],
    etas: dict[str, float] | None,
    occ_env: dict[str, Any] | None = None,
) -> dict[Any, float]:
    import sympy

    indiv_vals: dict[Any, Any] = dict(param_vals)
    if occ_env:
        for k, v in occ_env.items():
            indiv_vals[sympy.Symbol(k)] = category_sympy_literal(str(v))
    else:
        for col in _detect_iov_occ_symbols(model):
            indiv_vals.setdefault(sympy.Symbol(col), sympy.Integer(1))
    random = set(model.random_variables.names)
    for s in model.statements.before_odes:
        val = s.expression.subs(indiv_vals)
        if etas:
            val = val.subs({sympy.Symbol(k): v for k, v in etas.items()})
        val = val.subs({sym: 0.0 for sym in val.free_symbols if sym.name in random})
        indiv_vals[s.symbol] = float(val)
    return indiv_vals


def _evaluate_pharmpy_ode_numeric(
    model: Model,
    times: list[float],
    dose: float,
    etas: dict[str, float] | None = None,
    ipred_name: str = "IPRED",
    doses: list[tuple[float, float] | dict[str, Any]] | None = None,
    occasions: dict[str, list[Any]] | list[Any] | None = None,
) -> list[float]:
    """Numerically evaluate predictions for a PharmPy model with an ODE system.

    Substitutes parameter values into before_odes and the ODE equations,
    then integrates using scipy.integrate.solve_ivp. When `doses` or `occasions`
    is supplied, integrates piecewise across dose and occasion boundaries while
    maintaining compartment state continuity.
    """
    import numpy as np
    import scipy.integrate
    import sympy

    # 1. Structural parameter values from model.parameters
    param_vals = {p.symbol: float(p.init) for p in model.parameters}

    # 2. Extract ODE system
    odes = model.statements.ode_system
    if odes is None or not odes.eqs:
        raise ValueError("Model does not have ODE equations")

    state_funcs = [eq.lhs.args[0] for eq in odes.eqs]
    state_syms = [sympy.Symbol(f.name) for f in state_funcs]
    func_to_sym = {f: s for f, s in zip(state_funcs, state_syms)}
    t_sym = sympy.Symbol("t")

    dose_idx = 0
    for idx, f in enumerate(state_funcs):
        c_name = f.name.replace("A_", "")
        comp = odes.find_compartment(c_name)
        if comp and comp.doses:
            dose_idx = idx
            break

    pred_stmt = None
    for s in model.statements.after_odes:
        if str(s.symbol) in (ipred_name, "PRED"):
            pred_stmt = s
            break

    if doses is None and occasions is None:
        indiv_vals = _eval_before_odes_env(model, param_vals, etas, None)
        rhs_exprs = [eq.rhs.subs(indiv_vals).subs(func_to_sym) for eq in odes.eqs]
        f_lambdified = sympy.lambdify([t_sym, state_syms], rhs_exprs, "numpy")

        def ode_func(t, y):
            res = f_lambdified(t, list(y))
            return [float(res)] if isinstance(res, (int, float)) else [float(x) for x in res]

        y0 = [0.0] * len(state_syms)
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

    # Multi-dose / multi-occasion piecewise integration
    occ_cols = _detect_iov_occ_symbols(model)
    default_col = occ_cols[0] if occ_cols else "OCC"
    if isinstance(occasions, dict):
        occ_by_col = {col: list(vals) for col, vals in occasions.items()}
    elif isinstance(occasions, list):
        occ_by_col = {default_col: list(occasions)}
        for col in occ_cols[1:]:
            occ_by_col[col] = list(occasions)
    else:
        occ_by_col = {default_col: [1] * len(times)}

    for col, vals in occ_by_col.items():
        if len(vals) != len(times):
            raise ValueError(
                f"occasions[{col!r}] length ({len(vals)}) must match times length ({len(times)})"
            )

    # Normalize dose list
    norm_doses: list[tuple[float, float, dict[str, Any] | None]] = []
    if doses is None:
        first_occ = {col: vals[0] for col, vals in occ_by_col.items()} if times else {default_col: 1}
        norm_doses.append((0.0, float(dose), first_occ))
    else:
        for d_item in doses:
            if isinstance(d_item, dict):
                dt = float(d_item["time"])
                damt = float(d_item["amount"])
                docc = (
                    {default_col: d_item["occ"]}
                    if "occ" in d_item
                    else d_item.get("occasions")
                )
                norm_doses.append((dt, damt, docc))
            else:
                dt, damt = d_item
                norm_doses.append((float(dt), float(damt), None))

    # Build ordered event stream: doses at timestamp t sort before observations at timestamp t
    # (matching non-trough post-dose convention unless observation is before a dose at the same t
    # with an earlier occasion)
    events_stream: list[tuple[float, int, str, int]] = []
    for d_i, (dt, _, _) in enumerate(norm_doses):
        events_stream.append((dt, 0, "dose", d_i))
    for o_i, ot in enumerate(times):
        events_stream.append((float(ot), 1, "obs", o_i))
    events_stream.sort(key=lambda item: (item[0], item[1], item[3]))

    y_curr = [0.0] * len(state_syms)
    t_curr = 0.0
    active_occ = {col: vals[0] for col, vals in occ_by_col.items()} if times else {default_col: 1}
    preds_by_idx: dict[int, float] = {}

    def _integrate_step(t0: float, t1: float, y_state: list[float], indiv_env: dict[Any, float]) -> list[float]:
        if t1 <= t0:
            return list(y_state)
        rhs_exprs = [eq.rhs.subs(indiv_env).subs(func_to_sym) for eq in odes.eqs]
        f_lam = sympy.lambdify([t_sym, state_syms], rhs_exprs, "numpy")

        def _ode(t, y):
            res = f_lam(t, list(y))
            return [float(res)] if isinstance(res, (int, float)) else [float(x) for x in res]

        try:
            sol = scipy.integrate.solve_ivp(
                _ode,
                (t0, t1),
                y_state,
                t_eval=[t1],
                method="Radau",
                rtol=1e-12,
                atol=1e-14,
            )
        except Exception:
            sol = scipy.integrate.solve_ivp(
                _ode,
                (t0, t1),
                y_state,
                t_eval=[t1],
                method="RK45",
                rtol=1e-10,
                atol=1e-12,
            )
        return [float(sol.y[i, -1]) for i in range(len(state_syms))]

    indiv_curr = _eval_before_odes_env(model, param_vals, etas, active_occ)
    for ev_time, _, ev_kind, ev_idx in events_stream:
        if ev_time > t_curr:
            y_curr = _integrate_step(t_curr, ev_time, y_curr, indiv_curr)
            t_curr = ev_time
        if ev_kind == "dose":
            _, damt, docc = norm_doses[ev_idx]
            if docc is not None:
                active_occ.update(docc)
                indiv_curr = _eval_before_odes_env(model, param_vals, etas, active_occ)
            y_curr[dose_idx] += damt
        else:
            obs_occ = {col: vals[ev_idx] for col, vals in occ_by_col.items()}
            if obs_occ != active_occ:
                active_occ = obs_occ
                indiv_curr = _eval_before_odes_env(model, param_vals, etas, active_occ)
            if pred_stmt is None:
                preds_by_idx[ev_idx] = float(y_curr[0])
            else:
                state_step_vals = {s: y_curr[i] for i, s in enumerate(state_syms)}
                state_func_vals = {f: y_curr[i] for i, f in enumerate(state_funcs)}
                step_env = dict(indiv_curr)
                step_env.update(state_func_vals)
                step_env.update(state_step_vals)
                preds_by_idx[ev_idx] = float(pred_stmt.expression.subs(step_env))

    return [preds_by_idx[i] for i in range(len(times))]


def evaluate_pharmpy_predictions(
    model: Model,
    times: list[float],
    dose: float,
    etas: dict[str, float] | None = None,
    dvid: int = 1,
    doses: list[tuple[float, float] | dict[str, Any]] | None = None,
    occasions: dict[str, list[Any]] | list[Any] | None = None,
) -> list[float]:
    """Evaluate predictions on a PharmPy Model given observation times and a dose.

    `dvid` selects which dependent variable's prediction (`IPRED` for DVID 1, `IPRED_<dvid>`
    beyond) a multi-endpoint model returns (issue #46). PharmPy's own prediction evaluators read
    the first dependent variable only, so any multi-DV model is integrated numerically here.
    When `doses` or `occasions` is provided (or the model contains IOV random variables),
    integrates piecewise across dose and occasion boundaries.
    """
    multi = len(model.dependent_variables) > 1
    if dvid != 1 and not multi:
        raise ValueError(f"dvid {dvid} requested from a single-endpoint model")
    if multi and not 1 <= dvid <= len(model.dependent_variables):
        raise ValueError(f"dvid {dvid} is not one of the model's {len(model.dependent_variables)} DVIDs")
    has_iov = bool(hasattr(model, "random_variables") and model.random_variables.iov)
    if multi or doses is not None or occasions is not None or has_iov:
        if not pm.has_odes(model):
            raise ValueError("multi-endpoint or IOV prediction evaluation requires an ODE-based model")
        ipred_name = "IPRED" if dvid == 1 else f"IPRED_{dvid}"
        return _evaluate_pharmpy_ode_numeric(
            model, times, dose, etas, ipred_name, doses=doses, occasions=occasions
        )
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
    doses: list[tuple[float, float] | dict[str, Any]] | None = None,
    occasions: dict[str, list[Any]] | list[Any] | None = None,
) -> dict[str, Any]:
    """Compute a deterministic SHA-256 fingerprint for PharmPy predictions.

    A multi-endpoint model's fingerprint is taken per DVID; a `dvid` of 1 on a single-endpoint model
    hashes exactly what it always has.
    """
    preds = evaluate_pharmpy_predictions(
        model, times, dose, etas, dvid, doses=doses, occasions=occasions
    )
    payload: dict[str, Any] = {
        "times": times,
        "dose": dose,
        "etas": etas or {},
        "predictions": preds,
    }
    if len(model.dependent_variables) > 1:
        payload["dvid"] = dvid
    if doses is not None:
        payload["doses"] = doses
    if occasions is not None:
        payload["occasions"] = occasions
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
