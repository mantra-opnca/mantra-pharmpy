"""Translation from PharmPy Model AST to MANTRA model IR and JSON packages.
"""

from __future__ import annotations

import json
import math
from typing import Any
import sympy

from pharmpy.model import Infusion, JointNormalDistribution, Model, NormalDistribution, output

from . import units
from .expr import KnownSymbols, mantra_ast_to_sympy, sympy_to_mantra_ast
from .iov import reconstruct_iov_from_pharmpy, strip_zeroed_iov_piecewise
from .ir import (
    ComponentIR,
    EndpointIR,
    IndividualParameterIR,
    LikelihoodIR,
    MantraModelIR,
    ParameterIR,
    RandomEffectBlockIR,
    covariance_from_lower,
    dump_mantra_ir,
    held_parameter_request_from_ir,
)


def _time_symbols(model: Model) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """The model's event-time symbols as MANTRA's literal `time` leaf (issue #303): the dataset's
    independent-variable column (NONMEM's `TIME`) and the ODE system's `t`, in the unit the dataset
    declares for that column. A time read without a declared unit is refused, never assumed."""
    names: list[str] = []
    unit = None
    datainfo = getattr(model, "datainfo", None)
    if datainfo is not None:
        try:
            column = datainfo.idv_column
        except (IndexError, KeyError, ValueError):
            column = None
        if column is not None:
            names.append(column.name)
            unit = column.variable.properties.get("unit")
    ode = getattr(model.statements, "ode_system", None)
    if ode is not None and getattr(ode, "t", None) is not None:
        names.append(str(ode.t))
    if unit is None or str(unit) in ("", "1"):
        refusal = (
            "the model reads the event time, but the dataset declares no unit for its time "
            "column; MANTRA's `time` leaf needs one (issue #303)"
        )
        return {}, {name: refusal for name in names}
    leaf = {"op": "time", "unit": {"symbol": str(unit)}}
    return {name: dict(leaf) for name in names}, {}


def _omega_leaf(block: str, row: str, col: str) -> dict[str, str]:
    """The `omega` leaf (variance form) for the PharmPy covariance parameter of one IIV cell."""
    return {"op": "omega", "block": block, "row": row, "col": col, "form": "variance"}


def _replace_zero_guard_piecewise(expr: sympy.Expr, ipred_sym: sympy.Symbol) -> sympy.Expr:
    """Replace PharmPy's proportional-error zero-guard `Piecewise((eps, Eq(IPRED, 0)), (IPRED, True))`
    with `IPRED` so the algebraic form of `Y` can be matched cleanly."""
    for pw in list(expr.atoms(sympy.Piecewise)):
        args = pw.args
        if len(args) == 2 and args[1][0] == ipred_sym:
            expr = expr.subs(pw, ipred_sym)
    return expr


def _reconstruct_component(
    cs: Any,
    ipred_assignments: dict[str, Any],
    known_for_ode: KnownSymbols,
    omega_names: dict[tuple[str, str, str], str | None],
    mantra_meta: dict[str, Any],
    certificate_entries: list[dict[str, str]],
) -> ComponentIR:
    """Reconstruct a `ComponentIR` directly from PharmPy's `CompartmentalSystem` (`cs`) and `IPRED`."""
    meta_comps = mantra_meta.get("components", [])
    meta_comp = meta_comps[0] if len(meta_comps) == 1 else {}
    comp_id = meta_comp.get("id", "PK")
    meta_props = meta_comp.get("properties", {})
    meta_state_units = meta_props.get("state_units")

    if cs is None or not hasattr(cs, "compartment_names"):
        return ComponentIR(
            kind="generic_ode",
            id=comp_id,
            properties={"compartments": ["Central"], "derivatives": []},
        )

    comp_names = list(cs.compartment_names)

    # Check if the model was authored as `generic_ode` and its compartmental system still matches
    # the authored ODE system algebraically.
    if meta_comp.get("kind") == "generic_ode":
        reconstructed_ode = _reconstruct_generic_ode_from_cs(
            cs, comp_id, known_for_ode, omega_names, meta_comp, certificate_entries
        )
        if reconstructed_ode is not None:
            return reconstructed_ode

    # Check if `cs` matches a canonical analytical structure (`CENTRAL`, optional `DEPOT*`, optional `PERIPHERAL*`).
    central_comp = cs.find_compartment("CENTRAL")
    other_names = [n for n in comp_names if n != "CENTRAL"]
    if central_comp is not None and all(
        n.startswith("DEPOT") or n.startswith("PERIPHERAL") for n in other_names
    ):
        depot_names = [n for n in comp_names if n.startswith("DEPOT")]
        periph_names = [n for n in comp_names if n.startswith("PERIPHERAL")]

        # Extract central volume from IPRED = A_CENTRAL(t) / V if available
        c_amount = central_comp.amount._sympy_()
        v_from_ipred: sympy.Symbol | None = None
        if "IPRED" in ipred_assignments:
            ip_rhs = ipred_assignments["IPRED"].expression
            ip_rhs = ip_rhs._sympy_() if hasattr(ip_rhs, "_sympy_") else ip_rhs
            ratio = sympy.simplify(c_amount / ip_rhs)
            if ratio.is_Symbol:
                v_from_ipred = ratio

        # Validate depot flows (each depot flows only into CENTRAL with a single rate symbol)
        depot_rates: list[str] = []
        depots_valid = True
        for d_name in depot_names:
            d_comp = cs.find_compartment(d_name)
            flow_dc = cs.get_flow(d_comp, central_comp)
            flow_dc = flow_dc._sympy_() if hasattr(flow_dc, "_sympy_") else flow_dc
            if not flow_dc.is_Symbol or cs.get_flow(central_comp, d_comp) != 0 or cs.get_flow(d_comp, output) != 0:
                depots_valid = False
                break
            depot_rates.append(str(flow_dc))

        k_out = cs.get_flow(central_comp, output)
        k_out = k_out._sympy_() if hasattr(k_out, "_sympy_") else k_out

        if depots_valid and k_out != 0:
            has_infusion = any(
                isinstance(d, Infusion) for d in getattr(central_comp, "doses", ())
            )
            if c_amount not in k_out.atoms(sympy.Function):
                # Linear elimination: k_out = cl / v
                num, den = sympy.fraction(k_out)
                if num.is_Symbol and den.is_Symbol:
                    cl_name = str(num)
                    v_name = str(den)
                    if not periph_names and len(depot_names) <= 1 and not (
                        meta_comp.get("kind") == "mammillary_linear" and not meta_props.get("peripherals")
                    ):
                        if len(depot_names) == 1:
                            route = "extravascular_first_order"
                        elif has_infusion:
                            route = "infusion"
                        else:
                            route = "iv_bolus"
                        props: dict[str, Any] = {
                            "administration": route,
                            "clearance": cl_name,
                            "volume": v_name,
                        }
                        if len(depot_names) == 1:
                            props["absorption_rate"] = depot_rates[0]
                        if meta_state_units:
                            props["state_units"] = meta_state_units
                        certificate_entries.append(
                            {
                                "construct": "one_compartment_linear_pk",
                                "class": "exact",
                                "explanation": "reconstructed one-compartment linear PK structure",
                            }
                        )
                        return ComponentIR(kind="one_compartment_linear", id=comp_id, properties=props)

                    # Mammillary linear model
                    peri_list: list[dict[str, str]] = []
                    peripherals_valid = True
                    v_sym = sympy.Symbol(v_name)
                    for p_name in periph_names:
                        p_comp = cs.find_compartment(p_name)
                        k_cp = cs.get_flow(central_comp, p_comp)
                        k_pc = cs.get_flow(p_comp, central_comp)
                        k_cp = k_cp._sympy_() if hasattr(k_cp, "_sympy_") else k_cp
                        k_pc = k_pc._sympy_() if hasattr(k_pc, "_sympy_") else k_pc
                        if k_cp == 0 or k_pc == 0 or cs.get_flow(p_comp, output) != 0:
                            peripherals_valid = False
                            break
                        q_sym = sympy.simplify(k_cp * v_sym)
                        vp_sym = sympy.simplify(q_sym / k_pc)
                        if not (q_sym.is_Symbol and vp_sym.is_Symbol):
                            peripherals_valid = False
                            break
                        peri_list.append({"clearance": str(q_sym), "volume": str(vp_sym)})

                    if peripherals_valid:
                        if depot_names:
                            dosing: dict[str, Any] = {
                                "mode": "depot",
                                "depots": [
                                    {"rate_constant": ka, "dosing": "bolus", "dose_fraction": None}
                                    for ka in depot_rates
                                ],
                            }
                        elif has_infusion:
                            dosing = {"mode": "direct", "route": "infusion"}
                        else:
                            dosing = {"mode": "direct", "route": "iv_bolus"}
                        props = {
                            "dosing": dosing,
                            "central_clearance": cl_name,
                            "central_volume": v_name,
                            "peripherals": peri_list,
                        }
                        if meta_state_units:
                            props["state_units"] = meta_state_units
                        certificate_entries.append(
                            {
                                "construct": "mammillary_linear_pk",
                                "class": "exact",
                                "explanation": f"reconstructed mammillary linear PK with {len(peri_list)} peripheral compartments",
                            }
                        )
                        return ComponentIR(kind="mammillary_linear", id=comp_id, properties=props)

            elif not periph_names and not depot_names:
                # Nonlinear elimination on single CENTRAL compartment: Michaelis-Menten or Zero-Order
                route = "infusion" if has_infusion else "iv_bolus"
                num, den = sympy.fraction(k_out)
                v_name = (
                    str(v_from_ipred)
                    if v_from_ipred is not None
                    else str(meta_props.get("volume", "V"))
                )
                if den == c_amount and num.is_Symbol:
                    props = {
                        "administration": route,
                        "rate": str(num),
                        "volume": v_name,
                    }
                    if meta_state_units:
                        props["state_units"] = meta_state_units
                    certificate_entries.append(
                        {
                            "construct": "one_compartment_zero_order_elimination_pk",
                            "class": "exact",
                            "explanation": "reconstructed one-compartment zero-order elimination PK structure",
                        }
                    )
                    return ComponentIR(
                        kind="one_compartment_zero_order_elimination", id=comp_id, properties=props
                    )
                if num.is_Symbol and sympy.diff(den, c_amount) == 1:
                    rest = sympy.simplify(den - c_amount)
                    v_sym = sympy.Symbol(v_name)
                    km_sym = sympy.simplify(rest / v_sym)
                    if km_sym.is_Symbol:
                        props = {
                            "administration": route,
                            "vmax": str(num),
                            "km": str(km_sym),
                            "volume": v_name,
                        }
                        if meta_state_units:
                            props["state_units"] = meta_state_units
                        certificate_entries.append(
                            {
                                "construct": "one_compartment_michaelis_menten_pk",
                                "class": "exact",
                                "explanation": "reconstructed one-compartment Michaelis-Menten PK structure",
                            }
                        )
                        return ComponentIR(
                            kind="one_compartment_michaelis_menten", id=comp_id, properties=props
                        )

    # Reconstruct as `generic_ode` directly from the ODE system equations.
    reconstructed_ode = _reconstruct_generic_ode_from_cs(
        cs, comp_id, known_for_ode, omega_names, meta_comp, certificate_entries
    )
    if reconstructed_ode is not None:
        return reconstructed_ode

    return ComponentIR(
        kind="generic_ode",
        id=comp_id,
        properties={"compartments": comp_names, "derivatives": []},
    )


def _reconstruct_generic_ode_from_cs(
    cs: Any,
    comp_id: str,
    known_for_ode: KnownSymbols,
    omega_names: dict[tuple[str, str, str], str | None],
    meta_comp: dict[str, Any],
    certificate_entries: list[dict[str, str]],
) -> ComponentIR | None:
    """Reconstruct a `generic_ode` ComponentIR from `cs.eqs`."""
    comp_names = list(cs.compartment_names)
    t_sym = getattr(cs, "t", sympy.Symbol("t"))
    if hasattr(t_sym, "_sympy_"):
        t_sym = t_sym._sympy_()

    dose_comp = comp_names[0] if comp_names else "Central"
    for c_name in comp_names:
        c_obj = cs.find_compartment(c_name)
        if c_obj is not None and getattr(c_obj, "doses", ()):
            dose_comp = c_name
            break

    func_to_state = {sympy.Function(f"A_{c}")(t_sym): sympy.Symbol(c) for c in comp_names}
    known_with_states = KnownSymbols(
        {**known_for_ode, **{c: "state" for c in comp_names}},
        known_for_ode.refusals,
    )

    eq_by_comp: dict[str, sympy.Expr] = {}
    for eq in getattr(cs, "eqs", ()):
        lhs = eq.lhs._sympy_() if hasattr(eq.lhs, "_sympy_") else eq.lhs
        rhs = eq.rhs._sympy_() if hasattr(eq.rhs, "_sympy_") else eq.rhs
        if lhs.args and isinstance(lhs.args[0], sympy.Function):
            fname = lhs.args[0].func.__name__
            if fname.startswith("A_"):
                c_name = fname[2:]
                eq_by_comp[c_name] = rhs.subs(func_to_state)

    derivatives: list[dict[str, Any]] = []
    for c_name in comp_names:
        rhs_sym = eq_by_comp.get(c_name, sympy.Integer(0))
        derivatives.append(sympy_to_mantra_ast(rhs_sym, known_with_states))

    # If `meta_comp` was a `generic_ode` with the same compartments and dose compartment, check
    # whether each derivative in `meta_comp` is algebraically identical to `eq_by_comp[c_name]`;
    # if so, preserve the authored AST node order (e.g. `subtract` vs SymPy's canonical `add`).
    meta_props = meta_comp.get("properties", {})
    if (
        meta_comp.get("kind") == "generic_ode"
        and meta_props.get("compartments") == comp_names
        and meta_props.get("dosing", {}).get("dose_compartment") == dose_comp
        and len(meta_props.get("derivatives", [])) == len(comp_names)
    ):
        all_match = True
        for c_name, meta_deriv in zip(comp_names, meta_props["derivatives"]):
            try:
                meta_sym = mantra_ast_to_sympy(meta_deriv, omega_names)
                if sympy.simplify(meta_sym - eq_by_comp.get(c_name, sympy.Integer(0))) != 0:
                    all_match = False
                    break
            except Exception:
                all_match = False
                break
        if all_match:
            derivatives = meta_props["derivatives"]

    props: dict[str, Any] = {
        "compartments": comp_names,
        "derivatives": derivatives,
        "dosing": {"mode": "direct", "dose_compartment": dose_comp},
    }
    if meta_props.get("state_units"):
        props["state_units"] = meta_props["state_units"]

    certificate_entries.append(
        {
            "construct": "component.generic_ode",
            "class": "exact",
            "explanation": f"reconstructed generic ODE component with {len(comp_names)} compartments",
        }
    )
    return ComponentIR(kind="generic_ode", id=comp_id, properties=props)


def _reconstruct_single_endpoint(
    y_name: str,
    dvid: int,
    ipred_assignments: dict[str, Any],
    dependent_assignments: dict[str, Any],
    helper_subs: dict[sympy.Symbol, sympy.Expr],
    ruv_syms: set[sympy.Symbol],
    ruv_variance_params: dict[str, str],
    converted_ruv_params: set[str],
    parameters_by_id: dict[str, ParameterIR],
    comp_ir: ComponentIR,
    meta_endpoint: dict[str, Any] | None,
    certificate_entries: list[dict[str, str]],
) -> EndpointIR:
    """Reconstruct one `EndpointIR` from its `IPRED` and `Y` assignments."""
    ipred_name = "IPRED" if dvid == 1 else f"IPRED_{dvid}"
    if ipred_name not in ipred_assignments and dvid == 1 and "PRED" in ipred_assignments:
        ipred_name = "PRED"
    ipred_sym = sympy.Symbol(ipred_name)

    ep_id = meta_endpoint["id"] if meta_endpoint and "id" in meta_endpoint else (
        "DV" if dvid == 1 else f"DV_{dvid}"
    )

    # 1. Reconstruct prediction
    prediction: str | dict[str, Any] = "central_concentration"
    if ipred_name in ipred_assignments:
        ip_rhs = ipred_assignments[ipred_name].expression
        ip_rhs = ip_rhs._sympy_() if hasattr(ip_rhs, "_sympy_") else ip_rhs
        if isinstance(ip_rhs, sympy.Function) and ip_rhs.func.__name__.startswith("A_"):
            c_name = ip_rhs.func.__name__[2:]
            if (
                c_name == "CENTRAL"
                and comp_ir.kind != "generic_ode"
                and not (
                    meta_endpoint
                    and isinstance(meta_endpoint.get("prediction"), dict)
                )
            ):
                prediction = "central_amount"
            else:
                prediction = {"compartment": {"id": c_name}}
        else:
            prediction = "central_concentration"

    # 2. Reconstruct likelihood from Y
    y_stmt = dependent_assignments.get(y_name)
    if y_stmt is None:
        raise ValueError(f"dependent variable {y_name} has no assignment")
    y_expr = y_stmt.expression
    y_expr = y_expr._sympy_() if hasattr(y_expr, "_sympy_") else y_expr
    if helper_subs:
        y_expr = y_expr.subs(helper_subs)
    y_expr = _replace_zero_guard_piecewise(y_expr, ipred_sym)

    lh_kind: str | None = None
    lh_props: dict[str, Any] = {}
    rewrote_variance = False

    def _resolve_scale_param(coeff: sympy.Expr, eps_s: sympy.Symbol) -> str | None:
        nonlocal rewrote_variance
        if coeff.is_Symbol and str(coeff) in parameters_by_id and eps_s.name not in ruv_variance_params:
            return str(coeff)
        if coeff == 1 and eps_s.name in ruv_variance_params:
            p_name = ruv_variance_params[eps_s.name]
            if p_name not in converted_ruv_params and p_name in parameters_by_id:
                parameters_by_id[p_name].value = math.sqrt(max(0.0, parameters_by_id[p_name].value))
                converted_ruv_params.add(p_name)
            rewrote_variance = True
            return p_name
        return None

    # Check log_normal: Y = IPRED * exp(sigma * eps)
    quotient = sympy.simplify(y_expr / ipred_sym)
    if isinstance(quotient, sympy.exp):
        arg = quotient.args[0]
        eps_in_arg = [s for s in arg.free_symbols if s in ruv_syms]
        if len(eps_in_arg) == 1:
            eps_s = eps_in_arg[0]
            coeff = sympy.simplify(arg / eps_s)
            sig_name = _resolve_scale_param(coeff, eps_s)
            if sig_name is not None:
                lh_kind = "log_normal"
                lh_props = {"sigma": sig_name}

    if lh_kind is None:
        err = sympy.expand(y_expr - ipred_sym)
        eps_in_err = sorted(err.free_symbols & ruv_syms, key=lambda s: s.name)
        add_param: str | None = None
        prop_param: str | None = None
        rebuilt_err = sympy.Integer(0)
        for eps_s in eps_in_err:
            term = sympy.expand(err.coeff(eps_s))
            if term == 0:
                continue
            if ipred_sym in term.free_symbols:
                scale = sympy.simplify(term / ipred_sym)
                if ipred_sym not in scale.free_symbols:
                    resolved = _resolve_scale_param(scale, eps_s)
                    if resolved is not None:
                        prop_param = resolved
                        rebuilt_err += term * eps_s
            else:
                resolved = _resolve_scale_param(term, eps_s)
                if resolved is not None:
                    add_param = resolved
                    rebuilt_err += term * eps_s

        if sympy.simplify(err - rebuilt_err) == 0:
            if add_param and prop_param:
                lh_kind = "combined_normal"
                lh_props = {"sigma_add": add_param, "sigma_prop": prop_param}
            elif add_param:
                lh_kind = "additive_normal"
                lh_props = {"sigma_add": add_param}
            elif prop_param:
                lh_kind = "proportional_normal"
                lh_props = {"sigma_prop": prop_param}

    if lh_kind is None:
        raise ValueError(f"unsupported residual error expression on {y_name}: {y_expr}")

    if rewrote_variance:
        certificate_entries.append(
            {
                "construct": f"endpoint.{ep_id}.residual.{lh_kind}",
                "class": "equivalent_rewrite",
                "explanation": "PharmPy RUV variance parameter converted to MANTRA residual standard deviation (sqrt(init))",
            }
        )

    ep_unit = None
    if meta_endpoint and meta_endpoint.get("prediction") == prediction:
        ep_unit = meta_endpoint.get("unit")

    return EndpointIR(
        id=ep_id,
        component=comp_ir.id,
        prediction=prediction,
        likelihood=LikelihoodIR(kind=lh_kind, properties=lh_props),
        unit=ep_unit,
    )


def from_pharmpy(
    model: Model,
    target_schema: str = "mantra.model-package/v1alpha5",
    unit_overrides: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert a PharmPy Model object into a MANTRA model package dictionary.

    `unit_overrides` is an optional mapping supplying UCUM unit symbols for parameters,
    individual parameters, or endpoints (keyed by `"parameters.<id>"`,
    `"individual_parameters.<id>"`, `"endpoints.<id>"`, or bare `"<id>"`), useful when
    importing external PharmPy models or models with newly added parameters from
    `pharmpy.modeling` transformations.

    Returns:
        (mantra_package, translation_certificate)
    """
    certificate_entries: list[dict[str, str]] = []
    source_map: dict[str, Any] = {
        "parameters": {},
        "random_effects": {},
        "individual_parameters": {},
        "components": {},
        "endpoints": {},
    }

    mantra_meta: dict[str, Any] = {}
    if (
        hasattr(model, "description")
        and model.description
        and model.description.startswith("MANTRA-METADATA:")
    ):
        try:
            mantra_meta = json.loads(model.description[len("MANTRA-METADATA:") :])
        except Exception:
            mantra_meta = {}

    # A `str` kind, or a complete `omega`/`sigma` leaf template for a symbol that reads the model's
    # own variability (issue #97); see `sympy_to_mantra_ast`.
    symbol_types: dict[str, Any] = {}
    omega_names: dict[tuple[str, str, str], str | None] = {}

    # 1. Random variables (IIV)
    re_blocks: list[RandomEffectBlockIR] = []
    iiv_param_names: set[str] = set()

    if hasattr(model, "random_variables") and model.random_variables.iiv:
        iiv = model.random_variables.iiv
        for idx, dist in enumerate(iiv):
            if isinstance(dist, NormalDistribution):
                eff_name = dist.names[0]
                fixed_here: list[tuple[str, str]] = []
                symbol_types[eff_name] = "random_effect"
                var_expr = dist.variance
                cov_val = 0.1
                block_id = f"IIV_{eff_name}" if len(iiv) > 1 else "IIV"
                if hasattr(var_expr, "name") and var_expr.name in model.parameters:
                    cov_val = float(model.parameters[var_expr.name].init)
                    iiv_param_names.add(var_expr.name)
                    if model.parameters[var_expr.name].fix:
                        fixed_here.append((eff_name, eff_name))
                    symbol_types[var_expr.name] = _omega_leaf(block_id, eff_name, eff_name)
                    omega_names[(block_id, eff_name, eff_name)] = var_expr.name
                elif isinstance(var_expr, (int, float)):
                    cov_val = float(var_expr)

                re_blocks.append(
                    RandomEffectBlockIR(
                        id=block_id,
                        effects=[eff_name],
                        covariance=[[cov_val]],
                        fixed_covariances=fixed_here,
                    )
                )
                source_map["random_effects"][eff_name] = eff_name
            elif isinstance(dist, JointNormalDistribution):
                effects = list(dist.names)
                for eff in effects:
                    symbol_types[eff] = "random_effect"
                    source_map["random_effects"][eff] = eff

                cov_mat: list[list[float]] = []
                fixed_here = []
                n_eff = len(effects)
                block_id = f"IIV_{idx+1}" if len(iiv) > 1 else "IIV"
                for r in range(n_eff):
                    row: list[float] = []
                    for c in range(n_eff):
                        elem = dist.variance[r, c]
                        val = 0.0
                        elem_sympy = elem._sympy_() if hasattr(elem, "_sympy_") else elem
                        if hasattr(elem_sympy, "name") and elem_sympy.name in model.parameters:
                            val = float(model.parameters[elem_sympy.name].init)
                            iiv_param_names.add(elem_sympy.name)
                            if model.parameters[elem_sympy.name].fix and r <= c:
                                fixed_here.append((effects[r], effects[c]))
                            symbol_types.setdefault(
                                elem_sympy.name,
                                _omega_leaf(block_id, effects[r], effects[c]),
                            )
                            omega_names[(block_id, effects[r], effects[c])] = elem_sympy.name
                        elif isinstance(elem_sympy, (int, float)):
                            val = float(elem_sympy)
                        elif elem_sympy.is_Number:
                            val = float(elem_sympy)
                        row.append(val)
                    cov_mat.append(row)

                re_blocks.append(
                    RandomEffectBlockIR(
                        id=block_id,
                        effects=effects,
                        covariance=cov_mat,
                        fixed_covariances=fixed_here,
                    )
                )

    # Issue #34: several independent PharmPy distributions are one MANTRA block whose declared
    # block-diagonal structure has a group per distribution: the cross-distribution covariances
    # are structural zeros in both, and MANTRA has exactly one subject-level block.
    if len(re_blocks) > 1:
        effects_all = [eff for block in re_blocks for eff in block.effects]
        n_all = len(effects_all)
        merged = [[0.0] * n_all for _ in range(n_all)]
        offset = 0
        for block in re_blocks:
            size = len(block.effects)
            for r in range(size):
                for c in range(size):
                    merged[offset + r][offset + c] = block.covariance[r][c]
            offset += size
        for kind in symbol_types.values():
            if isinstance(kind, dict) and kind.get("op") == "omega":
                kind["block"] = "IIV"
        rebuilt_omega_names: dict[tuple[str, str, str], str | None] = {}
        for eff_a in effects_all:
            for eff_b in effects_all:
                rebuilt_omega_names[("IIV", eff_a, eff_b)] = None
        for (_, r_eff, c_eff), p_name in omega_names.items():
            rebuilt_omega_names[("IIV", r_eff, c_eff)] = p_name
        omega_names = rebuilt_omega_names
        re_blocks = [
            RandomEffectBlockIR(
                id="IIV",
                effects=effects_all,
                covariance=merged,
                structure=[list(block.effects) for block in re_blocks],
                fixed_covariances=[pair for block in re_blocks for pair in block.fixed_covariances],
            )
        ]

    # Restore factor-declared covariance metadata (`covariance_cholesky`) when the block's
    # covariance cells in PharmPy are unchanged from the factor's product.
    meta_re_list = mantra_meta.get("random_effects", [])
    if len(re_blocks) == 1 and len(meta_re_list) == 1:
        meta_re = meta_re_list[0]
        if meta_re.get("effects") == re_blocks[0].effects:
            re_blocks[0].id = meta_re.get("id", re_blocks[0].id)
            factor = meta_re.get("covariance_cholesky")
            if factor is not None and re_blocks[0].structure is None:
                prod = covariance_from_lower(factor)
                n_e = len(re_blocks[0].effects)
                if all(
                    abs(prod[i][j] - re_blocks[0].covariance[i][j]) <= 1e-14
                    for i in range(n_e)
                    for j in range(n_e)
                ):
                    re_blocks[0].covariance_cholesky = factor
                    re_blocks[0].covariance_declared = bool(meta_re.get("covariance_declared", False))

    # Inspect RUV distributions to distinguish unit-variance epsilons from variance-parameterized epsilons
    ruv_syms: set[sympy.Symbol] = set()
    ruv_variance_params: dict[str, str] = {}
    fixed_unit_ruv_params: set[str] = set()
    if hasattr(model, "random_variables") and model.random_variables.epsilons:
        for dist in model.random_variables.epsilons:
            if isinstance(dist, NormalDistribution):
                eps_name = dist.names[0]
                ruv_syms.add(sympy.Symbol(eps_name))
                var_expr = dist.variance._sympy_() if hasattr(dist.variance, "_sympy_") else dist.variance
                if hasattr(var_expr, "name") and var_expr.name in model.parameters:
                    vp = model.parameters[var_expr.name]
                    if vp.fix and float(vp.init) == 1.0:
                        fixed_unit_ruv_params.add(vp.name)
                    else:
                        ruv_variance_params[eps_name] = vp.name

    # 2. Identify statements: before_odes (individual parameters), ode_system, after_odes (outputs/helpers)
    indiv_params: list[IndividualParameterIR] = []
    cs_statement = getattr(model.statements, "ode_system", None)
    dependent_names = {str(symbol) for symbol in model.dependent_variables}
    output_names = {"Y", "IPRED", "PRED"} | dependent_names
    output_names |= {f"IPRED_{k}" for k in range(2, len(dependent_names) + 1)}

    if cs_statement is not None:
        before_ode_statements = list(model.statements.before_odes)
        after_ode_statements = list(model.statements.after_odes)
    else:
        before_ode_statements = []
        after_ode_statements = []
        for s in model.statements:
            if hasattr(s, "ode_system") or s.__class__.__name__ == "CompartmentalSystem":
                cs_statement = s
            elif hasattr(s, "symbol"):
                if s.symbol.name in output_names:
                    after_ode_statements.append(s)
                else:
                    before_ode_statements.append(s)

    # Fold any zeroed-out `Piecewise((0, Eq(OCC, c_k)), ...)` helpers left behind by `pm.remove_iov`
    # and reconstruct occasion-level (IOV) random-effect blocks when `model.random_variables.iov`
    # is present (issue #172).
    before_ode_statements, _ = strip_zeroed_iov_piecewise(before_ode_statements)
    iov_recon = reconstruct_iov_from_pharmpy(
        model=model,
        before_ode_statements=before_ode_statements,
        mantra_meta=mantra_meta,
        certificate_entries=certificate_entries,
        source_map=source_map,
    )
    if iov_recon is not None:
        re_blocks.append(iov_recon["block"])
        iiv_param_names |= iov_recon["iov_param_names"]
        omega_names.update(iov_recon["omega_names"])
        symbol_types.update(iov_recon["symbol_types"])
        before_ode_statements = iov_recon["before_ode_statements"]

    dependent_assignments: dict[str, Any] = {}
    ipred_assignments: dict[str, Any] = {}
    helper_subs: dict[sympy.Symbol, sympy.Expr] = {}

    for s in after_ode_statements:
        if not hasattr(s, "symbol"):
            continue
        sname = s.symbol.name
        expr_sym = s.expression._sympy_() if hasattr(s.expression, "_sympy_") else s.expression
        if sname in dependent_names or sname == "Y":
            dependent_assignments[sname] = s
        elif sname.startswith("IPRED") and sname in output_names or sname == "PRED":
            ipred_assignments[sname] = s
        else:
            # Helper statement in after_odes (such as PharmPy's IPREDADJ zero-guard)
            cleaned = _replace_zero_guard_piecewise(expr_sym, sympy.Symbol("IPRED"))
            helper_subs[sympy.Symbol(sname)] = cleaned

    for s in before_ode_statements:
        if hasattr(s, "symbol") and hasattr(s, "expression"):
            ip_id = s.symbol.name
            symbol_types[ip_id] = "individual"
            source_map["individual_parameters"][ip_id] = ip_id

    # Add parameters
    parameters: list[ParameterIR] = []
    residual_parameter_ids: set[str] = set()
    residual_param_names: set[str] = set(ruv_variance_params.values())
    for assignment in dependent_assignments.values():
        y_expr = (
            assignment.expression._sympy_()
            if hasattr(assignment.expression, "_sympy_")
            else assignment.expression
        )
        if helper_subs:
            y_expr = y_expr.subs(helper_subs)
        for free_symb in y_expr.free_symbols:
            if free_symb.name in model.parameters and not free_symb.name.startswith(("IPRED", "Y")):
                residual_param_names.add(free_symb.name)

    meta_domains = mantra_meta.get("param_domains", {})
    for p in model.parameters:
        if p.name in iiv_param_names:
            continue
        if p.name in fixed_unit_ruv_params:
            continue
        if p.name.endswith("_VAR") and p.fix and float(p.init) == 1.0:
            continue

        symbol_types[p.name] = "fixed"
        source_map["parameters"][p.name] = p.name
        role = (
            "residual"
            if (p.name in residual_param_names or "SIGMA" in p.name or "sigma" in p.name)
            else "structural"
        )
        if role == "residual":
            residual_parameter_ids.add(p.name)

        lower_val = None
        if p.lower is not None:
            fl = float(p.lower)
            if not math.isinf(fl):
                lower_val = fl
        upper_val = None
        if p.upper is not None:
            fu = float(p.upper)
            if not math.isinf(fu):
                upper_val = fu

        meta_dom = meta_domains.get(p.name, {})
        if lower_val is not None and upper_val is not None:
            domain = "bounded"
        elif lower_val is None and upper_val is not None:
            domain = "less_than"
        elif lower_val is None and upper_val is None:
            if meta_dom.get("domain") == "real":
                domain = "real"
            elif role == "residual":
                domain = "nonnegative"
            elif float(p.init) <= 0.0:
                domain = "real"
            else:
                domain = "positive"
        else:
            # lower_val is not None and upper_val is None
            if lower_val == 0.0:
                if meta_dom.get("domain") == "greater_than" and meta_dom.get("lower") == 0.0:
                    domain = "greater_than"
                elif meta_dom.get("domain") in ("positive", "nonnegative"):
                    domain = meta_dom["domain"]
                    lower_val = None
                else:
                    domain = "nonnegative" if role == "residual" else "positive"
                    lower_val = None
            else:
                domain = "greater_than"

        parameters.append(
            ParameterIR(
                id=p.name,
                value=float(p.init),
                lower=lower_val,
                upper=upper_val,
                fix=bool(p.fix),
                domain=domain,
                role=role,
            )
        )
        if p.fix:
            certificate_entries.append(
                {
                    "construct": f"parameters.{p.name}.fix",
                    "class": "exact",
                    "explanation": "PharmPy Parameter(fix=True) carried forward as a companion held-parameter request (issue #199)",
                }
            )

    # Convert individual parameter assignments in `before_odes`
    time_symbols, time_refusals = _time_symbols(model)
    known_symbols = KnownSymbols(
        {
            **time_symbols,
            **symbol_types,
            **{
                name: {"op": "sigma", "id": name, "form": "scale"}
                for name in residual_parameter_ids
            },
        },
        time_refusals,
    )
    for s in before_ode_statements:
        if hasattr(s, "symbol") and hasattr(s, "expression"):
            ip_id = s.symbol.name
            ast_expr = sympy_to_mantra_ast(s.expression, known_symbols)
            if any(name in time_symbols for name in (str(x) for x in s.expression.free_symbols)):
                certificate_entries.append(
                    {
                        "construct": f"statements.{ip_id}.time",
                        "class": "exact",
                        "explanation": "the dataset's time column and the ODE time read as "
                        "MANTRA's literal event time, in the unit the dataset declares (issue #303)",
                    }
                )
            indiv_params.append(
                IndividualParameterIR(
                    id=ip_id,
                    unit=None,
                    expression=ast_expr,
                )
            )

    # 3. Reconstruct Component directly from `CompartmentalSystem` and `IPRED`
    comp_ir = _reconstruct_component(
        cs_statement,
        ipred_assignments,
        known_symbols,
        omega_names,
        mantra_meta,
        certificate_entries,
    )
    components = [comp_ir]
    source_map["components"][comp_ir.id] = comp_ir.id

    # 4. Reconstruct Endpoints & Residual Likelihoods from `IPRED` and `Y`
    parameters_by_id = {p.id: p for p in parameters}
    converted_ruv_params: set[str] = set()
    meta_endpoints = mantra_meta.get("endpoints", [])
    endpoints: list[EndpointIR] = []

    if len(model.dependent_variables) <= 1:
        y_name = next(iter(dependent_names), "Y")
        meta_ep = meta_endpoints[0] if len(meta_endpoints) == 1 else None
        ep_ir = _reconstruct_single_endpoint(
            y_name,
            1,
            ipred_assignments,
            dependent_assignments,
            helper_subs,
            ruv_syms,
            ruv_variance_params,
            converted_ruv_params,
            parameters_by_id,
            comp_ir,
            meta_ep,
            certificate_entries,
        )
        endpoints.append(ep_ir)
        source_map["endpoints"][ep_ir.id] = ep_ir.id
    else:
        dvids = sorted(model.dependent_variables.items(), key=lambda item: item[1])
        for idx, (symbol, dvid) in enumerate(dvids):
            meta_ep = meta_endpoints[idx] if idx < len(meta_endpoints) else None
            if (
                meta_ep is not None
                and str(symbol) in dependent_assignments
            ):
                ep_ir = _reconstruct_single_endpoint(
                    str(symbol),
                    dvid,
                    ipred_assignments,
                    dependent_assignments,
                    helper_subs,
                    ruv_syms,
                    ruv_variance_params,
                    converted_ruv_params,
                    parameters_by_id,
                    comp_ir,
                    meta_ep,
                    certificate_entries,
                )
                endpoints.append(ep_ir)
                source_map["endpoints"][ep_ir.id] = ep_ir.id
        endpoints = _verified_multi_endpoint_list(
            model, endpoints, mantra_meta, dependent_assignments, parameters, certificate_entries
        )

    # 5. Apply units from `mantra_meta` and caller-supplied `unit_overrides`
    param_units = dict(mantra_meta.get("param_units", {}))
    indiv_units = dict(mantra_meta.get("indiv_units", {}))
    cap_reqs = list(mantra_meta.get("capability_requirements", []))

    for p in parameters:
        if p.id in param_units:
            p.unit = param_units[p.id]
        if unit_overrides:
            if f"parameters.{p.id}" in unit_overrides:
                p.unit = unit_overrides[f"parameters.{p.id}"]
            elif p.id in unit_overrides:
                p.unit = unit_overrides[p.id]

    for ip in indiv_params:
        if ip.id in indiv_units:
            ip.unit = indiv_units[ip.id]
        if unit_overrides:
            if f"individual_parameters.{ip.id}" in unit_overrides:
                ip.unit = unit_overrides[f"individual_parameters.{ip.id}"]
            elif ip.id in unit_overrides:
                ip.unit = unit_overrides[ip.id]

    for ep in endpoints:
        if unit_overrides:
            if f"endpoints.{ep.id}" in unit_overrides:
                ep.unit = unit_overrides[f"endpoints.{ep.id}"]

    mantra_ir = MantraModelIR(
        id=model.name or "reconstructed_model",
        schema_version=target_schema,
        parameters=parameters,
        random_effects=re_blocks,
        individual_parameters=indiv_params,
        components=components,
        endpoints=endpoints,
        capability_requirements=cap_reqs,
        data_bindings=list(mantra_meta.get("data_bindings", [])),
        extensions=dict(mantra_meta.get("extensions", {})),
        unit_definitions=mantra_meta.get("unit_definitions"),
    )

    # PharmPy carries no units, so a model that did not come through `to_pharmpy` (or gained new
    # parameters in PharmPy without `unit_overrides`) has none. Each missing unit is reported as
    # unsupported in the certificate; none is assumed (issue #71).
    missing_units: list[str] = []
    package = dump_mantra_ir(mantra_ir, target_schema=target_schema, missing_units=missing_units)
    for construct in missing_units:
        certificate_entries.append(units.classify(construct, None, None))

    held_request = held_parameter_request_from_ir(mantra_ir)

    certificate: dict[str, Any] = {
        "adapter": "mantra-pharmpy",
        "adapter_version": "0.2.0",
        "accepted": all(
            entry["class"] in ("exact", "equivalent_rewrite")
            or entry["class"] in units.ACCEPTED_UNIT_CLASSES
            for entry in certificate_entries
        ),
        "lossy_approved": False,
        "entries": certificate_entries,
        "source_map": source_map,
        "held_parameter_request": held_request,
    }
    if iov_recon is not None:
        certificate["occasion_binding"] = iov_recon["occasion_binding"]

    return package, certificate


def _likelihood_parameter_names(likelihood: LikelihoodIR) -> set[str]:
    """The residual parameter ids a likelihood references (`sigma`, `sigma_add`, `sigma_prop`, ...)."""
    return {
        value
        for key, value in likelihood.properties.items()
        if key.startswith("sigma") and isinstance(value, str)
    }


def _verified_multi_endpoint_list(
    model: Model,
    endpoints: list[EndpointIR],
    mantra_meta: dict[str, Any],
    dependent_assignments: dict[str, Any],
    parameters: list[ParameterIR],
    certificate_entries: list[dict[str, str]],
) -> list[EndpointIR]:
    """Endpoints of a multi-DV PharmPy model, checked against the model itself."""

    def unsupported(explanation: str) -> ValueError:
        certificate_entries.append(
            {"construct": "endpoints.dvid", "class": "unsupported", "explanation": explanation}
        )
        return ValueError(explanation)

    dvids = sorted(model.dependent_variables.items(), key=lambda item: item[1])
    if "endpoints" not in mantra_meta:
        raise unsupported(
            f"PharmPy model declares {len(dvids)} dependent variables but carries no MANTRA "
            "endpoint metadata; a multi-DV model is not read as a single endpoint"
        )
    meta_endpoints = mantra_meta["endpoints"]
    if len(meta_endpoints) != len(dvids):
        raise unsupported(
            f"MANTRA metadata declares {len(meta_endpoints)} endpoints for {len(dvids)} dependent variables"
        )
    if [dvid for _, dvid in dvids] != list(range(1, len(dvids) + 1)):
        raise unsupported(f"dependent-variable DVIDs {[d for _, d in dvids]} are not 1..{len(dvids)}")

    # Build the metadata-declared endpoints so we can verify them against what the statements use.
    declared_endpoints = [
        EndpointIR(
            id=e["id"],
            component=e["component"],
            prediction=e["prediction"],
            likelihood=LikelihoodIR(
                kind=e["likelihood"]["kind"],
                properties={k: v for k, v in e["likelihood"].items() if k != "kind"},
            ),
            unit=e.get("unit"),
        )
        for e in meta_endpoints
    ]

    residual_owner: dict[str, str] = {}
    for endpoint in declared_endpoints:
        for name in _likelihood_parameter_names(endpoint.likelihood):
            if name in residual_owner:
                raise unsupported(
                    f"residual parameter {name} is shared by endpoints {residual_owner[name]} and {endpoint.id}"
                )
            residual_owner[name] = endpoint.id
    parameter_ids = {p.id for p in parameters}
    for (symbol, dvid), endpoint in zip(dvids, declared_endpoints):
        assignment = dependent_assignments.get(str(symbol))
        if assignment is None:
            raise unsupported(f"dependent variable {symbol} (DVID {dvid}) has no assignment")
        expression = assignment.expression
        expression = expression._sympy_() if hasattr(expression, "_sympy_") else expression
        referenced = {free.name for free in expression.free_symbols} & set(residual_owner)
        declared = _likelihood_parameter_names(endpoint.likelihood)
        if not declared <= parameter_ids:
            raise unsupported(
                f"endpoint {endpoint.id} references residual parameters {sorted(declared - parameter_ids)} "
                "that are not model parameters"
            )
        if referenced != declared:
            raise unsupported(
                f"dependent variable {symbol} (DVID {dvid}) uses residual parameters "
                f"{sorted(referenced)} but endpoint {endpoint.id} declares {sorted(declared)}"
            )
        certificate_entries.append(
            {
                "construct": f"endpoint.{endpoint.id}.dvid",
                "class": "exact",
                "explanation": f"{symbol} (DVID {dvid}) verified against endpoint {endpoint.id}'s residual parameters",
            }
        )
    return endpoints
