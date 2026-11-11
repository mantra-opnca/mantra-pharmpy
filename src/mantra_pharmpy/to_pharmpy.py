"""Translation from MANTRA model IR to PharmPy Model AST.
"""

from __future__ import annotations

from typing import Any
import sympy

import pharmpy.model as pmm
from pharmpy.basic import Expr
from pharmpy.model import (
    Assignment,
    Bolus,
    ColumnInfo,
    Compartment,
    CompartmentalSystem,
    CompartmentalSystemBuilder,
    DataInfo,
    DataVariable,
    Infusion,
    JointNormalDistribution,
    Model,
    NormalDistribution,
    Parameter,
    Parameters,
    RandomVariables,
    Statements,
    output,
    to_compartmental_system,
)

from .expr import mantra_ast_to_sympy
from . import units
from .iov import export_iov_block
from .ir import MantraModelIR, load_mantra_ir, smallest_pivot_share

# The smallest share of its own variance a pivot of a declared covariance factor may have for the
# block to be exported (issue #278). PharmPy holds a covariance by its cells, and a factor
# recovered from the cells of `L L^T` has lost a pivot to about machine epsilon over that share:
# at this floor the pivot comes back good to about `2e-8` of itself, and below it the export is
# refused as lossy rather than handed over as a different matrix.
FACTOR_PIVOT_SHARE_FLOOR = 1e-8


def _is_log_normal_expr(expr_node: dict[str, Any]) -> bool:
    """Check if individual parameter expression is theta * exp(eta)."""
    if expr_node.get("op") != "multiply":
        return False
    args = expr_node.get("args", [])
    if len(args) != 2:
        return False
    fixed, expo = args
    return (
        fixed.get("op") == "fixed"
        and expo.get("op") == "exp"
        and expo.get("arg", {}).get("op") == "random_effect"
    )


def to_pharmpy(
    model_or_package: dict[str, Any] | MantraModelIR,
    held_request: dict[str, Any] | None = None,
    events: dict[str, Any] | None = None,
    data_binding: dict[str, Any] | None = None,
    occasion_levels: list[str | int] | None = None,
    allow_lossy_iov: bool = False,
) -> tuple[Model, dict[str, Any]]:
    """Convert a MANTRA model package or MantraModelIR into a PharmPy Model object.

    `held_request` is an optional companion `mantra.held-parameter-request/v1alpha1` document
    (issue #199), applied only when `model_or_package` is a raw package (a caller supplying an
    already-built `MantraModelIR` is responsible for its own `ParameterIR.fix` values) — see
    `load_mantra_ir`'s own doc comment for why this can't instead be a field on the package itself.

    For models with an occasion-level (`RandomEffectLevel::Occasion`) block (issue #172),
    `events` (`mantra.events/v1alpha5`), `data_binding` (`mantra.data-binding/v1alpha2`), or
    `occasion_levels` supplies the dataset occasion category levels needed for PharmPy's
    `Piecewise` IOV AST; `allow_lossy_iov=True` opts into lowering non-column occasion rules
    (dose triggers, `series_occurrence`, pre-boundary policies, revisited `independent` series)
    against `events` into a synthesized `OCC = 1..K_max` column (`class: "lossy"`,
    `lossy_approved: True`).

    Returns:
        (pharmpy_model, translation_certificate)
    """
    if isinstance(model_or_package, MantraModelIR):
        ir = model_or_package
    else:
        ir = load_mantra_ir(model_or_package, held_request=held_request)

    source_map: dict[str, Any] = {
        "parameters": {},
        "random_effects": {},
        "individual_parameters": {},
        "components": {},
        "endpoints": {},
    }
    certificate_entries: list[dict[str, str]] = []

    # 1. Structural and Residual Parameters
    param_objects: list[Parameter] = []
    symbol_types: dict[str, str] = {}
    # `(block, row, col) -> PharmPy covariance parameter` for every cell of every exported IIV block,
    # `None` for a structural zero; resolves `omega` leaves in expressions (issue #97).
    omega_names: dict[tuple[str, str, str], str | None] = {}

    for p in ir.parameters:
        symbol_types[p.id] = "fixed"
        source_map["parameters"][p.id] = p.id
        lower = p.lower
        upper = p.upper
        if p.domain == "positive":
            lower = 0.0 if lower is None else lower
        elif p.domain == "nonnegative":
            lower = 0.0 if lower is None else lower

        param_objects.append(
            Parameter(
                name=p.id,
                init=p.value,
                lower=lower,
                upper=upper,
                fix=p.fix,
            )
        )
        if p.fix:
            # Issue #199: an honest certificate entry, replacing the previous silent omission —
            # `p.fix` reaching here (from the package's companion held-request document, applied
            # by `load_mantra_ir`) is exactly representable as PharmPy's own `Parameter(fix=True)`.
            certificate_entries.append(
                {
                    "construct": f"parameters.{p.id}.fix",
                    "class": "exact",
                    "explanation": "held parameter (issue #199) mapped to PharmPy Parameter(fix=True)",
                }
            )

    # 2. Random Effects (IIV and IOV)
    rv_distributions = []
    iov_export: dict[str, Any] | None = None
    ext_occasion_binding = (
        ir.extensions.get("occasion_binding") if isinstance(ir.extensions, dict) else None
    )
    for re_block in ir.random_effects:
        if re_block.level not in (None, "subject"):
            if (
                iov_export is not None
                and isinstance(re_block.level, dict)
                and "occasion" in re_block.level
            ):
                certificate_entries.append(
                    {
                        "construct": f"random_effects.{re_block.id}.level.occasion",
                        "class": "unsupported",
                        "explanation": "at most one occasion-level random-effect block is supported",
                    }
                )
                raise ValueError("at most one occasion-level random-effect block is supported")
            iov_export = export_iov_block(
                re_block=re_block,
                individual_parameters=ir.individual_parameters,
                events=events,
                data_binding=data_binding,
                occasion_levels=occasion_levels,
                allow_lossy_iov=allow_lossy_iov,
                mantra_meta_iov=ext_occasion_binding,
                certificate_entries=certificate_entries,
            )
            param_objects.extend(iov_export["parameters"])
            rv_distributions.extend(iov_export["rv_distributions"])
            omega_names.update(iov_export["omega_names"])
            for eff in re_block.effects:
                symbol_types[eff] = "random_effect"
                source_map["random_effects"][eff] = eff
            continue
        effects = re_block.effects
        cov = re_block.covariance
        n_effects = len(effects)
        if re_block.covariance_cholesky is not None:
            # Issue #278: PharmPy holds a covariance by its cells. A factor is exported as its
            # product, which is the same covariance while the cells can still hold every pivot;
            # past that the export would hand over a different (in the limit a singular) matrix,
            # which is a lossy translation and stops here.
            share = smallest_pivot_share(re_block.covariance_cholesky)
            if share < FACTOR_PIVOT_SHARE_FLOOR:
                certificate_entries.append(
                    {
                        "construct": f"random_effects.{re_block.id}.covariance_cholesky",
                        "class": "unsupported",
                        "explanation": (
                            "the covariance is declared by a Cholesky factor with a pivot that is "
                            f"{share:.3g} of its variance; PharmPy holds a covariance by its cells, "
                            "which cannot represent that pivot "
                            f"(below {FACTOR_PIVOT_SHARE_FLOOR:g} of its variance)"
                        ),
                    }
                )
                raise ValueError(
                    f"unsupported covariance factor for block {re_block.id}: a pivot is {share:.3g} "
                    "of its variance, which the covariance cells PharmPy holds cannot represent"
                )
            certificate_entries.append(
                {
                    "construct": f"random_effects.{re_block.id}.covariance_cholesky",
                    "class": "equivalent_rewrite",
                    "explanation": (
                        "covariance declared by its Cholesky factor exported as the cells of its "
                        f"product (smallest pivot {share:.3g} of its variance); a package rebuilt "
                        "from the PharmPy model declares the matrix"
                    ),
                }
            )
        for eff in effects:
            symbol_types[eff] = "random_effect"
            source_map["random_effects"][eff] = eff

        # The distributions follow the block's declared structure (issue #34): one per group, a
        # Normal for a singleton and a JointNormal otherwise, so a cross-group covariance is a
        # structural zero in the PharmPy model exactly as it is in MANTRA. A block that declares
        # no structure has every covariance estimated, including any that are zero now, so it is
        # one JointNormal whatever its numbers are.
        groups = re_block.structure if re_block.structure is not None else [effects]
        if re_block.structure is not None:
            certificate_entries.append(
                {
                    "construct": f"random_effects.{re_block.id}.structure",
                    "class": "exact",
                    "explanation": (
                        "block-diagonal structure mapped to one distribution per group (Normal for "
                        "a singleton, JointNormalDistribution otherwise); cross-group covariances "
                        "are structural zeros in both"
                    ),
                }
            )
        elif n_effects > 1:
            certificate_entries.append(
                {
                    "construct": f"random_effects.{re_block.id}.dense",
                    "class": "equivalent_rewrite",
                    "explanation": (
                        "IIV block with no declared structure mapped to JointNormalDistribution with "
                        "a parameter for every covariance; a covariance declared zero is an initial "
                        "value, estimated in MANTRA and in the PharmPy model alike"
                    ),
                }
            )
        else:
            certificate_entries.append(
                {
                    "construct": f"random_effects.{re_block.id}.diagonal",
                    "class": "exact",
                    "explanation": "single IIV effect mapped to a Normal random variable",
                }
            )
        position = {eff: i for i, eff in enumerate(effects)}
        fixed = {frozenset(pair) for pair in re_block.fixed_covariances}
        if fixed:
            certificate_entries.append(
                {
                    "construct": f"random_effects.{re_block.id}.fix",
                    "class": "exact",
                    "explanation": (
                        "held covariance cells (issues #199, #209) mapped to PharmPy "
                        "Parameter(fix=True) on each cell's own covariance parameter"
                    ),
                }
            )
        group_of = {eff: g for g, group in enumerate(groups) for eff in group}
        for eff in effects:
            for other in effects:
                if group_of[eff] != group_of[other]:
                    omega_names[(re_block.id, eff, other)] = None
        for group in groups:
            if len(group) == 1:
                eff = group[0]
                omega_name = f"OMEGA_{eff}"
                omega_names[(re_block.id, eff, eff)] = omega_name
                param_objects.append(
                    Parameter(
                        name=omega_name,
                        init=cov[position[eff]][position[eff]],
                        lower=0.0,
                        fix=frozenset((eff,)) in fixed,
                    )
                )
                rv_distributions.append(
                    NormalDistribution.create(eff, "iiv", 0, sympy.Symbol(omega_name))
                )
                continue
            var_matrix_rows = []
            for i, first in enumerate(group):
                row_symbs = []
                for j, second in enumerate(group):
                    a, b = position[first], position[second]
                    if i == j:
                        p_name = f"OMEGA_{first}"
                        param_objects.append(
                            Parameter(name=p_name, init=cov[a][a], lower=0.0, fix=frozenset((first,)) in fixed)
                        )
                    elif i < j:
                        p_name = f"OMEGA_{first}_{second}"
                        param_objects.append(
                            Parameter(name=p_name, init=cov[a][b], fix=frozenset((first, second)) in fixed)
                        )
                    else:
                        p_name = f"OMEGA_{second}_{first}"
                    omega_names[(re_block.id, first, second)] = p_name
                    row_symbs.append(sympy.Symbol(p_name))
                var_matrix_rows.append(row_symbs)
            rv_distributions.append(
                JointNormalDistribution.create(
                    list(group), "iiv", [0] * len(group), sympy.Matrix(var_matrix_rows)
                )
            )

    # 3. Individual Parameters
    statements_list = []
    iov_subs: dict[sympy.Symbol, sympy.Symbol] = {}
    if iov_export is not None:
        statements_list.extend(iov_export["before_ode_statements"])
        iov_subs = {
            sympy.Symbol(eff): sympy.Symbol(helper)
            for eff, helper in iov_export["effect_helper_symbols"].items()
        }
    for ip in ir.individual_parameters:
        symbol_types[ip.id] = "individual"
        source_map["individual_parameters"][ip.id] = ip.id
        is_log_normal = _is_log_normal_expr(ip.expression)
        certificate_entries.append(
            {
                "construct": f"individual_parameter.{ip.id}",
                "class": "exact" if is_log_normal else "equivalent_rewrite",
                "explanation": "lognormal individual parameter expression"
                if is_log_normal
                else "general expression mapped to statement assignment",
            }
        )
        s_expr = mantra_ast_to_sympy(ip.expression, omega_names)
        if iov_subs:
            s_expr = s_expr.subs(iov_subs)
        statements_list.append(Assignment.create(sympy.Symbol(ip.id), s_expr))

    # 4. Structural Components
    if len(ir.components) != 1:
        certificate_entries.append(
            {
                "construct": "components",
                "class": "unsupported",
                "explanation": f"multi-component models with {len(ir.components)} components not supported",
            }
        )
        raise ValueError(f"unsupported multi-component count: {len(ir.components)}")

    comp = ir.components[0]
    if comp.properties.get("initial_state"):
        # Issue #105: the PharmPy translation starts every compartment at zero, so exporting a model
        # with a declared baseline would silently change its predictions (lossy translation).
        certificate_entries.append(
            {
                "construct": "components.initial_state",
                "class": "unsupported",
                "explanation": "declared initial compartment amounts have no PharmPy translation",
            }
        )
        raise ValueError(
            f"unsupported component initial_state on {comp.id}: baseline amounts would be dropped"
        )
    source_map["components"][comp.id] = comp.id
    cs_obj = None
    has_infusion_dose = False

    if comp.properties.get("dose_values"):
        certificate_entries.append(
            {
                "construct": "components.dose_values",
                "class": "unsupported",
                "explanation": "component dose_values (lag, bioavailability, duration, rate) are not translated to PharmPy",
            }
        )
        raise ValueError(f"unsupported component dose_values on {comp.id}")
    if comp.properties.get("outputs"):
        certificate_entries.append(
            {
                "construct": "components.outputs",
                "class": "unsupported",
                "explanation": "component output ports are not translated to PharmPy",
            }
        )
        raise ValueError(f"unsupported component outputs on {comp.id}")

    if comp.kind == "one_compartment_linear":
        if "routes" in comp.properties:
            # Issue #259: a route set accepts every declared route per dose event. PharmPy fixes the
            # dose type in the model, so any translation would either drop a declared route or invent
            # a dose type the event stream never chose (lossy), and could not round-trip the hash.
            certificate_entries.append(
                {
                    "construct": "components.routes",
                    "class": "unsupported",
                    "explanation": "a dose-route set has no PharmPy translation; declare a "
                    "single-route model to export",
                }
            )
            raise ValueError(
                f"unsupported dose-route set on {comp.id}: PharmPy fixes the dose type in the model"
            )
        if "administration" not in comp.properties:
            certificate_entries.append(
                {
                    "construct": "route.undeclared",
                    "class": "unsupported",
                    "explanation": "one_compartment_linear declares no administration route",
                }
            )
            raise ValueError(f"{comp.id} declares no administration route; refusing to assume iv_bolus")
        route = comp.properties["administration"]
        cl_symb = sympy.Symbol(comp.properties.get("clearance", "CL"))
        v_symb = sympy.Symbol(comp.properties.get("volume", "V"))
        ka_symb = sympy.Symbol(comp.properties.get("absorption_rate", "Ka"))

        cb = CompartmentalSystemBuilder()
        if route == "extravascular_first_order":
            depot = Compartment.create("DEPOT", doses=[Bolus.create("AMT", admid=1)])
            central = Compartment.create("CENTRAL")
            cb.add_compartment(depot)
            cb.add_compartment(central)
            cb.add_flow(depot, central, ka_symb)
            cb.add_flow(central, output, cl_symb / v_symb)
            certificate_entries.append(
                {
                    "construct": "route.extravascular_first_order",
                    "class": "exact",
                    "explanation": "one-compartment first-order extravascular absorption",
                }
            )
        elif route == "infusion":
            has_infusion_dose = True
            central = Compartment.create("CENTRAL", doses=[Infusion.create("AMT", admid=1, rate="RATE")])
            cb.add_compartment(central)
            cb.add_flow(central, output, cl_symb / v_symb)
            certificate_entries.append(
                {
                    "construct": "route.infusion",
                    "class": "exact",
                    "explanation": "one-compartment IV infusion",
                }
            )
        elif route == "iv_bolus":
            central = Compartment.create("CENTRAL", doses=[Bolus.create("AMT", admid=1)])
            cb.add_compartment(central)
            cb.add_flow(central, output, cl_symb / v_symb)
            certificate_entries.append(
                {
                    "construct": "route.iv_bolus",
                    "class": "exact",
                    "explanation": "one-compartment IV bolus",
                }
            )
        else:
            certificate_entries.append(
                {
                    "construct": f"route.{route}",
                    "class": "unsupported",
                    "explanation": f"unsupported administration route: {route}",
                }
            )
            raise ValueError(f"unsupported administration route: {route}")

        cs_obj = CompartmentalSystem(cb)
        statements_list.append(cs_obj)
        certificate_entries.append(
            {
                "construct": "component.one_compartment_linear",
                "class": "exact",
                "explanation": "one-compartment linear PK structure",
            }
        )

    elif comp.kind == "mammillary_linear":
        cl_symb = sympy.Symbol(comp.properties.get("central_clearance", "CL"))
        v_symb = sympy.Symbol(comp.properties.get("central_volume", "V"))
        peripherals = comp.properties.get("peripherals", [])
        dosing = comp.properties.get("dosing", {"mode": "direct", "route": "iv_bolus"})
        mode = dosing.get("mode")
        depots = dosing.get("depots", []) if mode == "depot" else []

        if mode == "routes":
            # Issue #259: a route set accepts each declared route per dose event; PharmPy fixes the
            # dose type in the model, so any translation is lossy (and would not round-trip).
            certificate_entries.append(
                {
                    "construct": "dosing.routes",
                    "class": "unsupported",
                    "explanation": "a mammillary_linear dose-route set has no PharmPy translation",
                }
            )
            raise ValueError("unsupported mammillary_linear dosing mode: routes")

        if mode == "absorption":
            certificate_entries.append(
                {
                    "construct": "dosing.absorption",
                    "class": "unsupported",
                    "explanation": "mammillary_linear absorption-submodel dosing (k0ka, "
                    "zero_order, parallel, ...) has no equivalent PharmPy compartmental route",
                }
            )
            raise ValueError("unsupported mammillary_linear dosing mode: absorption")

        if mode == "complex":
            # Issue #171: one dose split between depots and a closed-form absorption submodel.
            certificate_entries.append(
                {
                    "construct": "dosing.complex",
                    "class": "unsupported",
                    "explanation": "a mammillary_linear complex administration (depots and an "
                    "absorption submodel sharing each dose) has no PharmPy translation",
                }
            )
            raise ValueError("unsupported mammillary_linear dosing mode: complex")

        if mode not in ("direct", "depot"):
            # A mode this adapter does not know is refused, never read as an undosed central.
            certificate_entries.append(
                {
                    "construct": f"dosing.{mode}",
                    "class": "unsupported",
                    "explanation": f"mammillary_linear dosing mode {mode!r} is not translated",
                }
            )
            raise ValueError(f"unsupported mammillary_linear dosing mode: {mode}")

        for idx, d in enumerate(depots, start=1):
            unknown = sorted(set(d) - {"rate_constant", "dosing", "dose_fraction"})
            if unknown:
                # Issue #171: a depot `release` (a zero-order entry after a lag) has no PharmPy
                # depot form; any other key this adapter does not read is refused too.
                certificate_entries.append(
                    {
                        "construct": f"depot.{unknown[0]}",
                        "class": "unsupported",
                        "explanation": f"depot {idx} declares {', '.join(unknown)}, which has no "
                        "PharmPy translation",
                    }
                )
                raise ValueError(f"unsupported mammillary_linear depot field: {unknown[0]}")
            if d.get("dosing", "bolus") not in (None, "bolus"):
                certificate_entries.append(
                    {
                        "construct": "depot.dosing",
                        "class": "unsupported",
                        "explanation": f"depot {idx} declares dosing={d.get('dosing')!r}, which is not translated",
                    }
                )
                raise ValueError(f"unsupported mammillary_linear depot dosing: {d.get('dosing')}")
            if d.get("dose_fraction") not in (None, 1.0):
                certificate_entries.append(
                    {
                        "construct": "depot.dose_fraction",
                        "class": "unsupported",
                        "explanation": f"depot {idx} declares dose_fraction={d.get('dose_fraction')!r}, which is not translated",
                    }
                )
                raise ValueError(
                    f"unsupported mammillary_linear depot dose_fraction: {d.get('dose_fraction')}"
                )

        if mode == "direct":
            direct_route = dosing.get("route", "iv_bolus")
            if direct_route not in ("iv_bolus", "infusion"):
                certificate_entries.append(
                    {
                        "construct": f"dosing.route.{direct_route}",
                        "class": "unsupported",
                        "explanation": f"mammillary_linear direct route {direct_route!r} is not translated",
                    }
                )
                raise ValueError(f"unsupported mammillary_linear direct route: {direct_route}")

        cb = CompartmentalSystemBuilder()

        # Handle depots
        if mode == "depot":
            for idx, d in enumerate(depots, start=1):
                d_id = f"DEPOT{idx}"
                depot_comp = Compartment.create(d_id, doses=[Bolus.create("AMT", admid=idx)])
                cb.add_compartment(depot_comp)

        # Central compartment
        if mode == "direct" and dosing.get("route") == "infusion":
            has_infusion_dose = True
            central = Compartment.create("CENTRAL", doses=[Infusion.create("AMT", admid=1, rate="RATE")])
        elif mode == "direct":
            central = Compartment.create("CENTRAL", doses=[Bolus.create("AMT", admid=1)])
        else:
            central = Compartment.create("CENTRAL")

        cb.add_compartment(central)

        # Connect depots to central
        if mode == "depot":
            for idx, d in enumerate(depots, start=1):
                depot_node = cb.find_compartment(f"DEPOT{idx}")
                ka_d = sympy.Symbol(d.get("rate_constant", "Ka"))
                cb.add_flow(depot_node, central, ka_d)

        # Elimination from central
        cb.add_flow(central, output, cl_symb / v_symb)

        # Peripherals
        for idx, p in enumerate(peripherals, start=1):
            p_name = f"PERIPHERAL{idx}"
            p_comp = Compartment.create(p_name)
            cb.add_compartment(p_comp)
            q_symb = sympy.Symbol(p.get("clearance", f"Q{idx}"))
            vp_symb = sympy.Symbol(p.get("volume", f"V{idx+1}"))
            cb.add_flow(central, p_comp, q_symb / v_symb)
            cb.add_flow(p_comp, central, q_symb / vp_symb)

        cs_obj = CompartmentalSystem(cb)
        statements_list.append(cs_obj)
        certificate_entries.append(
            {
                "construct": "component.mammillary_linear",
                "class": "exact",
                "explanation": f"mammillary linear PK structure with {len(peripherals)} peripheral compartments",
            }
        )

    elif comp.kind == "one_compartment_michaelis_menten":
        if "routes" in comp.properties:
            certificate_entries.append(
                {
                    "construct": "components.routes",
                    "class": "unsupported",
                    "explanation": "a dose-route set has no PharmPy translation",
                }
            )
            raise ValueError(f"unsupported dose-route set on {comp.id}")
        route = comp.properties.get("administration", "iv_bolus")
        if route not in ("iv_bolus", "infusion"):
            certificate_entries.append(
                {
                    "construct": f"route.{route}",
                    "class": "unsupported",
                    "explanation": f"unsupported administration route on {comp.kind}: {route}",
                }
            )
            raise ValueError(f"unsupported administration route on {comp.kind}: {route}")
        vmax_symb = sympy.Symbol(comp.properties.get("vmax", "VMAX"))
        km_symb = sympy.Symbol(comp.properties.get("km", "KM"))
        v_symb = sympy.Symbol(comp.properties.get("volume", "V"))

        cb = CompartmentalSystemBuilder()
        if route == "infusion":
            has_infusion_dose = True
            central = Compartment.create("CENTRAL", doses=[Infusion.create("AMT", admid=1, rate="RATE")])
        else:
            central = Compartment.create("CENTRAL", doses=[Bolus.create("AMT", admid=1)])
        cb.add_compartment(central)
        c_amount = central.amount
        mm_rate = vmax_symb / (km_symb * v_symb + c_amount)
        cb.add_flow(central, output, mm_rate)

        cs_obj = CompartmentalSystem(cb)
        statements_list.append(cs_obj)
        certificate_entries.append(
            {
                "construct": "component.one_compartment_michaelis_menten",
                "class": "exact",
                "explanation": "one-compartment Michaelis-Menten elimination PK structure",
            }
        )

    elif comp.kind == "one_compartment_zero_order_elimination":
        if "routes" in comp.properties:
            certificate_entries.append(
                {
                    "construct": "components.routes",
                    "class": "unsupported",
                    "explanation": "a dose-route set has no PharmPy translation",
                }
            )
            raise ValueError(f"unsupported dose-route set on {comp.id}")
        route = comp.properties.get("administration", "iv_bolus")
        if route not in ("iv_bolus", "infusion"):
            certificate_entries.append(
                {
                    "construct": f"route.{route}",
                    "class": "unsupported",
                    "explanation": f"unsupported administration route on {comp.kind}: {route}",
                }
            )
            raise ValueError(f"unsupported administration route on {comp.kind}: {route}")
        k0_symb = sympy.Symbol(comp.properties.get("rate", "K0"))
        v_symb = sympy.Symbol(comp.properties.get("volume", "V"))

        cb = CompartmentalSystemBuilder()
        if route == "infusion":
            has_infusion_dose = True
            central = Compartment.create("CENTRAL", doses=[Infusion.create("AMT", admid=1, rate="RATE")])
        else:
            central = Compartment.create("CENTRAL", doses=[Bolus.create("AMT", admid=1)])
        cb.add_compartment(central)
        c_amount = central.amount
        # Zero order elimination flow: rate k0 / amount
        cb.add_flow(central, output, k0_symb / c_amount)

        cs_obj = CompartmentalSystem(cb)
        statements_list.append(cs_obj)
        certificate_entries.append(
            {
                "construct": "component.one_compartment_zero_order_elimination",
                "class": "exact",
                "explanation": "one-compartment zero-order elimination PK structure",
            }
        )

    elif comp.kind == "generic_ode":
        # Arbitrary ODE component
        compartments = comp.properties.get("compartments", [])
        derivatives = comp.properties.get("derivatives", [])
        dosing = comp.properties.get("dosing")
        dosing_mode = dosing.get("mode") if isinstance(dosing, dict) else None
        if dosing_mode != "direct":
            if dosing_mode == "transit":
                explanation = "generic_ode transit dosing has no PharmPy CompartmentalSystem equivalent"
            else:
                explanation = f"generic_ode dosing mode {dosing_mode!r} is missing or not supported"
            certificate_entries.append(
                {
                    "construct": "component.generic_ode",
                    "class": "unsupported",
                    "explanation": explanation,
                }
            )
            raise ValueError(f"unsupported generic_ode dosing: {explanation}")
        dose_compartment = dosing["dose_compartment"]

        t = sympy.Symbol("t")
        names = {}
        eqs = []
        for c_name, deriv_ast in zip(compartments, derivatives):
            state_func = sympy.Function(f"A_{c_name}")(t)
            names[Expr(state_func)] = c_name
            rhs_sym = mantra_ast_to_sympy(deriv_ast, omega_names)
            if iov_subs:
                rhs_sym = rhs_sym.subs(iov_subs)
            rhs_mapped = rhs_sym.subs({sympy.Symbol(c): sympy.Function(f"A_{c}")(t) for c in compartments})
            eq = sympy.Eq(sympy.Derivative(state_func, t), rhs_mapped)
            eqs.append(eq)

        if eqs:
            cs_obj = to_compartmental_system(names, eqs)
            # `to_compartmental_system` builds the flows from the equations but declares no dose.
            # Without one, every consumer that integrates the system (including the cross-runtime
            # fingerprint) has to guess which compartment receives it — and guessed the first
            # equation's, which is the wrong compartment for a parent -> metabolite chain.
            dose_builder = CompartmentalSystemBuilder(cs_obj)
            dose_node = dose_builder.find_compartment(dose_compartment)
            if dose_node is None:
                certificate_entries.append(
                    {
                        "construct": "component.generic_ode",
                        "class": "unsupported",
                        "explanation": f"dose_compartment '{dose_compartment}' is not a compartment",
                    }
                )
                raise ValueError(f"generic_ode dose_compartment {dose_compartment} not found")
            dose_builder.set_dose(dose_node, Bolus.create("AMT", admid=1))
            cs_obj = CompartmentalSystem(dose_builder)
        else:
            cb = CompartmentalSystemBuilder()
            for c_name in compartments:
                if c_name == dose_compartment:
                    c_node = Compartment.create(c_name, doses=[Bolus.create("AMT", admid=1)])
                else:
                    c_node = Compartment.create(c_name)
                cb.add_compartment(c_node)
            cs_obj = CompartmentalSystem(cb)

        statements_list.append(cs_obj)
        certificate_entries.append(
            {
                "construct": "component.generic_ode",
                "class": "exact",
                "explanation": f"generic ODE component with {len(compartments)} compartments",
            }
        )

    else:
        certificate_entries.append(
            {
                "construct": f"component.{comp.kind}",
                "class": "unsupported",
                "explanation": f"component kind '{comp.kind}' not supported in PharmPy adapter",
            }
        )
        raise ValueError(f"unsupported component kind: {comp.kind}")

    # 5. Endpoints & Residual Likelihoods
    # Each endpoint becomes its own dependent variable (`Y`, `Y_2`, ...) with its own prediction
    # (`IPRED`, `IPRED_2`, ...) and epsilons, mapped to a DVID (issue #46). The first endpoint keeps
    # the unsuffixed names, so a single-endpoint export is unchanged.
    if not ir.endpoints:
        raise ValueError("unsupported endpoint count: 0")
    multi_endpoint = len(ir.endpoints) > 1
    dependent_variables: dict[str, int] = {}

    for endpoint_index, ep in enumerate(ir.endpoints):
        suffix = "" if endpoint_index == 0 else f"_{endpoint_index + 1}"
        y_name = f"Y{suffix}"
        ipred_name = f"IPRED{suffix}"
        eps_add_name = f"EPS_ADD{suffix}"
        eps_prop_name = f"EPS_PROP{suffix}"
        eps_name = f"EPS{suffix}"
        # A multi-endpoint certificate names the endpoint, so each residual entry is attributable.
        entry_prefix = f"endpoint.{ep.id}." if multi_endpoint else ""
        dependent_variables[y_name] = endpoint_index + 1

        source_map["endpoints"][ep.id] = ep.id
        lh = ep.likelihood

        # Prediction expression: concentration vs compartment amount
        if ep.prediction == "central_concentration":
            is_amount_pred = False
            target_comp_name = "CENTRAL"
        elif ep.prediction == "central_amount":
            is_amount_pred = True
            target_comp_name = "CENTRAL"
        elif (
            isinstance(ep.prediction, dict)
            and set(ep.prediction.keys()) == {"compartment"}
            and isinstance(ep.prediction["compartment"], dict)
            and set(ep.prediction["compartment"].keys()) == {"id"}
        ):
            is_amount_pred = True
            target_comp_name = ep.prediction["compartment"]["id"]
        else:
            certificate_entries.append(
                {
                    "construct": f"endpoint.{ep.id}.prediction",
                    "class": "unsupported",
                    "explanation": f"endpoint prediction {ep.prediction!r} is not supported in PharmPy adapter",
                }
            )
            raise ValueError(f"unsupported endpoint prediction on {ep.id}: {ep.prediction!r}")

        target_node = None
        if cs_obj:
            target_node = (
                cs_obj.find_compartment(target_comp_name)
                or cs_obj.find_compartment(target_comp_name.upper())
                or cs_obj.find_compartment("CENTRAL")
            )
            if multi_endpoint and is_amount_pred and (
                cs_obj.find_compartment(target_comp_name) is None
                and cs_obj.find_compartment(target_comp_name.upper()) is None
            ):
                # The single-endpoint path falls back to CENTRAL; with several endpoints that
                # fallback would read one compartment for two endpoints, so it is an error.
                certificate_entries.append(
                    {
                        "construct": f"endpoint.{ep.id}.prediction",
                        "class": "unsupported",
                        "explanation": f"compartment '{target_comp_name}' is not a compartment of the exported system",
                    }
                )
                raise ValueError(
                    f"endpoint {ep.id} reads unknown compartment {target_comp_name}"
                )

        if is_amount_pred:
            ipred_expr = target_node.amount if target_node else sympy.Symbol(f"A_{target_comp_name}")
        else:
            # Concentration prediction requires dividing by volume
            v_cand = None
            for cand in ("V_i", "V", "VC", "V1_i", "V1", "central_volume"):
                if cand in comp.properties or any(p.id == cand for p in ir.parameters) or any(ip.id == cand for ip in ir.individual_parameters):
                    v_cand = sympy.Symbol(comp.properties.get(cand, cand))
                    break
            if v_cand is None:
                # Check if any parameter has role 'structural' and unit 'L'
                for p in ir.parameters:
                    if units.is_volume(p.unit):
                        v_cand = sympy.Symbol(p.id)
                        break
            if v_cand is None:
                v_cand = sympy.Symbol("V")

            if target_node:
                ipred_expr = target_node.amount / v_cand
            else:
                ipred_expr = sympy.Symbol("A_CENTRAL") / v_cand

        statements_list.append(Assignment.create(sympy.Symbol(ipred_name), ipred_expr))
        ipred = sympy.Symbol(ipred_name)

        # Error models
        if lh.kind == "additive_normal":
            add_param = lh.properties.get("sigma_add", "SIGMA_ADD")
            eps_add_var = f"{add_param}_VAR"
            param_objects.append(Parameter(name=eps_add_var, init=1.0, fix=True))
            rv_distributions.append(
                NormalDistribution.create(eps_add_name, "ruv", 0, sympy.Symbol(eps_add_var))
            )
            y_expr = ipred + sympy.Symbol(add_param) * sympy.Symbol(eps_add_name)
            statements_list.append(Assignment.create(sympy.Symbol(y_name), y_expr))
            certificate_entries.append(
                {
                    "construct": f"{entry_prefix}residual.additive_normal",
                    "class": "exact",
                    "explanation": "additive normal residual error model",
                }
            )

        elif lh.kind == "proportional_normal":
            prop_param = lh.properties.get("sigma_prop", "SIGMA_PROP")
            eps_prop_var = f"{prop_param}_VAR"
            param_objects.append(Parameter(name=eps_prop_var, init=1.0, fix=True))
            rv_distributions.append(
                NormalDistribution.create(eps_prop_name, "ruv", 0, sympy.Symbol(eps_prop_var))
            )
            y_expr = ipred + ipred * sympy.Symbol(prop_param) * sympy.Symbol(eps_prop_name)
            statements_list.append(Assignment.create(sympy.Symbol(y_name), y_expr))
            certificate_entries.append(
                {
                    "construct": f"{entry_prefix}residual.proportional_normal",
                    "class": "exact",
                    "explanation": "proportional normal residual error model",
                }
            )

        elif lh.kind == "combined_normal":
            add_param = lh.properties.get("sigma_add", "SIGMA_ADD")
            prop_param = lh.properties.get("sigma_prop", "SIGMA_PROP")
            eps_add_var = f"{add_param}_VAR"
            eps_prop_var = f"{prop_param}_VAR"
            param_objects.append(Parameter(name=eps_add_var, init=1.0, fix=True))
            param_objects.append(Parameter(name=eps_prop_var, init=1.0, fix=True))
            rv_distributions.append(
                NormalDistribution.create(eps_add_name, "ruv", 0, sympy.Symbol(eps_add_var))
            )
            rv_distributions.append(
                NormalDistribution.create(eps_prop_name, "ruv", 0, sympy.Symbol(eps_prop_var))
            )
            y_expr = (
                ipred
                + ipred * sympy.Symbol(prop_param) * sympy.Symbol(eps_prop_name)
                + sympy.Symbol(add_param) * sympy.Symbol(eps_add_name)
            )
            statements_list.append(Assignment.create(sympy.Symbol(y_name), y_expr))
            certificate_entries.append(
                {
                    "construct": f"{entry_prefix}residual.combined_normal",
                    "class": "exact",
                    "explanation": "combined additive and proportional normal residual error model",
                }
            )

        elif lh.kind == "log_normal":
            sig_param = lh.properties.get("sigma", "SIGMA")
            eps_var = f"{sig_param}_VAR"
            param_objects.append(Parameter(name=eps_var, init=1.0, fix=True))
            rv_distributions.append(
                NormalDistribution.create(eps_name, "ruv", 0, sympy.Symbol(eps_var))
            )
            y_expr = ipred * sympy.exp(sympy.Symbol(sig_param) * sympy.Symbol(eps_name))
            statements_list.append(Assignment.create(sympy.Symbol(y_name), y_expr))
            certificate_entries.append(
                {
                    "construct": f"{entry_prefix}residual.log_normal",
                    "class": "exact",
                    "explanation": "lognormal residual error model",
                }
            )

        else:
            certificate_entries.append(
                {
                    "construct": f"{entry_prefix}residual.{lh.kind}",
                    "class": "unsupported",
                    "explanation": f"residual likelihood kind '{lh.kind}' not supported in PharmPy adapter",
                }
            )
            raise ValueError(f"unsupported likelihood kind: {lh.kind}")

    if multi_endpoint:
        certificate_entries.append(
            {
                "construct": "endpoints.dvid",
                "class": "exact",
                "explanation": (
                    f"{len(ir.endpoints)} endpoints mapped to dependent variables "
                    + ", ".join(
                        f"{ep.id}->{'Y' if k == 0 else f'Y_{k + 1}'} (DVID {k + 1})"
                        for k, ep in enumerate(ir.endpoints)
                    )
                ),
            }
        )

    # 6. Assembling the Model Object
    parameters = Parameters.create(param_objects)
    random_variables = RandomVariables.create(rv_distributions)
    statements = Statements.create(statements_list)

    di_col_dict = {"ID": "id", "TIME": "idv", "AMT": "dose", "DV": "dv"}
    if has_infusion_dose:
        di_col_dict["RATE"] = "rate"
    if multi_endpoint:
        di_col_dict["DVID"] = "dvid"
    di_cols = [
        ColumnInfo.create(key, DataVariable.create(key, type=value))
        for key, value in di_col_dict.items()
    ]
    if iov_export is not None and iov_export["column"] not in di_col_dict:
        di_cols.append(
            ColumnInfo.create(
                iov_export["column"],
                DataVariable.create(
                    iov_export["column"],
                    type="unknown",
                    scale="nominal",
                    properties={"categories": iov_export["categories"]},
                ),
            )
        )
    di = DataInfo.create(di_cols)

    import json
    mantra_meta = {
        "param_units": {p.id: p.unit for p in ir.parameters if p.unit is not None},
        "param_domains": {
            p.id: {"domain": p.domain, "lower": p.lower, "upper": p.upper} for p in ir.parameters
        },
        "indiv_units": {ip.id: ip.unit for ip in ir.individual_parameters if ip.unit is not None},
        "capability_requirements": ir.capability_requirements,
        "data_bindings": ir.data_bindings,
        "extensions": ir.extensions,
        "random_effects": [
            {
                "id": r.id,
                "effects": r.effects,
                "covariance_cholesky": r.covariance_cholesky,
                "covariance_declared": r.covariance_declared,
            }
            for r in ir.random_effects
            if r.level in (None, "subject")
        ],
        **({"iov": iov_export["meta_iov"]} if iov_export is not None else {}),
        "components": [{"kind": c.kind, "id": c.id, "properties": c.properties} for c in ir.components],
        "endpoints": [
            {
                "id": e.id,
                "component": e.component,
                "prediction": e.prediction,
                "likelihood": {"kind": e.likelihood.kind, **e.likelihood.properties},
                **({"unit": e.unit} if e.unit is not None else {}),
            }
            for e in ir.endpoints
        ],
    }
    # PharmPy has no units, so the authored UCUM spellings travel in the metadata above. Each one is
    # certified as preserved verbatim; a construct with no unit is unsupported, never defaulted.
    for ip_kind, items in (
        ("parameters", ir.parameters),
        ("individual_parameters", ir.individual_parameters),
    ):
        for item in items:
            certificate_entries.append(units.classify(f"{ip_kind}.{item.id}", item.unit, item.unit))
    for component in ir.components:
        for state, state_unit in (component.properties.get("state_units") or {}).items():
            symbol = state_unit.get("symbol") if isinstance(state_unit, dict) else state_unit
            certificate_entries.append(
                units.classify(f"components.{component.id}.state.{state}", symbol, symbol)
            )
    for endpoint in ir.endpoints:
        if endpoint.unit is not None:
            certificate_entries.append(
                units.classify(f"endpoints.{endpoint.id}", endpoint.unit, endpoint.unit)
            )
    # Issue #240: the unit definitions the units are read under travel with them.
    if ir.unit_definitions is not None:
        mantra_meta["unit_definitions"] = ir.unit_definitions
        certificate_entries.append(units.certify_definitions(ir.unit_definitions, ir.unit_definitions))
    description_str = "MANTRA-METADATA:" + json.dumps(mantra_meta)

    model = Model.create(
        name=ir.id,
        parameters=parameters,
        random_variables=random_variables,
        statements=statements,
        datainfo=di,
        description=description_str,
        **({"dependent_variables": dependent_variables} if multi_endpoint else {}),
    )

    lossy_approved = bool(iov_export is not None and iov_export.get("lossy_approved"))
    accepted_classes = {"exact", "equivalent_rewrite"} | set(units.ACCEPTED_UNIT_CLASSES)
    if lossy_approved:
        accepted_classes.add("lossy")

    certificate: dict[str, Any] = {
        "adapter": "mantra-pharmpy",
        "adapter_version": "0.2.0",
        "accepted": all(
            entry["class"] in accepted_classes
            for entry in certificate_entries
        ),
        "lossy_approved": lossy_approved,
        "entries": certificate_entries,
        "source_map": source_map,
    }
    if iov_export is not None:
        certificate["occasion_binding"] = iov_export["occasion_binding"]

    return model, certificate
