"""Translation from a PharmPy model object to a MANTRA model package.

The order is fixed: read the whole source into a ledger (`accounting`), match it (`structure`,
`residual`), refuse whatever no target consumed, and check the package against the source it came
from (`verify`). `MANTRA-METADATA` in a model's description supplies ids, units and node order; it
is a hint, and nothing it says is used where the live model object says otherwise.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pharmpy
import sympy
from pharmpy.model import Model

from . import units
from .accounting import Source, read_source, state_reads, to_sympy
from .errors import Refusal, TranslationRefused
from .expr import KnownSymbols, sympy_to_mantra_ast
from .iov import fold_occasion_indicators, reconstruct_iov_from_pharmpy, strip_zeroed_iov_piecewise
from .ir import (
    EndpointIR,
    IndividualParameterIR,
    LikelihoodIR,
    MantraModelIR,
    ParameterIR,
    dump_mantra_ir,
    held_parameter_request_from_ir,
)
from .random_effects import check_covariance_parameters, check_distributions, read_residual_variables, read_subject_effects
from .residual import Residual, match_residual
from .structure import build_structure
from .verify import verify_package
from .version import ADAPTER, ADAPTER_VERSION

METADATA_PREFIX = "MANTRA-METADATA:"
SCOPE = (
    "the scientific model: structure, parameters, random effects, residual laws and units. Data, "
    "estimation, simulation and output requests are outside it and listed under `not_transferred`"
)
COVARIATE_KINDS = ("time_invariant", "time_varying")
IMPUTATIONS = ("step_forward", "step_backward", "smooth")


def read_metadata(model: Model) -> dict[str, Any]:
    description = getattr(model, "description", None) or ""
    if not description.startswith(METADATA_PREFIX):
        return {}
    try:
        meta = json.loads(description[len(METADATA_PREFIX) :])
    except json.JSONDecodeError:
        return {}
    return meta if isinstance(meta, dict) else {}


def _time_symbols(model: Model) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """The model's event-time symbols as MANTRA's literal `time` leaf (issue #303): the dataset's
    independent-variable column (NONMEM's `TIME`) and the ODE system's `t`, in the unit the dataset
    declares for that column. A time read without a declared unit is refused, never assumed."""
    names: list[str] = []
    unit = None
    try:
        column = model.datainfo.idv_column
    except (IndexError, KeyError, ValueError):
        column = None
    if column is not None:
        names.append(column.name)
        unit = column.variable.properties.get("unit")
    ode = model.statements.ode_system
    if ode is not None:
        names.append(str(ode.t))
    if unit is None or str(unit) in ("", "1"):
        refusal = (
            "the model reads the event time, but the dataset declares no unit for its time "
            "column; MANTRA's `time` leaf needs one (issue #303)"
        )
        return {}, {name: refusal for name in names}
    leaf = {"op": "time", "unit": {"symbol": str(unit)}}
    return {name: dict(leaf) for name in names}, {}


def _check_covariates(covariates: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    declared: dict[str, dict[str, Any]] = {}
    for name, spec in (covariates or {}).items():
        spec = dict(spec)
        kind, unit = spec.get("kind"), spec.get("unit")
        if kind not in COVARIATE_KINDS or not unit:
            raise Refusal(
                f"covariates.{name}",
                f"covariate {name} needs a `unit` and a `kind`, one of {', '.join(COVARIATE_KINDS)}",
            )
        imputation = spec.get("imputation")
        if (kind == "time_varying") != (imputation in IMPUTATIONS):
            raise Refusal(
                f"covariates.{name}",
                f"covariate {name}: a time-varying covariate declares an `imputation`, one of "
                f"{', '.join(IMPUTATIONS)}, and a time-invariant one declares none",
            )
        extra = sorted(set(spec) - {"kind", "unit", "imputation"})
        if extra:
            raise Refusal(f"covariates.{name}", f"covariate {name} has unknown fields {extra}")
        declared[name] = spec
    return declared


def _bound(value: Any) -> float | None:
    """A finite bound, or `None`. NONMEM's own infinity is 1000000."""
    if value is None:
        return None
    number = float(value)
    return None if math.isnan(number) or abs(number) >= 1e6 else number


def _parameter_ir(
    parameter: Any, usage: tuple[str, str] | None, hint: dict[str, Any], entries: list[dict[str, Any]]
) -> ParameterIR:
    """`usage` is `(endpoint, "variance" | "sd")` for a residual parameter."""
    name = parameter.name
    value, lower, upper = float(parameter.init), _bound(parameter.lower), _bound(parameter.upper)

    def refuse(why: str) -> Refusal:
        return Refusal(f"parameters.{name}.bounds", f"parameter {name} (start {value:g}, bounds [{lower}, {upper}]): {why}")

    if usage is not None:
        # Only the square of a residual scale enters the law, so its sign carries nothing.
        if usage[1] == "variance":
            if value < 0 or (upper is not None and upper < 0):
                raise refuse("a variance is not negative")
            value = math.sqrt(value)
            lower = math.sqrt(lower) if lower is not None and lower > 0 else None
            upper = math.sqrt(upper) if upper is not None else None
        else:
            if lower is not None and lower < 0:
                raise refuse("a residual standard deviation bounded below by a negative number has no domain here")
            if upper is not None and upper <= 0:
                raise refuse("a residual standard deviation is not negative")
            if value < 0:
                value = -value
        lower = lower or 0.0
        same = hint.get("lower") in (None, 0.0) and hint.get("upper") is None and upper is None and lower == 0.0
        if upper is not None:
            domain = "bounded"
        elif lower > 0.0:
            domain = "greater_than"
        elif same and hint.get("domain") == "positive" and value > 0:
            domain = "positive"
        elif hint.get("domain") == "greater_than" and hint.get("lower") == 0.0 and value > 0:
            domain = "greater_than"
        else:
            domain = "nonnegative"
        role = "residual"
    else:
        role = "structural"
        if lower is not None and upper is not None:
            domain = "bounded"
        elif upper is not None:
            domain = "less_than"
        elif lower is None:
            domain = "real"
        elif lower != 0.0:
            domain = "greater_than"
        elif hint.get("domain") in ("nonnegative", "greater_than") and hint.get("lower") in (None, 0.0):
            domain = hint["domain"]
        else:
            # PharmPy's bound 0 is closed and MANTRA's `positive` is not; they differ at 0 alone.
            domain = "nonnegative" if value == 0.0 else "positive"
    inside = {
        "bounded": lambda: lower < value < upper,
        "less_than": lambda: value < upper,
        "greater_than": lambda: value > lower,
        "positive": lambda: value > 0.0,
    }.get(domain, lambda: True)()
    if not inside:
        raise refuse(f"the start is not inside the open interval of its MANTRA domain `{domain}`")
    if domain in ("positive", "nonnegative", "real"):
        lower = upper = None
    if parameter.fix:
        entries.append(
            {
                "construct": f"parameters.{name}.fix",
                "class": "exact",
                "explanation": "PharmPy Parameter(fix=True) carried forward as a companion held-parameter request (issue #199)",
            }
        )
    return ParameterIR(id=name, value=value, lower=lower, upper=upper, fix=bool(parameter.fix), domain=domain, role=role)


def from_pharmpy(
    model: Model,
    target_schema: str = "mantra.model-package/v1alpha5",
    unit_overrides: dict[str, str] | None = None,
    covariates: dict[str, dict[str, Any]] | None = None,
    administration_ids: dict[str, int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert a PharmPy Model object into a MANTRA model package and its certificate.

    `unit_overrides` maps `"parameters.<id>"`, `"individual_parameters.<id>"`, `"endpoints.<id>"` or
    a bare parameter id to a UCUM unit. A residual parameter's unit is that of the standard
    deviation MANTRA holds, whatever the source parameterizes.

    `covariates` declares each data column an expression may read, for example
    `{"WGT": {"kind": "time_varying", "unit": "kg", "imputation": "step_backward"}}`.

    `administration_ids` gives a dosed compartment its ADMID where the source's doses share one.

    The certificate's `status` is `verified` (the package equals the source and compiles) or
    `incomplete` (a draft: a unit is missing, or no `mantra` binary was found to compile it), and
    `accepted` is true only for `verified`. Anything else raises `TranslationRefused`, a
    `ValueError` whose `certificate` names the construct.
    """
    entries: list[dict[str, Any]] = []
    certificate: dict[str, Any] = {
        "adapter": ADAPTER,
        "adapter_version": ADAPTER_VERSION,
        "pharmpy_version": pharmpy.__version__,
        "scope": SCOPE,
        "status": "refused",
        "accepted": False,
        "lossy_approved": False,
        "entries": entries,
        "source_map": {k: {} for k in ("parameters", "random_effects", "individual_parameters", "components", "endpoints")},
        "held_parameter_request": None,
    }
    try:
        package = _translate(
            model, target_schema, dict(unit_overrides or {}), covariates, administration_ids, certificate
        )
    except (ValueError, NotImplementedError) as error:
        entries.append(
            {
                "construct": getattr(error, "construct", "model"),
                "class": "unsupported",
                "explanation": str(error),
            }
        )
        raise TranslationRefused(str(error), certificate) from error
    return package, certificate


def _translate(
    model: Model,
    target_schema: str,
    unit_overrides: dict[str, str],
    covariates: dict[str, dict[str, Any]] | None,
    administration_ids: dict[str, int] | None,
    certificate: dict[str, Any],
) -> dict[str, Any]:
    entries = certificate["entries"]
    source_map = certificate["source_map"]
    meta = read_metadata(model)
    declared_covariates = _check_covariates(covariates)

    # 1. Random effects and residual variables
    check_distributions(model)
    subject = read_subject_effects(model, meta)
    residual_variables = read_residual_variables(model)
    blocks = list(subject.blocks)
    covariance_parameters = set(subject.parameters)
    omega_names, symbol_types = dict(subject.omega_names), dict(subject.symbol_types)
    source_map["random_effects"] = {e: e for block in blocks for e in block.effects}

    before = [s for s in model.statements.before_odes] if model.statements.ode_system is not None else []
    system = model.statements.ode_system
    kept = set(meta.get("indiv_units") or {}) | ({s.name for s in system.free_symbols} if system is not None else set())
    before, _ = strip_zeroed_iov_piecewise(before, set(model.random_variables.names), kept)
    if model.random_variables.iov:
        before = fold_occasion_indicators(before, set(model.random_variables.iov.names))
    iov = reconstruct_iov_from_pharmpy(
        model=model, before_ode_statements=before, mantra_meta=meta, certificate_entries=entries, source_map=source_map
    )
    if iov is not None:
        check_covariance_parameters(model, iov["iov_param_names"])
        blocks.append(iov["block"])
        covariance_parameters |= iov["iov_param_names"]
        omega_names.update(iov["omega_names"])
        symbol_types.update(iov["symbol_types"])
        before = iov["before_ode_statements"]

    # 2. The whole source, with every feature in the ledger
    source = read_source(model, before, set(meta.get("indiv_units", {})))
    ledger = source.ledger
    certificate["not_transferred"] = source.not_transferred

    # 3. Residual laws, which say what each residual parameter is
    parameter_names = {p.name for p in model.parameters}
    scale_names = parameter_names - covariance_parameters - residual_variables.unit_parameters
    definitions = {sympy.Symbol(name): expression for name, expression in source.individuals}
    residuals: list[Residual] = []
    usage: dict[str, tuple[str, str]] = {}
    epsilon_owner: dict[str, str] = {}
    for dependent in source.dependents:
        matched = match_residual(
            dependent.symbol, dependent.expression, residual_variables.variances, definitions, scale_names
        )
        for name, scale in matched.scales.values():
            if name in usage:
                raise Refusal(
                    f"parameters.{name}",
                    f"residual parameter {name} is shared by {usage[name][0]} and {dependent.symbol}",
                )
            usage[name] = (dependent.symbol, scale)
        for eps in dependent.expression.free_symbols & set(residual_variables.variances):
            if epsilon_owner.setdefault(eps.name, dependent.symbol) != dependent.symbol:
                raise Refusal(f"random_variables.{eps}", f"residual variable {eps} is shared by two dependent variables")
        residuals.append(matched)

    # 4. Names. The source's symbols become ids in one table, so none may mean two things.
    time_leaves, refusals = _time_symbols(model)
    individual_names = [name for name, _ in source.individuals]
    kinds: dict[str, str] = {}
    for kind, names in (
        ("parameter", parameter_names),
        ("random effect", {e for b in blocks for e in b.effects}),
        ("individual parameter", set(individual_names)),
        ("covariate", set(declared_covariates)),
        ("event time", set(time_leaves) | set(refusals)),
    ):
        for name in names:
            if name in kinds:
                raise Refusal(f"symbols.{name}", f"{name} is both a {kinds[name]} and a {kind} of the model")
            kinds[name] = kind
    leaves: dict[str, Any] = {**time_leaves, **symbol_types}
    for name in scale_names:
        leaves[name] = "fixed"
    for name, (_, scale) in usage.items():
        leaves[name] = {"op": "sigma", "id": name, "form": "variance" if scale == "variance" else "scale"}
    leaves.update({name: "individual" for name in individual_names})
    leaves.update({name: {"op": "covariate", "id": name} for name in declared_covariates})
    known = KnownSymbols(leaves, refusals)

    # 5. Individual parameters, in source order, with any the dosing needs added after them
    individual_ir: list[IndividualParameterIR] = []

    def add_individual(name: str, expression: sympy.Expr) -> None:
        individual_ir.append(IndividualParameterIR(id=name, unit=None, expression=sympy_to_mantra_ast(expression, known)))
        source_map["individual_parameters"][name] = name

    for name, expression in source.individuals:
        add_individual(name, expression)
        ledger.consume(f"statements.{name}", f"individual_parameters.{name}")
        if any(symbol.name in time_leaves for symbol in expression.free_symbols):
            entries.append(
                {
                    "construct": f"statements.{name}.time",
                    "class": "exact",
                    "explanation": "the dataset's time column and the ODE time read as MANTRA's literal event "
                    "time, in the unit the dataset declares (issue #303)",
                }
            )
    added: dict[str, sympy.Expr] = {}

    def individual_for(slot: str, expression: sympy.Expr) -> str:
        if state_reads(expression):
            raise Refusal(slot, f"{slot} = {expression} depends on the state")
        if expression.is_Symbol and expression.name in individual_names:
            return expression.name
        name = slot
        while name in kinds and name not in added:
            name += "_i"
        if name not in added:
            added[name] = expression
            kinds[name] = "individual parameter"
            add_individual(name, expression)
        return name

    # 6. Structure
    metas = meta.get("components") or []
    structure = build_structure(
        model, source, known, omega_names, metas[0] if len(metas) == 1 else {}, individual_for,
        administration_ids, _volume_of(source, residuals), set(time_leaves) | set(refusals),
        any(residual.prediction in source.states.values() for residual in residuals),
    )
    entries.extend(structure.entries)
    component = structure.component
    source_map["components"][component.id] = component.id
    if administration_ids:
        entries.append(
            {
                "construct": "administration_ids",
                "class": "equivalent_rewrite",
                "explanation": f"the caller declared the administration IDs {dict(administration_ids)}",
            }
        )

    # 7. Endpoints
    outputs: list[dict[str, Any]] = []
    endpoints: list[EndpointIR] = []
    meta_endpoints = meta.get("endpoints") or []
    missing: list[str] = []
    dvid_rows = []
    for i, (dependent, residual) in enumerate(zip(source.dependents, residuals)):
        hint = meta_endpoints[i] if i < len(meta_endpoints) else {}
        endpoint_id = hint.get("id") or ("DV" if i == 0 else f"DV_{dependent.dvid}")
        prediction = _prediction(residual.prediction, source, structure, definitions, hint)
        unit = unit_overrides.get(f"endpoints.{endpoint_id}")
        if prediction is None:
            output_id = f"{endpoint_id}_prediction"
            reads = {
                amount: sympy.Symbol(f"__state__{name}") for name, amount in source.states.items()
            }
            # An output reads the model's own variability through an individual parameter only.
            if residual.prediction.free_symbols & {sympy.Symbol(n) for n in set(usage) | covariance_parameters}:
                raise Refusal(f"dependent_variables.{dependent.symbol}", "the prediction reads a variance parameter")
            table = KnownSymbols(
                {
                    **known,
                    **{f"__state__{name}": {"op": "state", "id": structure.state_names[name]} for name in source.states},
                },
                refusals,
            )
            expression = sympy_to_mantra_ast(residual.prediction.xreplace(reads), table)
            prediction = {"output": {"id": output_id}}
            if unit is None and hint.get("prediction") == prediction:
                unit = hint.get("unit")
            if unit is None:
                missing.append(f"endpoints.{endpoint_id}")
            outputs.append({"id": output_id, "expression": expression, "unit": {"symbol": unit or "1"}})
            entries.append(
                {
                    "construct": f"endpoint.{endpoint_id}.prediction",
                    "class": "exact",
                    "explanation": f"the prediction {residual.prediction} is the output port {output_id}",
                }
            )
        elif unit is None and hint.get("prediction") == prediction:
            unit = hint.get("unit")
        endpoints.append(
            EndpointIR(
                id=endpoint_id,
                component=component.id,
                prediction=prediction,
                likelihood=LikelihoodIR(residual.kind, {field: name for field, (name, _) in residual.scales.items()}),
                unit=unit,
            )
        )
        source_map["endpoints"][endpoint_id] = dependent.symbol if not hint else endpoint_id
        ledger.consume(f"dependent_variables.{dependent.symbol}", f"endpoints.{endpoint_id}")
        dvid_rows.append({"symbol": dependent.symbol, "dvid": dependent.dvid, "endpoint": endpoint_id})
        entries.extend(_endpoint_entries(endpoint_id, dependent, residual, len(source.dependents) > 1, hint))
    if len({e.id for e in endpoints}) != len(endpoints):
        raise Refusal("endpoints", "two dependent variables would have one endpoint id")
    certificate["endpoint_binding"] = dvid_rows
    # What the source's residual parameter is, where MANTRA holds a standard deviation.
    certificate["parameter_scales"] = {name: kind for name, (_, kind) in usage.items()}
    certificate["administration_binding"] = structure.administration

    # 8. Parameters
    hints = meta.get("param_domains") or {}
    parameters = []
    for p in model.parameters:
        if p.name in covariance_parameters or p.name in residual_variables.unit_parameters:
            continue
        parameters.append(_parameter_ir(p, usage.get(p.name), hints.get(p.name) or {}, entries))
        source_map["parameters"][p.name] = p.name

    # 9. Units: the authored ones, then the caller's
    for kind, items, stored in (
        ("parameters", parameters, meta.get("param_units") or {}),
        ("individual_parameters", individual_ir, meta.get("indiv_units") or {}),
    ):
        for item in items:
            item.unit = unit_overrides.get(f"{kind}.{item.id}", unit_overrides.get(item.id, stored.get(item.id)))

    ledger.require_complete()
    certificate["source_accounting"] = ledger.rows()

    ir = MantraModelIR(
        id=model.name or "reconstructed_model",
        schema_version=target_schema,
        parameters=parameters,
        random_effects=blocks,
        individual_parameters=individual_ir,
        components=[component],
        endpoints=endpoints,
        capability_requirements=list(meta.get("capability_requirements", [])),
        data_bindings=list(meta.get("data_bindings", [])),
        extensions=dict(meta.get("extensions", {})),
        unit_definitions=meta.get("unit_definitions"),
        outputs=outputs,
        dose_values=structure.dose_values,
        covariates=[
            {"id": name, "imputation": spec["imputation"]}
            for name, spec in declared_covariates.items()
            if spec["kind"] == "time_varying"
        ],
    )
    package = dump_mantra_ir(ir, target_schema=target_schema, missing_units=missing)
    # Each missing unit is reported; none is assumed (issue #71).
    for construct in missing:
        entries.append(units.classify(construct, None, None))
    certificate["held_parameter_request"] = held_parameter_request_from_ir(ir)
    if declared_covariates:
        certificate["covariates"] = declared_covariates
    if iov is not None:
        certificate["occasion_binding"] = iov["occasion_binding"]

    # 10. The package against its source, and against MANTRA's compiler
    certificate["verification"] = verify_package(
        model,
        package,
        variances={name for name, (_, scale) in usage.items() if scale == "variance"},
        state_names=structure.state_names,
        occasions=iov,
        administration_ids=administration_ids,
        added={name: str(expression) for name, expression in added.items()},
        compile_package=not missing,
    )
    accepted = all(
        entry["class"] in ("exact", "equivalent_rewrite") or entry["class"] in units.ACCEPTED_UNIT_CLASSES
        for entry in entries
    ) and certificate["verification"]["compiled"] is True
    certificate["status"] = "verified" if accepted else "incomplete"
    certificate["accepted"] = accepted
    return package


def _volume_of(source: Source, residuals: list[Residual]) -> str | None:
    """The individual parameter the central amount is divided by in a prediction. A nonlinear
    elimination kernel's own rate does not say which of its symbols is the volume."""
    if source.central is None:
        return None
    central = source.states[source.central]
    names = {name: expression for name, expression in source.individuals}
    for residual in residuals:
        ratio = sympy.simplify(central / residual.prediction)
        while ratio.is_Symbol and ratio.name in names:
            definition = names[ratio.name]
            if definition.is_Symbol and definition.name in names:
                ratio = definition
            else:
                return ratio.name
    return None


def _prediction(
    f: sympy.Expr, source: Source, structure: Any, definitions: dict[Any, Any], hint: dict[str, Any]
) -> Any:
    """The named prediction `f` equals, or `None` where only an output port states it."""
    closed = structure.component.kind != "generic_ode"
    for name, amount in source.states.items():
        if f != amount:
            continue
        if not closed:
            return {"compartment": {"id": name}}
        # MANTRA has no named amount for a closed-form kernel; an output port states it.
        return None
    if closed and structure.volume is not None and source.central is not None:
        difference = f - source.states[source.central] / sympy.Symbol(structure.volume)
        for _ in range(len(definitions) + 1):
            if sympy.simplify(difference) == 0:
                return "central_concentration"
            expanded = difference.subs(definitions)
            if expanded == difference:
                break
            difference = expanded
    return None


def _endpoint_entries(
    endpoint_id: str, dependent: Any, residual: Residual, several: bool, hint: dict[str, Any]
) -> list[dict[str, Any]]:
    entries = []
    if any(scale == "variance" for _, scale in residual.scales.values()):
        entries.append(
            {
                "construct": f"endpoint.{endpoint_id}.residual.{residual.kind}",
                "class": "equivalent_rewrite",
                "explanation": "PharmPy's residual variance is held as MANTRA's residual standard deviation: "
                "start and bounds are square roots, and a unit given for it is the standard deviation's",
            }
        )
    for value in residual.guards:
        entries.append(
            {
                "construct": f"endpoint.{endpoint_id}.residual.zero_guard",
                "class": "equivalent_rewrite",
                "explanation": f"the source gives the error the scale {value} where the prediction is exactly 0; "
                "MANTRA has zero variance there and refuses such a record by name. They agree everywhere else",
            }
        )
    if several or dependent.dvid != 1:
        entries.append(
            {
                "construct": f"endpoint.{endpoint_id}.dvid",
                "class": "exact",
                "explanation": f"{dependent.symbol} (DVID {dependent.dvid}) is endpoint {endpoint_id}; bind the "
                "source DVID through `endpoint_binding`",
            }
        )
    stated = hint.get("likelihood")
    live = {"kind": residual.kind, **{field: name for field, (name, _) in residual.scales.items()}}
    if stated and stated != live:
        entries.append(
            {
                "construct": f"endpoint.{endpoint_id}.metadata",
                "class": "exact",
                "explanation": f"the stored metadata says {stated}; the model object says {live}, which is used",
            }
        )
    return entries
