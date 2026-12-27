"""MANTRA model intermediate representation (IR) decoupled from wire schemas.

v1alpha2 and other wire schemas are transient alpha formats. This IR provides
a stable domain representation of MANTRA models that isolates translation logic
from future wire schema migrations.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

HELD_PARAMETER_REQUEST_SCHEMA = "mantra.held-parameter-request/v1alpha1"


@dataclass
class ParameterIR:
    id: str
    value: float
    unit: str | None = None
    domain: str = "positive"
    role: str = "structural"
    lower: float | None = None
    upper: float | None = None
    fix: bool = False


@dataclass
class RandomEffectBlockIR:
    id: str
    effects: list[str]
    # The block's covariance. Where the package declares the block by its Cholesky factor alone
    # (issue #278) this is that factor's product, as MANTRA itself reads it.
    covariance: list[list[float]]
    # Retained verbatim so an occasion-level (IOV) block is never silently read as IIV.
    level: Any = None
    # The lower Cholesky factor the package declares the covariance by, when it does, and whether
    # it declares the matrix as well: the wire form is written back as it was read.
    covariance_cholesky: list[list[float]] | None = None
    covariance_declared: bool = True
    # A declared block-diagonal structure (issue #34): the groups of `effects` whose cross-group
    # covariances are structural zeros. `None` when the package declares none, and then every
    # covariance of the block is estimated, the zero ones included.
    structure: list[list[str]] | None = None
    # The covariance cells held at their declared values (issue #199 groups, issue #209 cells), as
    # unordered effect-name pairs, a variance being `(a, a)`: PharmPy keeps each as a covariance
    # parameter of its own, so a hold is that parameter's `fix`, never a field of the package.
    fixed_covariances: list[tuple[str, str]] = field(default_factory=list)


# The keys of a scientific model this adapter translates (`frem` is refused by name below). Any
# other key (`parameter_relations`, `iov_lumped`, `bounded_variability`, ...) changes what is
# estimated or evaluated, so it is refused by name rather than dropped on export.
SCIENTIFIC_MODEL_KEYS = {
    "id",
    "parameters",
    "random_effects",
    "individual_parameters",
    "components",
    "endpoints",
    "unit_definitions",
    "frem",
}

# The keys of a random-effect block this adapter translates. Any other key (`same`, for one) is
# refused by name rather than dropped, since dropping it would change what is estimated.
RANDOM_EFFECT_BLOCK_KEYS = {"id", "effects", "covariance", "covariance_cholesky", "level", "structure"}


def parse_covariance_structure(block: dict[str, Any]) -> list[list[str]] | None:
    structure = block.get("structure")
    if structure is None:
        return None
    if structure.get("kind") != "block_diagonal":
        raise ValueError(
            f"unsupported covariance structure {structure.get('kind')!r} on random-effect block "
            f"{block['id']}"
        )
    return [list(group) for group in structure["blocks"]]


def covariance_from_lower(lower: list[list[float]]) -> list[list[float]]:
    """`L L^T`, each cell the same products summed in the same order as its mirror
    (`mantra_model::covariance_from_lower`)."""
    n = len(lower)
    return [
        [sum(lower[i][k] * lower[j][k] for k in range(n)) for j in range(n)] for i in range(n)
    ]


def same_covariance(a: list[list[float]], b: list[list[float]]) -> bool:
    """Whether two covariances agree to rounding, each cell on the scale of its own variances: an
    absolute tolerance would call two different small covariances the same."""
    n = len(a)
    return len(b) == n and all(
        abs(a[i][j] - b[i][j]) <= 1e-13 * (abs(b[i][i]) * abs(b[j][j])) ** 0.5
        for i in range(n)
        for j in range(n)
    )


def smallest_pivot_share(lower: list[list[float]]) -> float:
    """The smallest share any pivot of `lower` has of its own variance, `L_ii^2 / sum_k L_ik^2`.

    A factor recovered from the cells of `L L^T` has lost a pivot to about machine epsilon over
    this share (`validation/positive_definiteness/README.md`): it is what a consumer that holds a
    covariance by its cells, such as PharmPy, can keep of the factor.
    """
    share = 1.0
    for i, row in enumerate(lower):
        variance = sum(value * value for value in row[: i + 1])
        if variance > 0.0:
            share = min(share, row[i] * row[i] / variance)
        else:
            share = 0.0
    return share


@dataclass
class IndividualParameterIR:
    id: str
    unit: str | None
    expression: dict[str, Any]


@dataclass
class PeripheralCompartmentIR:
    clearance: str
    volume: str


@dataclass
class DepotCompartmentIR:
    id: str
    absorption_rate: str
    fraction: float = 1.0


@dataclass
class ComponentIR:
    kind: str
    id: str
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class LikelihoodIR:
    kind: str
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass
class EndpointIR:
    id: str
    component: str
    prediction: str | dict[str, Any]
    likelihood: LikelihoodIR
    # The unit of the endpoint's observations and predictions (issue #71); optional on the wire.
    unit: str | None = None


@dataclass
class MantraModelIR:
    id: str
    schema_version: str
    parameters: list[ParameterIR] = field(default_factory=list)
    random_effects: list[RandomEffectBlockIR] = field(default_factory=list)
    individual_parameters: list[IndividualParameterIR] = field(default_factory=list)
    components: list[ComponentIR] = field(default_factory=list)
    endpoints: list[EndpointIR] = field(default_factory=list)
    capability_requirements: list[str] = field(default_factory=list)
    data_bindings: list[Any] = field(default_factory=list)
    extensions: dict[str, Any] = field(default_factory=dict)
    # Output ports (`interface.outputs`) and covariate imputations an import declares. An export
    # refuses both by name (`SCIENTIFIC_MODEL_KEYS`).
    outputs: list[dict[str, Any]] = field(default_factory=list)
    covariates: list[dict[str, Any]] = field(default_factory=list)
    # Model-level dose quantities of a one-route model (`dose_values`).
    dose_values: dict[str, Any] = field(default_factory=dict)
    # Issue #240: the package's unit definitions, carried as metadata like every unit.
    unit_definitions: dict[str, Any] | None = None


def load_mantra_ir(
    package: dict[str, Any], held_request: dict[str, Any] | None = None
) -> MantraModelIR:
    """Normalize a MANTRA package dictionary into a decoupled MantraModelIR.

    `held_request` is an optional companion `mantra.held-parameter-request/v1alpha1` document
    (issue #199): MANTRA's own `PopulationParameter` never carries a `fix` field (holding is a
    sidecar analysis-request artifact, never part of the model package itself), so this is how a
    scalar-parameter hold reaches `ParameterIR.fix` — and, downstream, `to_pharmpy`'s PharmPy
    `Parameter(fix=...)` — without inventing an unrepresentable wire-format field. A
    covariance target (a `random_effect_group` or a `covariance_cell`) reaches the block's
    `fixed_covariances` instead (`apply_held_covariances`).
    """
    schema_version = package.get("schema_version", "")
    if not (schema_version.startswith("mantra.model-package/") or schema_version == ""):
        raise ValueError(f"unsupported model package schema: {schema_version}")

    scientific_model = package.get("scientific_model", {})
    if scientific_model.get("frem") is not None:
        # Issue #212: a FREM package scores its covariates through the joint block exactly; the
        # NONMEM-style construction a PharmPy model would hold (covariates as observations with a
        # small fixed residual) is a different objective, so it is never a translation of this one.
        raise ValueError(
            "a FREM model package (a `frem` section, issue #212) is not exported: its covariate "
            "density is exact, and no PharmPy model holds that objective"
        )
    unknown = sorted(set(scientific_model) - SCIENTIFIC_MODEL_KEYS)
    if unknown:
        raise ValueError(
            f"unsupported scientific-model field(s) {', '.join(unknown)}: this adapter does not "
            "translate them, and dropping them would change the model"
        )
    model_id = scientific_model.get("id", "model")

    # Parameters
    parameters: list[ParameterIR] = []
    for p in scientific_model.get("parameters", []):
        unit_val = None
        if isinstance(p.get("unit"), dict):
            unit_val = p["unit"].get("symbol")
        elif isinstance(p.get("unit"), str):
            unit_val = p["unit"]

        domain_val = p.get("domain", "positive")
        lower = p.get("lower")
        upper = p.get("upper")
        # Object-valued domains carry their own bounds on the wire (`{"bounded": {...}}`,
        # `{"greater_than": {...}}`, `{"less_than": {...}}`); flatten them into the IR's
        # name + lower/upper fields so `dump_mantra_ir` can rebuild them accurately.
        if isinstance(domain_val, dict):
            if len(domain_val) != 1:
                raise ValueError(f"unsupported parameter domain on {p['id']}: {domain_val!r}")
            ((domain_name, bounds),) = domain_val.items()
            if domain_name not in ("bounded", "greater_than", "less_than") or not isinstance(bounds, dict):
                raise ValueError(f"unsupported parameter domain on {p['id']}: {domain_val!r}")
            domain_val = domain_name
            lower = float(bounds["lower"]) if bounds.get("lower") is not None else None
            upper = float(bounds["upper"]) if bounds.get("upper") is not None else None
        elif domain_val not in ("positive", "nonnegative", "real"):
            raise ValueError(f"unsupported parameter domain on {p['id']}: {domain_val!r}")

        parameters.append(
            ParameterIR(
                id=p["id"],
                value=float(p["value"]),
                unit=unit_val,
                domain=domain_val,
                role=p.get("role", "structural"),
                lower=lower,
                upper=upper,
                fix=bool(p.get("fix", False)),
            )
        )
    parameters = apply_held_parameter_request(parameters, held_request)

    # Random effects
    random_effects: list[RandomEffectBlockIR] = []
    for re in scientific_model.get("random_effects", []):
        unknown = sorted(set(re) - RANDOM_EFFECT_BLOCK_KEYS)
        if unknown:
            raise ValueError(
                f"unsupported random-effect block field(s) {', '.join(unknown)} on block {re['id']}"
            )
        covariance = [[float(x) for x in row] for row in re.get("covariance", [])]
        factor = re.get("covariance_cholesky")
        if factor is not None:
            factor = [[float(x) for x in row] for row in factor]
        if not covariance and factor is None:
            raise ValueError(
                f"random-effect block {re['id']} declares neither a covariance nor its Cholesky factor"
            )
        random_effects.append(
            RandomEffectBlockIR(
                id=re["id"],
                effects=list(re.get("effects", [])),
                # A factor-only block's covariance is the factor's product; the matrix is never
                # left empty for a consumer that reads cells.
                covariance=covariance if covariance else covariance_from_lower(factor),
                level=re.get("level"),
                covariance_cholesky=factor,
                covariance_declared=bool(covariance),
                structure=parse_covariance_structure(re),
            )
        )

    random_effects = apply_held_covariances(random_effects, held_request)

    # Individual parameters
    individual_parameters: list[IndividualParameterIR] = []
    for ip in scientific_model.get("individual_parameters", []):
        unit_val = None
        if isinstance(ip.get("unit"), dict):
            unit_val = ip["unit"].get("symbol")
        elif isinstance(ip.get("unit"), str):
            unit_val = ip["unit"]

        individual_parameters.append(
            IndividualParameterIR(
                id=ip["id"],
                unit=unit_val,
                expression=dict(ip.get("expression", {})),
            )
        )

    # Components
    components: list[ComponentIR] = []
    for comp in scientific_model.get("components", []):
        kind = comp.get("kind", "")
        cid = comp.get("id", "")
        props = {k: v for k, v in comp.items() if k not in ("kind", "id")}
        components.append(ComponentIR(kind=kind, id=cid, properties=props))

    # Endpoints
    endpoints: list[EndpointIR] = []
    for ep in scientific_model.get("endpoints", []):
        eid = ep.get("id", "")
        cid = ep.get("component", "")
        pred = ep.get("prediction", "central_concentration")
        lh_dict = ep.get("likelihood", {})
        lh_kind = lh_dict.get("kind", "combined_normal")
        lh_props = {k: v for k, v in lh_dict.items() if k != "kind"}
        endpoints.append(
            EndpointIR(
                id=eid,
                component=cid,
                prediction=pred,
                likelihood=LikelihoodIR(kind=lh_kind, properties=lh_props),
                unit=_unit_symbol(ep.get("unit")),
            )
        )

    return MantraModelIR(
        id=model_id,
        schema_version=schema_version or "mantra.model-package/v1alpha5",
        parameters=parameters,
        random_effects=random_effects,
        individual_parameters=individual_parameters,
        components=components,
        endpoints=endpoints,
        capability_requirements=list(package.get("capability_requirements", [])),
        data_bindings=list(package.get("data_bindings", [])),
        extensions=dict(package.get("extensions", {})),
        unit_definitions=scientific_model.get("unit_definitions"),
    )


def _validate_held_request_envelope(held_request: dict[str, Any]) -> None:
    schema = held_request.get("schema_version")
    if schema != HELD_PARAMETER_REQUEST_SCHEMA:
        raise ValueError(f"unsupported held-parameter-request schema: {schema!r}")
    for target in held_request.get("held", []):
        kind = target.get("kind")
        if kind == "correlation_cell":
            raise ValueError(
                "unsupported held target kind 'correlation_cell': PharmPy parameterizes "
                "random-effect blocks by covariance cells, so holding a correlation while "
                "variances vary has no PharmPy representation (issue #325)"
            )
        if kind not in ("parameter", "random_effect_group", "covariance_cell"):
            raise ValueError(f"unsupported held target kind: {kind!r}")


def apply_held_parameter_request(
    parameters: list[ParameterIR], held_request: dict[str, Any] | None
) -> list[ParameterIR]:
    """Marks each `ParameterIR` named by a held-parameter-request's scalar `parameter` targets as
    `fix=True` (issue #199) — the inverse of `held_parameter_request_from_ir`, used by
    `load_mantra_ir` so a MANTRA model package plus its companion held-request document round-trips
    a PharmPy `FIX` flag through `to_pharmpy` correctly. A covariance target names no scalar
    parameter and is applied to the blocks by `apply_held_covariances`, never misapplied here.
    """
    if not held_request:
        return parameters
    _validate_held_request_envelope(held_request)
    known_ids = {p.id for p in parameters}
    held_ids: set[str] = set()
    for target in held_request.get("held", []):
        if target.get("kind") == "parameter":
            pid = target["id"]
            if pid not in known_ids:
                raise ValueError(
                    f"a held parameter target names {pid!r}, which the package does not declare"
                )
            held_ids.add(pid)
    if not held_ids:
        return parameters
    return [replace(p, fix=p.fix or p.id in held_ids) for p in parameters]


def apply_held_covariances(
    blocks: list[RandomEffectBlockIR], held_request: dict[str, Any] | None
) -> list[RandomEffectBlockIR]:
    """Marks the covariance cells a held-parameter-request names as fixed (issues #199, #209): a
    `random_effect_group` fixes the variances and every covariance among its effects, a
    `covariance_cell` fixes that one covariance and no variance. PharmPy keeps each cell as a
    parameter of its own, so both are exactly its `fix`. A target naming no block or effect of the
    package is refused by name, never skipped."""
    if not held_request:
        return blocks
    _validate_held_request_envelope(held_request)
    by_id = {block.id: block for block in blocks}
    marked: dict[str, list[tuple[str, str]]] = {block.id: [] for block in blocks}
    for target in held_request.get("held", []):
        kind = target.get("kind")
        if kind == "parameter":
            continue
        block = by_id.get(target["block"])
        if block is None:
            raise ValueError(f"a held {kind} names block {target['block']!r}, which the package does not declare")
        effects = list(target["effects"])
        unknown = [e for e in effects if e not in block.effects]
        if unknown:
            raise ValueError(
                f"a held {kind} names {', '.join(map(repr, unknown))}, not an effect of block {block.id!r}"
            )
        if kind == "covariance_cell":
            marked[block.id].append((effects[0], effects[1]))
        else:
            marked[block.id] += [(a, effects[j]) for i, a in enumerate(effects) for j in range(i, len(effects))]
    return [
        replace(block, fixed_covariances=_merged_pairs(block.fixed_covariances + marked[block.id]))
        for block in blocks
    ]


def _merged_pairs(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """The distinct unordered pairs, in first-seen order."""
    seen: dict[frozenset[str], tuple[str, str]] = {}
    for a, b in pairs:
        seen.setdefault(frozenset((a, b)), (a, b))
    return list(seen.values())


def covariance_targets(block: RandomEffectBlockIR) -> list[dict[str, Any]]:
    """The held targets a block's fixed covariance cells say, the inverse of
    `apply_held_covariances`: effects whose variance is fixed are joined through their fixed
    covariances, and a component must have every covariance among its effects fixed to be one
    `random_effect_group` (a held variance alone is a group of one); a fixed covariance with a free
    variance at either end is a `covariance_cell`. A pattern no target says is refused by name,
    since dropping it would run a different fit."""
    fixed = {frozenset(pair) for pair in block.fixed_covariances}
    variances = [e for e in block.effects if frozenset((e,)) in fixed]
    parent = {e: e for e in variances}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    cells = [pair for pair in fixed if len(pair) == 2]
    for pair in cells:
        a, b = sorted(pair)
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    targets: list[dict[str, Any]] = []
    components: dict[str, list[str]] = {}
    for e in variances:
        components.setdefault(find(e), []).append(e)
    for members in components.values():
        ordered = [e for e in block.effects if e in members]
        for i, a in enumerate(ordered):
            for b in ordered[i + 1 :]:
                if frozenset((a, b)) not in fixed:
                    raise ValueError(
                        f"block {block.id!r}: the variances of {a!r} and {b!r} are fixed through "
                        "other fixed covariances but their own covariance is not, which no held "
                        "target says (a group holds every covariance among its effects)"
                    )
        targets.append({"kind": "random_effect_group", "block": block.id, "effects": ordered})
    for pair in sorted(cells, key=lambda p: [block.effects.index(e) for e in sorted(p, key=block.effects.index)]):
        a, b = sorted(pair, key=block.effects.index)
        if a in parent and b in parent:
            continue
        targets.append({"kind": "covariance_cell", "block": block.id, "effects": [a, b]})
    return targets


def held_parameter_request_from_ir(ir: MantraModelIR) -> dict[str, Any] | None:
    """Builds a `mantra.held-parameter-request/v1alpha1` document from `ir.parameters[].fix`
    (issue #199) — MANTRA's own `PopulationParameter` has no `fix` field (holding lives outside
    `ScientificModel` entirely, as a sidecar analysis-request artifact), so this is the companion
    document `dump_mantra_ir`'s own output needs alongside it to avoid silently dropping a PharmPy
    `FIX` flag when translating into MANTRA (`from_pharmpy`). Returns `None` when nothing is fixed
    (no companion document needed) — the inverse of `apply_held_parameter_request`.
    """
    held = [{"kind": "parameter", "id": p.id} for p in ir.parameters if p.fix]
    for block in ir.random_effects:
        held += covariance_targets(block)
    if not held:
        return None
    return {"schema_version": HELD_PARAMETER_REQUEST_SCHEMA, "held": held}


def _unit_symbol(unit: Any) -> str | None:
    if isinstance(unit, dict):
        return unit.get("symbol")
    return unit if isinstance(unit, str) else None


def dump_mantra_ir(
    ir: MantraModelIR,
    target_schema: str = "mantra.model-package/v1alpha5",
    missing_units: list[str] | None = None,
) -> dict[str, Any]:
    """Serialize MantraModelIR to a wire-format dictionary according to the target schema.

    A parameter or individual parameter with no unit is an error (issue #71): MANTRA requires one
    and the adapter must not pick `1` on the model's behalf. A caller that can report the gap (the
    PharmPy importer, whose source model has no units) passes `missing_units`; each such id is
    appended to it and the wire package carries the placeholder `1`, which the caller's certificate
    must then mark unsupported.
    """
    for kind, items in (("parameters", ir.parameters), ("individual_parameters", ir.individual_parameters)):
        for item in items:
            if item.unit is None:
                if missing_units is None:
                    raise ValueError(
                        f"{kind}.{item.id} has no unit; refusing to assume `1`"
                    )
                missing_units.append(f"{kind}.{item.id}")
    parameters: list[dict[str, Any]] = []
    for p in ir.parameters:
        domain_val: Any = p.domain
        if p.domain == "bounded" or (p.lower is not None and p.upper is not None):
            if p.lower is None or p.upper is None:
                raise ValueError(f"bounded parameter {p.id} requires both lower and upper bounds")
            domain_val = {"bounded": {"lower": float(p.lower), "upper": float(p.upper)}}
        elif p.domain == "greater_than":
            if p.lower is None:
                raise ValueError(f"greater_than parameter {p.id} requires a lower bound")
            domain_val = {"greater_than": {"lower": float(p.lower)}}
        elif p.domain == "less_than":
            if p.upper is None:
                raise ValueError(f"less_than parameter {p.id} requires an upper bound")
            domain_val = {"less_than": {"upper": float(p.upper)}}
        elif p.domain not in ("positive", "nonnegative", "real"):
            raise ValueError(f"unsupported parameter domain on {p.id}: {p.domain!r}")

        p_dict: dict[str, Any] = {
            "id": p.id,
            "value": p.value,
            "unit": {"symbol": p.unit if p.unit is not None else "1"},
            "domain": domain_val,
            "role": p.role,
        }
        parameters.append(p_dict)

    random_effects: list[dict[str, Any]] = []
    for re in ir.random_effects:
        block: dict[str, Any] = {
            "id": re.id,
            "effects": re.effects,
        }
        if re.covariance_declared or re.covariance_cholesky is None:
            block["covariance"] = re.covariance
        if re.covariance_cholesky is not None:
            block["covariance_cholesky"] = re.covariance_cholesky
        if re.level is not None:
            block["level"] = re.level
        if re.structure is not None:
            block["structure"] = {"kind": "block_diagonal", "blocks": re.structure}
        random_effects.append(block)

    individual_parameters: list[dict[str, Any]] = []
    for ip in ir.individual_parameters:
        ip_dict: dict[str, Any] = {
            "id": ip.id,
            "expression": ip.expression,
        }
        ip_dict["unit"] = {"symbol": ip.unit if ip.unit is not None else "1"}
        individual_parameters.append(ip_dict)

    components: list[dict[str, Any]] = []
    for comp in ir.components:
        comp_dict: dict[str, Any] = {
            "kind": comp.kind,
            "id": comp.id,
            **comp.properties,
        }
        components.append(comp_dict)

    endpoints: list[dict[str, Any]] = []
    for ep in ir.endpoints:
        lh_dict = {"kind": ep.likelihood.kind, **ep.likelihood.properties}
        endpoint: dict[str, Any] = {
            "id": ep.id,
            "component": ep.component,
            "prediction": ep.prediction,
            "likelihood": lh_dict,
        }
        if ep.unit is not None:
            endpoint["unit"] = {"symbol": ep.unit}
        endpoints.append(endpoint)

    return {
        "schema_version": target_schema,
        "scientific_model": {
            "id": ir.id,
            "parameters": parameters,
            "random_effects": random_effects,
            "individual_parameters": individual_parameters,
            "components": components,
            "endpoints": endpoints,
            **({"interface": {"outputs": ir.outputs}} if ir.outputs else {}),
            **({"covariates": ir.covariates} if ir.covariates else {}),
            **({"dose_values": ir.dose_values} if ir.dose_values else {}),
            **({"unit_definitions": ir.unit_definitions} if ir.unit_definitions is not None else {}),
        },
        "data_bindings": ir.data_bindings,
        "capability_requirements": ir.capability_requirements,
        "extensions": ir.extensions,
    }
