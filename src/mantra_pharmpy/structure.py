"""The structural component: a closed-form kernel where the whole system is one, else `generic_ode`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import sympy
from pharmpy.model import Model

from .accounting import Source, intravenous_compartment
from .errors import Refusal
from .expr import KnownSymbols, mantra_ast_to_sympy, sympy_to_mantra_ast
from .ir import ComponentIR


@dataclass
class Structure:
    component: ComponentIR
    # source compartment -> the name a MANTRA expression reads its amount by
    state_names: dict[str, str]
    volume: str | None
    dose_values: dict[str, Any] = field(default_factory=dict)  # of a one-route model
    administration: list[dict[str, Any]] = field(default_factory=list)
    entries: list[dict[str, str]] = field(default_factory=list)


@dataclass
class _Kernel:
    kind: str
    properties: dict[str, Any]
    state_names: dict[str, str]
    volume: str
    flows: set[tuple[str, str | None]]
    central: str
    depot: str | None
    routes: bool = False


def _closed_form(source: Source, individuals: set[str], prefer_mammillary: bool, volume_hint: str | None) -> _Kernel | None:
    where = source.central
    if where is None or source.inputs:
        return None
    # A depot empties into the central compartment and is not fed by it; a peripheral is.
    others = [n for n in source.states if n != where]
    peripherals = [n for n in others if (where, n) in source.flows]
    depots = [n for n in others if n not in peripherals]
    if len(depots) > 1:
        return None

    def symbol(expression: sympy.Expr | None) -> str | None:
        return expression.name if expression is not None and expression.is_Symbol and expression.name in individuals else None

    flows = source.flows
    used: set[tuple[str, str | None]] = {(where, None)}
    k_out = flows.get((where, None))
    if k_out is None:
        return None
    ka = None
    if depots:
        ka = symbol(flows.get((depots[0], where)))
        if ka is None:
            return None
        used.add((depots[0], where))
    central = source.states[where]
    numerator, denominator = sympy.fraction(sympy.together(k_out))
    state_names = {where: "central"}
    kernel: _Kernel | None = None
    if central in k_out.atoms(sympy.Function):
        if depots or peripherals or symbol(numerator) is None:
            return None
        if denominator == central and volume_hint is not None:
            kernel = _Kernel(
                "one_compartment_zero_order_elimination",
                {"k0": numerator.name, "volume": volume_hint}, state_names, volume_hint, used, where, None,
            )
        else:
            # MANTRA's Km is an amount. A Km written as a concentration (`Km V + A`) is `generic_ode`.
            km = symbol(sympy.expand(denominator - central))
            volume = volume_hint
            if km is None or volume is None:
                return None
            kernel = _Kernel(
                "one_compartment_michaelis_menten",
                {"vmax": numerator.name, "km": km, "volume": volume}, state_names, volume, used, where, None,
            )
    else:
        clearance, volume = symbol(numerator), symbol(denominator)
        if clearance is None or volume is None:
            return None
        if not peripherals and not prefer_mammillary:
            properties = {"clearance": clearance, "volume": volume}
            if depots:
                properties["absorption_rate"] = ka
                state_names[depots[0]] = "depot"
            kernel = _Kernel("one_compartment_linear", properties, state_names, volume, used, where, next(iter(depots), None))
        else:
            listed = []
            for i, name in enumerate(peripherals, start=1):
                outward, inward = flows.get((where, name)), flows.get((name, where))
                if outward is None or inward is None:
                    return None
                q = symbol(sympy.simplify(outward * sympy.Symbol(volume)))
                v = symbol(sympy.simplify(sympy.Symbol(q) / inward)) if q else None
                if v is None:
                    return None
                used |= {(where, name), (name, where)}
                state_names[name] = f"peripheral_{i}"
                listed.append({"clearance": q, "volume": v})
            properties = {"central_clearance": clearance, "central_volume": volume, "peripherals": listed}
            if depots:
                properties["absorption_rate"] = ka
                state_names[depots[0]] = "depot_1"
            kernel = _Kernel("mammillary_linear", properties, state_names, volume, used, where, next(iter(depots), None))
    # A flow the kernel does not have (elimination from a depot, say) is another system.
    return kernel if set(flows) == used else None


def _is_event_column(model: Model, expression: sympy.Expr, kinds: tuple[str, ...], names: tuple[str, ...]) -> bool:
    if not expression.is_Symbol:
        return False
    for column in model.datainfo:
        if column.name == expression.name:
            return column.type in kinds or column.name in names
    return expression.name in names


def build_structure(
    model: Model,
    source: Source,
    known: Any,
    omega_names: dict[tuple[str, str, str], str | None],
    meta: dict[str, Any],
    individual: Callable[[str, sympy.Expr], str],
    administration_ids: dict[str, int] | None,
    volume_hint: str | None,
    time_names: set[str],
    reads_amount: bool,
) -> Structure:
    """`individual(slot, expression)` gives the id of an individual parameter holding `expression`,
    adding one where the source writes it in place. `reads_amount` says a prediction is an amount
    itself, which a closed form does not name and a `generic_ode` does."""
    ledger = source.ledger
    individuals = {name for name, _ in source.individuals}
    meta_props = meta.get("properties", {})
    component_id = meta.get("id", "PK")

    # --- doses
    dosed: dict[str, list[Any]] = {}
    for dose in source.doses:
        dosed.setdefault(dose.compartment, []).append(dose)
    if administration_ids:
        unknown = sorted(set(administration_ids) - set(dosed))
        if unknown:
            raise Refusal("administration_ids", f"administration_ids names {unknown}, which receive no dose")
        for name, admid in administration_ids.items():
            if len(dosed[name]) > 1:
                raise Refusal("administration_ids", f"{name} has several doses; one id cannot name them")
            dosed[name][0].admid = int(admid)
    if not dosed:
        raise Refusal("doses", "no compartment receives a dose; an undosed system has no route to declare")
    owners: dict[int, str] = {}
    for name, doses in dosed.items():
        for dose in doses:
            if owners.setdefault(dose.admid, name) != name:
                raise Refusal(
                    f"dose.{name}",
                    f"doses into {owners[dose.admid]} and {name} share administration ID {dose.admid}, so each "
                    "record would dose both; pass `administration_ids` if they are separate administrations",
                )

    def dose_values(name: str) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for i, dose in enumerate(dosed[name]):
            for slot, expression, kinds, columns in (
                ("rate", dose.rate, ("rate",), ("RATE",)),
                ("duration", dose.duration, ("duration",), ("DUR", "DURATION")),
            ):
                if expression is None or _is_event_column(model, expression, kinds, columns):
                    continue
                if len(dosed[name]) > 1:
                    raise Refusal(
                        f"dose.{name}[{i}]", f"{name} has several doses and one has the modelled {slot} {expression}"
                    )
                values[slot] = _value_source(expression, f"{slot}_{name}", individual)
            ledger.consume(f"dose.{name}[{i}]", f"components.{component_id}")
        if name in source.lags:
            values["lag"] = _value_source(source.lags[name], f"lag_{name}", individual)
            ledger.consume(f"lag_time.{name}", f"components.{component_id}.dose_values.lag")
        if name in source.bioavailabilities:
            values["bioavailability"] = _value_source(
                source.bioavailabilities[name], f"bioavailability_{name}", individual
            )
            ledger.consume(f"bioavailability.{name}", f"components.{component_id}.dose_values.bioavailability")
        return values

    values = {name: dose_values(name) for name in dosed}
    for feature, table in (("lag_time", source.lags), ("bioavailability", source.bioavailabilities)):
        for name in table:
            if name not in dosed:
                ledger.consume(f"{feature}.{name}", f"no dose enters {name}")
    intravenous = intravenous_compartment(set(source.flows), set(dosed)) if len(dosed) == 2 else source.central
    if len(dosed) > 2 or (len(dosed) == 2 and intravenous is None):
        raise Refusal(
            "doses",
            f"doses enter {sorted(dosed)}; a route set has one intravenous compartment and one "
            "extravascular compartment that empties towards it",
        )

    infused = {name: any(d.kind == "infusion" for d in doses) for name, doses in dosed.items()}
    prefer_mammillary = meta.get("kind") == "mammillary_linear" and not meta_props.get("peripherals")
    kernel = None
    reads_time = {name for name in time_names}
    for name, expression in source.individuals:  # in source order, so a dependency comes first
        if {s.name for s in expression.free_symbols} & reads_time:
            reads_time.add(name)
    bare = {amount: sympy.Dummy() for amount in source.states.values()}  # `A(t)` itself reads `t`
    in_time = any(
        {s.name for s in flow.xreplace(bare).free_symbols} & reads_time for flow in source.flows.values()
    )
    # No closed form has a coefficient that varies with time.
    if meta.get("kind") != "generic_ode" and not in_time and not (reads_amount and "kind" not in meta):
        kernel = _closed_form(source, individuals, prefer_mammillary, volume_hint)
    if kernel is not None:
        kernel = _with_closed_form_dosing(kernel, dosed, infused, values)

    entries: list[dict[str, str]] = []
    if kernel is not None:
        properties, state_names, volume = kernel.properties, kernel.state_names, kernel.volume
        kind = kernel.kind
        construct = {"one_compartment_linear": "one_compartment_linear_pk", "mammillary_linear": "mammillary_linear_pk"}
        entries.append(
            {
                "construct": construct.get(kind, f"{kind}_pk"),
                "class": "exact",
                "explanation": f"every flow and dose of the source system is the `{kind}` kernel's",
            }
        )
    else:
        kind = "generic_ode"
        properties = _generic_ode(source, known, omega_names, meta, dosed, values, intravenous)
        state_names, volume = {name: name for name in source.states}, None
        entries.append(
            {
                "construct": "component.generic_ode",
                "class": "exact",
                "explanation": f"the source's {len(source.states)} differential equations, written as they are",
            }
        )
    for start, end in source.flows:
        ledger.consume(f"flow.{start}.{end or 'output'}", f"components.{component_id}")
    for name in source.inputs:
        ledger.consume(f"zero_order_input.{name}", f"components.{component_id}.derivatives")

    initial: dict[str, Any] = {}
    for name, expression in source.initials.items():
        ledger.consume(f"initial_condition.{name}", f"components.{component_id}.initial_state")
        if expression != 0:
            initial[state_names[name]] = _value_source(expression, f"initial_{name}", individual)
    if initial:
        properties["initial_state"] = initial
    if meta_props.get("state_units") and set(meta_props["state_units"]) <= set(state_names.values()):
        properties["state_units"] = meta_props["state_units"]

    administration = [
        {
            "admid": dose.admid,
            "compartment": name,
            # What an event record must say to reach this compartment: a directly dosed `generic_ode`
            # takes `iv` whatever the compartment is.
            "administration": "extravascular"
            if name != intravenous and (len(dosed) == 2 or kind != "generic_ode")
            else "iv",
            "dose": dose.kind,
        }
        for name, doses in dosed.items()
        for dose in doses
    ]
    return Structure(
        ComponentIR(kind=kind, id=component_id, properties=properties), state_names, volume,
        next(iter(values.values())) if len(dosed) == 1 else {}, administration, entries,
    )


def _value_source(expression: sympy.Expr, slot: str, individual: Callable[[str, sympy.Expr], str]) -> dict[str, Any]:
    if expression.is_number:
        return {"source": "literal", "value": float(expression)}
    return {"source": "individual", "id": individual(slot, expression)}


def _with_closed_form_dosing(
    kernel: _Kernel, dosed: dict[str, list[Any]], infused: dict[str, bool], values: dict[str, dict[str, Any]]
) -> _Kernel | None:
    """The kernel with its doses, or `None` where only `generic_ode` states them."""
    central, depot = kernel.central, kernel.depot
    if any(name not in (central, depot) for name in dosed) or (depot in infused and infused[depot]):
        return None
    if depot is not None and depot not in dosed and kernel.kind != "one_compartment_linear":
        return None
    p = kernel.properties
    if len(dosed) == 2 or (depot is not None and depot not in dosed):
        if kernel.kind != "one_compartment_linear" or depot not in dosed:
            return None
        rate = p.pop("absorption_rate")
        p["routes"] = {
            "iv": {**({"dose_values": values[central]} if values[central] else {})},
            "extravascular": {"absorption_rate": rate, **({"dose_values": values[depot]} if values[depot] else {})},
        }
        return kernel
    name = next(iter(dosed))
    route = "infusion" if infused[name] else "iv_bolus"
    if kernel.kind == "mammillary_linear":
        ka = p.pop("absorption_rate", None)
        p_dosing = (
            {"mode": "direct", "route": route}
            if ka is None
            else {"mode": "depot", "depots": [{"rate_constant": ka, "dosing": "bolus", "dose_fraction": None}]}
        )
        kernel.properties = p = {"dosing": p_dosing, **p}
    elif kernel.kind == "one_compartment_linear":
        # The nonlinear kernels declare no route: the event record alone says bolus or infusion.
        kernel.properties = {
            "administration": "extravascular_first_order" if name == depot else route, **p
        }
    return kernel


def _generic_ode(
    source: Source, known: Any, omega_names: dict[Any, Any], meta: dict[str, Any],
    dosed: dict[str, list[Any]], values: dict[str, dict[str, Any]], intravenous: str | None,
) -> dict[str, Any]:
    names = list(source.states)
    if len(dosed) == 1:
        target = next(iter(dosed))
        dosing: dict[str, Any] = {"mode": "direct", "dose_compartment": target}
    else:
        other = next(name for name in dosed if name != intravenous)
        into = values[intravenous]
        for name in dosed:
            extra = sorted(set(values[name]) - {"amount", "bioavailability"})
            if extra:
                raise Refusal(
                    f"dose.{name}",
                    f"the dose into {name} has a modelled {', '.join(extra)}, which a `generic_ode` route set "
                    "does not take",
                )
        dosing = {
            "mode": "routes",
            "iv": {"compartment": intravenous, **({"dose_values": into} if into else {})},
            "extravascular": {
                "kind": "direct", "compartment": other, **({"dose_values": values[other]} if values[other] else {})
            },
        }
    known = KnownSymbols(
        {**known, **{f"__state__{name}": {"op": "state", "id": name} for name in names}}, known.refusals
    )
    to_leaf = {amount: sympy.Symbol(f"__state__{name}") for name, amount in source.states.items()}
    derivatives = [sympy_to_mantra_ast(source.rhs[name].xreplace(to_leaf), known) for name in names]
    # Where the authored derivatives still are these equations, keep their node order.
    props = meta.get("properties", {})
    if meta.get("kind") == "generic_ode" and props.get("compartments") == names and len(props.get("derivatives", [])) == len(names):
        to_amount = {sympy.Symbol(name): amount for name, amount in source.states.items()}
        try:
            unchanged = all(
                sympy.simplify(mantra_ast_to_sympy(node, omega_names).xreplace(to_amount) - source.rhs[name]) == 0
                for node, name in zip(props["derivatives"], names)
            )
        except (ValueError, KeyError):
            unchanged = False
        if unchanged:
            derivatives = props["derivatives"]
    return {"compartments": names, "derivatives": derivatives, "dosing": dosing}
