"""What a PharmPy model holds, read in full before any of it is matched.

`read_source` resolves the statements to a form with no hidden order (a symbol assigned twice has
its earlier value folded into its readers, and everything after the ODE system is written in the
states and the pre-ODE symbols) and enters every feature that can change a prediction, a variance or
a binding in a `Ledger`. The importer marks a feature consumed by the target that states it; one
that is left over refuses the import with its original expression. That rule, and not the list of
shapes the importer happens to match, is what stops an unread feature from being dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import sympy
from pharmpy.model import Infusion, Model, output

from .errors import Refusal


def to_sympy(value: Any) -> sympy.Expr:
    return sympy.sympify(value._sympy_() if hasattr(value, "_sympy_") else value)


@dataclass
class Ledger:
    """Every source feature, and the target that states it."""

    features: dict[str, str] = field(default_factory=dict)
    consumed: dict[str, str] = field(default_factory=dict)

    def enter(self, feature: str, expression: Any) -> None:
        self.features[feature] = str(expression)

    def consume(self, feature: str, target: str) -> None:
        if feature not in self.features:
            raise KeyError(f"{feature} was never entered")
        self.consumed[feature] = target

    def require_complete(self) -> None:
        left = [name for name in self.features if name not in self.consumed]
        if left:
            raise Refusal(
                left[0],
                "the source holds features this import does not translate: "
                + "; ".join(f"{name} = {self.features[name]}" for name in left),
            )

    def rows(self) -> list[dict[str, str]]:
        return [
            {"feature": name, "source": text, "target": self.consumed.get(name, "")}
            for name, text in self.features.items()
        ]


@dataclass
class Dose:
    compartment: str
    admid: int
    kind: str  # "bolus" or "infusion"
    rate: sympy.Expr | None
    duration: sympy.Expr | None


@dataclass
class DependentVariable:
    symbol: str
    dvid: int
    expression: sympy.Expr


@dataclass
class Source:
    individuals: list[tuple[str, sympy.Expr]]
    states: dict[str, sympy.Expr]  # compartment name -> A_<name>(t)
    rhs: dict[str, sympy.Expr]
    flows: dict[tuple[str, str | None], sympy.Expr]  # (from, to), `None` for elimination
    inputs: dict[str, sympy.Expr]
    doses: list[Dose]
    lags: dict[str, sympy.Expr]
    bioavailabilities: dict[str, sympy.Expr]
    initials: dict[str, sympy.Expr]
    dependents: list[DependentVariable]
    ledger: Ledger
    not_transferred: list[dict[str, str]]

    @property
    def central(self) -> str | None:
        return central_compartment(set(self.flows))


def central_compartment(flows: set[tuple[str, str | None]]) -> str | None:
    """The one compartment that is eliminated from, whatever it is called; `None` where there is
    none or several."""
    eliminated = [start for start, end in flows if end is None]
    return eliminated[0] if len(eliminated) == 1 else None


def compartment_flows(system: Any) -> set[tuple[str, str | None]]:
    """The nonzero flows of a PharmPy system by compartment name, `None` for the output."""
    names = list(system.compartment_names)
    compartments = {name: system.find_compartment(name) for name in names}
    flows = {
        (a, b) for a in names for b in names if a != b and system.get_flow(compartments[a], compartments[b]) != 0
    }
    return flows | {(a, None) for a in names if system.get_flow(compartments[a], output) != 0}


def intravenous_compartment(flows: set[tuple[str, str | None]], dosed: set[str]) -> str | None:
    """Of two dosed compartments, the one the other's amount reaches and that does not lead back;
    `None` where the flows do not say."""

    def reaches(start: str) -> set[str]:
        seen: set[str] = set()
        ahead = [start]
        while ahead:
            here = ahead.pop()
            for a, b in flows:
                if a == here and b is not None and b not in seen:
                    seen.add(b)
                    ahead.append(b)
        return seen

    fed = [name for name in dosed if any(name in reaches(other) for other in dosed - {name})]
    return fed[0] if len(fed) == 1 else None


def _is_state(node: sympy.Basic) -> bool:
    return isinstance(node, sympy.core.function.AppliedUndef) and node.func.__name__.startswith("A_")


def state_reads(expression: sympy.Expr) -> set[sympy.Expr]:
    return {node for node in expression.atoms(sympy.core.function.AppliedUndef) if _is_state(node)}


def single_assignments(
    statements: list[tuple[sympy.Expr, sympy.Expr]],
) -> list[tuple[sympy.Expr, sympy.Expr]]:
    """The statements with each symbol assigned once: every definition but the last is folded into
    the statements that read it while it held."""
    last = {symbol: i for i, (symbol, _) in enumerate(statements)}
    held: dict[sympy.Expr, sympy.Expr] = {}
    result = []
    for i, (symbol, expression) in enumerate(statements):
        expression = expression.xreplace(held)
        if last[symbol] == i:
            held.pop(symbol, None)
            result.append((symbol, expression))
        else:
            held[symbol] = expression
    return result


def analysis_items(model: Model) -> list[dict[str, str]]:
    """What the source says about running an analysis. None of it is part of a model package."""
    items: list[dict[str, str]] = []
    reason = "an analysis request, not part of a model package; declare it to MANTRA separately"
    for i, step in enumerate(getattr(model, "execution_steps", None) or ()):
        described = ", ".join(f"{k}={v}" for k, v in step.to_dict().items() if v not in (None, (), {}, []))
        items.append({"item": f"execution_steps[{i}]", "source": described, "reason": reason})
    if getattr(model, "initial_individual_estimates", None) is not None:
        items.append({"item": "initial_individual_estimates", "source": "present", "reason": reason})
    ode = model.statements.ode_system
    solver = getattr(ode, "solver", None) or getattr(model, "ode_solver", None)
    if solver:
        items.append({"item": "ode_solver", "source": str(solver), "reason": "runtime policy"})
    try:
        dataset = model.dataset
    except Exception:  # a control stream whose data file is absent
        dataset = None
    path = getattr(model.datainfo, "path", None)
    if dataset is not None or path is not None:
        items.append(
            {
                "item": "dataset",
                "source": f"{path if path is not None else 'in memory'}"
                + (f", {len(dataset)} rows" if dataset is not None else ", not read"),
                "reason": "data are bound separately (`propose-binding`)",
            }
        )
    items += _control_stream_items(model)
    return items


def _control_stream_items(model: Model) -> list[dict[str, str]]:
    """Records of a NONMEM control stream that PharmPy keeps as text and its model object lacks."""
    stream = getattr(getattr(model, "internals", None), "control_stream", None)
    if stream is None:
        return []
    items = []
    for record in getattr(stream, "records", ()):
        name = getattr(record, "name", None)
        if name in _REFUSED_RECORDS:
            raise Refusal(
                f"control_stream.{name}",
                f"the control stream has a ${name} record, which PharmPy's model object does not hold: "
                f"{str(record).strip()}",
            )
        if name in ("TABLE", "ETAS", "PHIS", "MSFI", "SCATTERPLOT", "WARNINGS", "SIZES"):
            items.append(
                {
                    "item": f"control_stream.{name}",
                    "source": " ".join(str(record).split()),
                    "reason": "output or run control, not part of a model package",
                }
            )
    return items


# Records that change the model or its objective and that no PharmPy model attribute carries.
_REFUSED_RECORDS = {
    "MIX", "PRIOR", "THETAP", "THETAPV", "OMEGAP", "OMEGAPD", "SIGMAP", "SIGMAPD", "LEVEL",
    "INFN", "AES", "AESINITIAL", "CONTR", "MIXTURE", "ANNEAL",
}


def read_source(model: Model, before: list[Any], reads_metadata: set[str]) -> Source:
    """The model's structure with every feature entered in the ledger.

    `before` is the pre-ODE statements after inter-occasion variability was taken out of them;
    `reads_metadata` names individual parameters MANTRA itself authored, whose constants stay.
    """
    ledger = Ledger()
    system = model.statements.ode_system
    if system is None:
        raise Refusal(
            "statements.ode_system",
            "the model has no compartmental system (a closed-form, `$PRED`-only or linearized model); "
            "a MANTRA package needs a structural component",
        )
    names = list(system.compartment_names)
    states: dict[str, sympy.Expr] = {}
    rhs: dict[str, sympy.Expr] = {}
    amounts = {to_sympy(system.find_compartment(name).amount): name for name in names}
    for equation in system.eqs:
        left, right = to_sympy(equation.lhs), to_sympy(equation.rhs)
        amount = left.args[0] if isinstance(left, sympy.Derivative) else None
        name = amounts.get(amount)
        if name is None:
            raise Refusal("ode_system", f"equation {equation} is not the derivative of a compartment")
        states[name] = amount
        rhs[name] = right
    missing = [name for name in names if name not in rhs]
    if missing:
        raise Refusal("ode_system", f"compartments {missing} have no differential equation")
    states = {name: states[name] for name in names}
    rhs = {name: rhs[name] for name in names}

    # Pre-ODE statements: initial amounts, state-dependent helpers, constants and the rest.
    initials: dict[str, sympy.Expr] = {}
    pairs: list[tuple[sympy.Expr, sympy.Expr]] = []
    for statement in before:
        symbol, expression = to_sympy(statement.symbol), to_sympy(statement.expression)
        pairs.append((symbol, expression))
    helpers: dict[sympy.Expr, sympy.Expr] = {}
    individuals: list[tuple[str, sympy.Expr]] = []
    for symbol, expression in single_assignments(pairs):
        expression = expression.xreplace(helpers)
        if _is_state(symbol):
            name = symbol.func.__name__[2:]
            if symbol.args[0] != 0 or name not in states:
                raise Refusal(f"statements.{symbol}", f"{symbol} = {expression} is not an initial amount")
            initials[name] = expression
            ledger.enter(f"initial_condition.{name}", expression)
            continue
        constant = expression.is_number and symbol.name not in reads_metadata
        if state_reads(expression) or constant:
            helpers[symbol] = expression
            continue
        individuals.append((symbol.name, expression))
        ledger.enter(f"statements.{symbol.name}", expression)
    initials = {k: v.xreplace(helpers) for k, v in initials.items()}
    rhs = {k: v.xreplace(helpers) for k, v in rhs.items()}

    flows: dict[tuple[str, str | None], sympy.Expr] = {}
    inputs: dict[str, sympy.Expr] = {}
    doses: list[Dose] = []
    lags: dict[str, sympy.Expr] = {}
    fractions: dict[str, sympy.Expr] = {}
    for name in names:
        compartment = system.find_compartment(name)
        for other in names:
            if other != name:
                flow = to_sympy(system.get_flow(compartment, system.find_compartment(other)))
                if flow != 0:
                    flows[(name, other)] = flow.xreplace(helpers)
                    ledger.enter(f"flow.{name}.{other}", flow)
        flow = to_sympy(system.get_flow(compartment, output))
        if flow != 0:
            flows[(name, None)] = flow.xreplace(helpers)
            ledger.enter(f"flow.{name}.output", flow)
        inflow = to_sympy(compartment.input)
        if inflow != 0:
            inputs[name] = inflow.xreplace(helpers)
            ledger.enter(f"zero_order_input.{name}", inflow)
        for i, dose in enumerate(compartment.doses):
            kind = "infusion" if isinstance(dose, Infusion) else "bolus"
            amount = to_sympy(dose.amount)
            if not _is_dose_column(model, amount):
                raise Refusal(
                    f"dose.{name}[{i}].amount",
                    f"the dose into {name} has amount {amount}, which is not the dataset's dose column",
                )
            rate = duration = None
            if kind == "infusion":
                rate = None if dose.rate is None else to_sympy(dose.rate).xreplace(helpers)
                duration = None if dose.duration is None else to_sympy(dose.duration).xreplace(helpers)
            doses.append(Dose(name, int(dose.admid), kind, rate, duration))
            ledger.enter(f"dose.{name}[{i}]", dose)
        lag, fraction = to_sympy(compartment.lag_time), to_sympy(compartment.bioavailability)
        if lag != 0:
            lags[name] = lag.xreplace(helpers)
            ledger.enter(f"lag_time.{name}", lag)
        if fraction != 1:
            fractions[name] = fraction.xreplace(helpers)
            ledger.enter(f"bioavailability.{name}", fraction)

    dependents, unread = _dependent_variables(model, helpers)
    for dependent in dependents:
        ledger.enter(f"dependent_variables.{dependent.symbol}", f"DVID {dependent.dvid}: {dependent.expression}")
    transformation = {str(k): to_sympy(v) for k, v in dict(model.observation_transformation).items()}
    for symbol, expression in transformation.items():
        if expression != sympy.Symbol(symbol):
            raise Refusal(
                f"observation_transformation.{symbol}",
                f"the observation {symbol} is transformed by {expression}; its Jacobian belongs to the "
                "likelihood, and no transform-both-sides law is inferred for it",
            )
    not_transferred = analysis_items(model) + unread
    return Source(
        individuals, states, rhs, flows, inputs, doses, lags, fractions, initials, dependents, ledger,
        not_transferred,
    )


def _is_dose_column(model: Model, amount: sympy.Expr) -> bool:
    if not amount.is_Symbol:
        return False
    for column in model.datainfo:
        if column.name == amount.name:
            return column.type in ("dose", "unknown")
    return amount.name == "AMT"


def _dependent_variables(
    model: Model, helpers: dict[sympy.Expr, sympy.Expr]
) -> tuple[list[DependentVariable], list[dict[str, str]]]:
    """Each dependent variable written in the states and the pre-ODE symbols, and the post-ODE
    statements none of them reads (table outputs such as a residual)."""
    env: dict[sympy.Expr, sympy.Expr] = dict(helpers)
    needs: dict[sympy.Expr, set[sympy.Expr]] = {}
    for statement in model.statements.after_odes:
        symbol, expression = to_sympy(statement.symbol), to_sympy(statement.expression)
        reads = {s for s in expression.free_symbols if s in needs}
        needs[symbol] = reads | set().union(set(), *(needs[s] for s in reads))
        env[symbol] = expression.xreplace(env)
    dependents = []
    read: set[sympy.Expr] = set()
    for symbol, dvid in model.dependent_variables.items():
        key = to_sympy(symbol)
        if key not in needs:
            raise Refusal(f"dependent_variables.{key}", f"dependent variable {key} has no assignment")
        read |= needs[key] | {key}
        dependents.append(DependentVariable(str(key), int(dvid), env[key]))
    if len({d.dvid for d in dependents}) != len(dependents):
        raise Refusal("dependent_variables", "two dependent variables share a DVID")
    dependents.sort(key=lambda d: d.dvid)
    unread = [
        {
            "item": f"statements.{symbol}",
            "source": str(env[symbol]),
            "reason": "no dependent variable reads it",
        }
        for symbol in needs
        if symbol not in read
    ]
    return dependents, unread
