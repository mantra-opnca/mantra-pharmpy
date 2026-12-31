"""The check of an imported package against the PharmPy model it came from.

It shares no code with the translation. The source side substitutes numbers into the model object's
own statements in their own order. The package side is a small interpreter of the package's JSON.
Both are evaluated at the same parameters, random effects, states, covariates and time, and compared
in every right-hand side, prediction, residual variance, dose quantity and initial amount. Then
`mantra inspect-model` compiles the package: a compiler accepts a wrong model as readily as a right
one, and this comparison does not say that MANTRA can run it, so neither replaces the other.
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import sympy
from pharmpy.model import Model

from . import units
from .accounting import central_compartment, compartment_flows, intravenous_compartment
from .errors import Refusal

POINTS = 4
TOLERANCE = 1e-9
_SEED = 20261227  # fixed, so a certificate is reproducible


class _Unusable(Exception):
    """A point outside the source's domain (a complex or infinite value)."""


def _number(expression: Any, env: dict[Any, Any]) -> float:
    expression = sympy.sympify(expression._sympy_() if hasattr(expression, "_sympy_") else expression)
    value = expression.xreplace(env)
    if not value.is_number:
        value = value.subs(env)
    value = value.doit().evalf(17)
    if not value.is_number:
        raise Refusal("verification", f"{expression} reads {sorted(map(str, value.free_symbols))}, which nothing defines")
    if not value.is_real or not value.is_finite:
        raise _Unusable(str(expression))
    return float(value)


# --- the package side -----------------------------------------------------------------------------

_UNARY = {
    "exp": math.exp, "log": math.log, "sqrt": math.sqrt, "abs": abs, "sin": math.sin, "cos": math.cos,
    "tan": math.tan, "asin": math.asin, "acos": math.acos, "atan": math.atan, "sinh": math.sinh,
    "cosh": math.cosh, "tanh": math.tanh, "asinh": math.asinh, "acosh": math.acosh, "atanh": math.atanh,
    "negate": lambda x: -x,
}


class _Package:
    def __init__(self, package: dict[str, Any], values: dict[str, Any]) -> None:
        self.model = package["scientific_model"]
        self.values = values  # parameters, effects, covariates, states, time, omega
        self.definitions = {p["id"]: p["expression"] for p in self.model["individual_parameters"]}
        self.done: dict[str, float] = {}

    def individual(self, name: str) -> float:
        if name not in self.done:
            self.done[name] = self.evaluate(self.definitions[name])
        return self.done[name]

    def evaluate(self, node: dict[str, Any]) -> float:
        op, v = node["op"], self.values
        if op == "constant":
            return float(node["value"])
        if op == "individual":
            return self.individual(node["id"])
        if op in ("fixed", "random_effect", "covariate", "state"):
            return v[op][node["id"]]
        if op == "time":
            return v["time"]
        if op == "sigma":
            return v["fixed"][node["id"]] ** (2 if node["form"] == "variance" else 1)
        if op == "omega":
            cell = v["omega"][node["block"]]
            value = cell[node["row"], node["col"]]
            if node["form"] == "sd":
                r, c = cell[node["row"], node["row"]], cell[node["col"], node["col"]]
                return math.sqrt(value) if node["row"] == node["col"] else value / math.sqrt(r * c)
            return value
        if op == "add":
            return math.fsum(self.evaluate(a) for a in node["args"])
        if op == "multiply":
            return math.prod(self.evaluate(a) for a in node["args"])
        if op == "subtract":
            return self.evaluate(node["left"]) - self.evaluate(node["right"])
        if op == "divide":
            return self.evaluate(node["numerator"]) / self.evaluate(node["denominator"])
        if op == "pow":
            return self.evaluate(node["base"]) ** self.evaluate(node["exponent"])
        if op == "select":
            left, right = self.evaluate(node["lhs"]), self.evaluate(node["rhs"])
            holds = {"eq": left == right, "gt": left > right, "ge": left >= right}[node["cmp"]]
            return self.evaluate(node["then" if holds else "otherwise"])
        if op in _UNARY:
            return _UNARY[op](self.evaluate(node["arg"]))
        raise Refusal("verification", f"the emitted expression has the operator {op}, which the check does not read")

    def right_hand_sides(self) -> dict[str, float]:
        component = self.model["components"][0]
        kind, state = component["kind"], self.values["state"]
        value = self.individual
        if kind == "generic_ode":
            return {n: self.evaluate(d) for n, d in zip(component["compartments"], component["derivatives"])}
        a = state["central"]
        if kind == "one_compartment_michaelis_menten":
            return {"central": -value(component["vmax"]) * a / (value(component["km"]) + a)}
        if kind == "one_compartment_zero_order_elimination":
            return {"central": -value(component["k0"])}
        if kind == "one_compartment_linear":
            out = {"central": -value(component["clearance"]) / value(component["volume"]) * a}
            rate = component.get("absorption_rate") or (component.get("routes", {}).get("extravascular") or {}).get("absorption_rate")
            if rate:
                out["depot"] = -value(rate) * state["depot"]
                out["central"] += value(rate) * state["depot"]
            return out
        if kind == "mammillary_linear":
            volume = value(component["central_volume"])
            out = {"central": -value(component["central_clearance"]) / volume * a}
            for i, p in enumerate(component["peripherals"], start=1):
                q, v2, amount = value(p["clearance"]), value(p["volume"]), state[f"peripheral_{i}"]
                out[f"peripheral_{i}"] = q / volume * a - q / v2 * amount
                out["central"] -= out[f"peripheral_{i}"]
            for i, d in enumerate(component["dosing"].get("depots", []), start=1):
                flow = value(d["rate_constant"]) * state[f"depot_{i}"]
                out[f"depot_{i}"] = -flow
                out["central"] += flow
            return out
        raise Refusal("verification", f"the check does not read the component kind {kind}")

    def prediction(self, endpoint: dict[str, Any]) -> float:
        prediction, component = endpoint["prediction"], self.model["components"][0]
        state = self.values["state"]
        if prediction == "central_amount":
            return state["central"]
        if prediction == "central_concentration":
            return state["central"] / self.individual(component.get("volume") or component["central_volume"])
        if "compartment" in prediction:
            name = prediction["compartment"]["id"]
            return state[name] if name in state else state[name.lower()]
        port = next(o for o in self.model["interface"]["outputs"] if o["id"] == prediction["output"]["id"])
        return self.evaluate(port["expression"])

    def variance(self, endpoint: dict[str, Any], f: float) -> float:
        law, sd = endpoint["likelihood"], self.values["fixed"]
        if law["kind"] == "log_normal":
            return sd[law["sigma_log"]] ** 2
        total = sd[law["sigma_add"]] ** 2 if "sigma_add" in law else 0.0
        return total + ((sd[law["sigma_prop"]] * f) ** 2 if "sigma_prop" in law else 0.0)

    def dose_values(self) -> dict[str, dict[str, float]]:
        """Every modelled dose quantity, by the route's compartment kind (`iv` or `extravascular`,
        or `all` where the component has one route)."""
        component = self.model["components"][0]
        routes = component.get("routes") or (
            component["dosing"] if component.get("dosing", {}).get("mode") == "routes" else None
        )
        if routes is None:
            return {"all": self._sources(self.model.get("dose_values", {}))}
        return {r: self._sources(routes[r].get("dose_values", {})) for r in ("iv", "extravascular") if r in routes}

    def _sources(self, block: dict[str, Any]) -> dict[str, float]:
        return {
            slot: s["value"] if s["source"] == "literal" else self.individual(s["id"]) for slot, s in block.items()
        }


# --- the comparison -------------------------------------------------------------------------------


def _agree(construct: str, source: float, package: float, scale: float = 0.0) -> None:
    if not abs(source - package) <= TOLERANCE * max(abs(source), abs(package), scale, 1e-300):
        raise Refusal(
            construct,
            f"the translated package disagrees with its source in {construct}: {source!r} in the source, "
            f"{package!r} in the package",
        )


def _comparison_constants(model: Model) -> dict[str, list[float]]:
    """The numbers each symbol is compared with, so the points fall on both sides of a branch."""
    found: dict[str, set[float]] = {}
    for statement in model.statements:
        expression = getattr(statement, "expression", None)
        if expression is None:
            continue
        for relation in expression._sympy_().atoms(sympy.core.relational.Relational):
            for side, other in (relation.args, relation.args[::-1]):
                if side.is_Symbol and other.is_number:
                    found.setdefault(side.name, set()).update((float(other), float(other) - 1.0, float(other) + 1.0))
    return {name: sorted(values) for name, values in found.items()}


def _draw_parameter(rng: random.Random, p: Any) -> float:
    value = float(p.init)
    lower = -math.inf if p.lower is None else float(p.lower)
    upper = math.inf if p.upper is None else float(p.upper)
    moved = value * rng.uniform(0.8, 1.25) if value != 0 else rng.uniform(0.01, 0.05)
    lower = -math.inf if math.isnan(lower) else lower
    upper = math.inf if math.isnan(upper) else upper
    return moved if lower < moved < upper else value


def verify_package(
    model: Model,
    package: dict[str, Any],
    *,
    variances: set[str],
    state_names: dict[str, str],
    occasions: dict[str, Any] | None,
    administration_ids: dict[str, int] | None,
    added: dict[str, str],
    compile_package: bool,
) -> dict[str, Any]:
    """Raise `Refusal` at the first disagreement; otherwise the verification record."""
    rng = random.Random(_SEED)
    usable = attempts = 0
    while usable < POINTS and attempts < 8 * POINTS:
        attempts += 1
        try:
            _compare_at(rng, model, package, variances, state_names, occasions, attempts)
            usable += 1
        except (_Unusable, OverflowError, ZeroDivisionError):
            continue
    if usable < POINTS:
        raise Refusal("verification", f"only {usable} of {attempts} points were inside the source's domain")
    record: dict[str, Any] = {
        "points": usable,
        "relative_tolerance": TOLERANCE,
        "compared": ["derivatives", "predictions", "residual_variances", "dose_values", "initial_amounts"],
        "added_individual_parameters": added,
        "compiled": None,
    }
    if not compile_package:
        record["compile_note"] = "not compiled: the package has a missing unit"
        return record
    ok, message = compile_check(json.dumps(package, sort_keys=True))
    if ok is False:
        raise Refusal("verification.compile", f"`mantra inspect-model` refuses the translated package: {message}")
    record["compiled"] = ok
    if ok is None:
        record["compile_note"] = message
    return record


def _compare_at(
    rng: random.Random, model: Model, package: dict[str, Any], variances: set[str],
    state_names: dict[str, str], occasions: dict[str, Any] | None, draw: int,
) -> None:
    scientific = package["scientific_model"]
    system = model.statements.ode_system
    env: dict[Any, Any] = {}

    def put(name: Any, value: float) -> None:
        env[sympy.Symbol(name) if isinstance(name, str) else name] = sympy.Float(value, 17)

    held = {p.name for p in model.parameters if p.name in _covariance_symbols(model)}
    fixed: dict[str, float] = {}
    for p in model.parameters:
        value = float(p.init) if p.name in held or p.fix else _draw_parameter(rng, p)
        put(p.name, value)
        fixed[p.name] = math.sqrt(value) if p.name in variances else value
    effects = {name: rng.gauss(0.0, 0.3) for name in model.random_variables.etas.names}
    for name, value in effects.items():
        put(name, value)
    if occasions is not None:
        binding = occasions["occasion_binding"]
        levels = binding["categories"]
        k = draw % len(levels)
        from .iov import category_sympy_literal

        env[sympy.Symbol(binding["column"])] = category_sympy_literal(levels[k])
        effects.update({effect: effects[etas[k]] for effect, etas in occasions["slices"].items()})
    constants = _comparison_constants(model)
    time = rng.uniform(0.5, 30.0)
    put(system.t._sympy_() if hasattr(system.t, "_sympy_") else str(system.t), time)
    covariates = {}
    try:
        idv = model.datainfo.idv_column.name
    except (IndexError, KeyError, ValueError):
        idv = None
    for column in model.datainfo:
        symbol = sympy.Symbol(column.name)
        if symbol in env:
            continue
        value = time if column.name == idv else rng.uniform(1.0, 80.0)
        if column.name in constants and column.name != idv and rng.random() < 0.8:
            value = rng.choice(constants[column.name])
        put(symbol, value)
        covariates[column.name] = value
    states = {}
    for name in system.compartment_names:
        amount = system.find_compartment(name).amount._sympy_()
        states[name] = rng.uniform(5.0, 100.0)
        put(amount, states[name])

    initials = {}
    for statement in model.statements.before_odes:
        symbol = statement.symbol._sympy_()
        value = _number(statement.expression, env)
        if symbol.is_Symbol:
            put(symbol, value)
        else:
            initials[symbol.func.__name__[2:]] = value

    omega = {}
    for block in scientific["random_effects"]:
        matrix = block.get("covariance")
        if matrix is None:
            lower = block["covariance_cholesky"]
            matrix = [[sum(a * b for a, b in zip(r, c)) for c in lower] for r in lower]
        omega[block["id"]] = {
            (a, b): matrix[i][j] for i, a in enumerate(block["effects"]) for j, b in enumerate(block["effects"])
        }
    translated = _Package(
        package,
        {
            "fixed": fixed, "random_effect": effects, "covariate": covariates, "time": time, "omega": omega,
            "state": {state_names[name]: value for name, value in states.items()},
        },
    )

    # Derivatives
    theirs = translated.right_hand_sides()
    if set(theirs) != set(state_names.values()):
        raise Refusal("components", "the translated component has other states than its source")
    for equation in system.eqs:
        name = equation.lhs._sympy_().args[0].func.__name__[2:]
        terms = sympy.Add.make_args(sympy.expand(equation.rhs._sympy_()))
        scale = max(abs(_number(term, env)) for term in terms)
        _agree(f"derivative.{name}", _number(equation.rhs, env), theirs[state_names[name]], scale)

    # Predictions and residual variances, read off the dependent variable itself
    epsilons = {name: _epsilon_variance(model, name, env) for name in model.random_variables.epsilons.names}
    dependents = sorted(model.dependent_variables.items(), key=lambda item: item[1])
    for (symbol, _), endpoint in zip(dependents, scientific["endpoints"], strict=True):
        def y(**moved: float) -> float:
            local = dict(env)
            for name in epsilons:
                local[sympy.Symbol(name)] = sympy.Float(moved.get(name, 0.0), 17)
            for statement in model.statements.after_odes:
                local[statement.symbol._sympy_()] = sympy.Float(_number(statement.expression, local), 17)
            return float(local[sympy.Symbol(str(symbol))])

        f = y()
        _agree(f"prediction.{endpoint['id']}", f, translated.prediction(endpoint))
        logarithmic = endpoint["likelihood"]["kind"] == "log_normal"
        step, total = 0.5, 0.0
        for name, variance in epsilons.items():
            up, down = y(**{name: step}), y(**{name: -step})
            if logarithmic:
                up, down, centre = math.log(up), math.log(down), math.log(f)
            else:
                centre = f
            _agree(f"residual_linearity.{endpoint['id']}", up + down, 2 * centre, abs(up - down))
            total += ((up - down) / (2 * step)) ** 2 * variance
        _agree(f"residual_variance.{endpoint['id']}", total, translated.variance(endpoint, f))

    # Dose quantities and initial amounts
    modelled = translated.dose_values()
    dosed = [n for n in system.compartment_names if system.find_compartment(n).doses]
    columns = {column.name for column in model.datainfo} | {"RATE", "DUR", "DURATION", "AMT"}
    flows = compartment_flows(system)
    intravenous = intravenous_compartment(flows, set(dosed)) if len(dosed) == 2 else central_compartment(flows)
    for name in dosed:
        compartment = system.find_compartment(name)
        route = "all" if "all" in modelled else ("iv" if name == intravenous else "extravascular")
        block = modelled[route]
        _agree(f"lag_time.{name}", _number(compartment.lag_time, env), block.get("lag", 0.0))
        _agree(f"bioavailability.{name}", _number(compartment.bioavailability, env), block.get("bioavailability", 1.0))
        for slot in ("rate", "duration"):
            stated = [getattr(d, slot, None) for d in compartment.doses]
            stated = [s for s in stated if s is not None and str(s) not in columns]
            if bool(stated) != (slot in block):
                raise Refusal(f"dose.{name}.{slot}", f"the dose {slot} into {name} is lost or invented in translation")
            for expression in stated:
                _agree(f"dose.{name}.{slot}", _number(expression, env), block[slot])
    declared = scientific["components"][0].get("initial_state", {})
    initial = translated._sources(declared)
    for name in system.compartment_names:
        _agree(f"initial_amount.{name}", initials.get(name, 0.0), initial.get(state_names[name], 0.0))


def _covariance_symbols(model: Model) -> set[str]:
    names: set[str] = set()
    for dist in model.random_variables.etas:
        variance = dist.variance
        names |= {str(s) for s in getattr(variance, "free_symbols", ())}
    return names


def _epsilon_variance(model: Model, name: str, env: dict[Any, Any]) -> float:
    return _number(model.random_variables[name].variance, env)


@lru_cache(maxsize=256)
def compile_check(package: str) -> tuple[bool | None, str]:
    """`(True, "")`, `(False, the compiler's message)`, or `(None, why)` with no `mantra` to ask."""
    try:
        command = units._command()
    except units.UnitEngineUnavailable as error:
        return None, f"not compiled: {error}"
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model.json"
        path.write_bytes(package.encode())
        try:
            done = subprocess.run([*command, "inspect-model", str(path)], capture_output=True, text=True, encoding="utf-8")
        except OSError as error:
            return None, f"not compiled: {error}"
    return (True, "") if done.returncode == 0 else (False, done.stderr.strip())
