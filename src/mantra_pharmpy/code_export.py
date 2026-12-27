"""NONMEM, nlmixr2 and rxode2 text of a MANTRA package, written by PharmPy's own writers.

NONMEM text is read back and its equations, doses, parameters and Omega must be the package's, or it is
refused. This module cannot
run R, so nlmixr2 and rxode2 text is returned as `not_checked`. The text holds the model alone: the
dataset is a placeholder name, and no estimation step is written, because the package states none.
"""

from __future__ import annotations

import random
import re
from typing import Any

import pharmpy
import pharmpy.modeling as pm
import sympy
from pharmpy.model import Bolus, CompartmentalSystem, CompartmentalSystemBuilder, Infusion, Model

from .errors import Refusal, TranslationRefused
from .from_pharmpy import from_pharmpy
from .to_pharmpy import to_pharmpy
from .version import ADAPTER, ADAPTER_VERSION

TARGETS = {"nonmem": "nonmem", "nlmixr": "nlmixr", "rxode": "rxode"}


def export_code(
    package: dict[str, Any], target: str, held_request: dict[str, Any] | None = None, **export_options: Any
) -> tuple[str, dict[str, Any]]:
    """The model as `target` text and a report with the name of every renamed parameter.

    `export_options` go to `to_pharmpy` (the occasion arguments).
    """
    if target not in TARGETS:
        raise ValueError(f"target is one of {sorted(TARGETS)}, not {target!r}")
    model, certificate = to_pharmpy(package, held_request=held_request, **export_options)
    report: dict[str, Any] = {
        "schema_version": "mantra-pharmpy.code-export/v1",
        "adapter": ADAPTER,
        "adapter_version": ADAPTER_VERSION,
        "pharmpy_version": pharmpy.__version__,
        "target": target,
        "status": "refused",
        "parameter_names": {},
        "notes": ["the dataset name is a placeholder", "no estimation step is written: the package states none"],
        "translation": certificate,
    }
    try:
        code = _write(model, target, report)
        if target == "nonmem":
            _read_back(code, package, model, report)
            report["status"] = "read_back"
            report["notes"].append("read back and compared as a model; NONMEM itself was not run")
        else:
            report["status"] = "not_checked"
            report["notes"].append("the text was not run in R")
    except Refusal as refusal:
        report["refusal"] = {"construct": refusal.construct, "explanation": str(refusal)}
        raise TranslationRefused(f"{refusal.construct}: {refusal}", report) from refusal
    return code, report


def _write(model: Model, target: str, report: dict[str, Any]) -> str:
    # A parameter named CL would be read as the PK variable CL the writer assigns.
    names = {p.name: f"POP_{re.sub('[^A-Za-z0-9_]', '_', p.name)}" for p in model.parameters}
    everything = [*names.values(), *(s.symbol.name for s in model.statements if hasattr(s, "symbol"))]
    folded = {n.upper() for n in everything}
    if len({*names.values()}) != len(names) or len(folded) != len(set(everything)):
        raise Refusal("names", "two names differ only in case or punctuation, which the target does not keep apart")
    report["parameter_names"] = names
    # The description carries the package's metadata for the adapter; generated code has no place for it.
    model = pm.rename_symbols(model.replace(name="mantra_model", description=""), names)
    if target != "nonmem":
        model = _rate_from_the_dose_record(model, report)
    try:
        code = pm.convert_model(model, TARGETS[target]).code
    except Exception as error:  # PharmPy raises whatever its writer trips on
        raise Refusal(f"{target} writer", f"PharmPy cannot write this model: {type(error).__name__}: {error}") from error
    # PharmPy adds an estimation or simulation call of its own choosing.
    code = re.sub(r"\n+fit <- .*\Z", "\n", code, flags=re.DOTALL)
    left = [n for n in model.random_variables.epsilons.names if re.search(rf"\b{re.escape(n)}\b", code)]
    if target == "nlmixr" and left:
        raise Refusal("residual error", f"PharmPy's nlmixr writer leaves {', '.join(left)} undefined for this error model")
    if "MANTRA-METADATA" in code:
        raise Refusal("metadata", "the generated text holds adapter metadata")
    return code


def _rate_from_the_dose_record(model: Model, report: dict[str, Any]) -> Model:
    """In R a dose record's own `rate` makes the infusion; PharmPy's `rate(cmt) = RATE` would read a
    column named `RATE` as a covariate and apply only to records coded `rate = -1`."""
    system = model.statements.ode_system
    if not isinstance(system, CompartmentalSystem):
        return model
    builder = CompartmentalSystemBuilder(system)
    changed = False
    for name in system.compartment_names:
        compartment = system.find_compartment(name)
        doses = compartment.doses if compartment else ()
        if any(isinstance(d, Infusion) and str(d.rate) == "RATE" for d in doses):
            builder.set_dose(
                compartment,
                tuple(Bolus.create(d.amount, admid=d.admid) if isinstance(d, Infusion) and str(d.rate) == "RATE" else d
                      for d in doses),
            )
            changed = True
    if not changed:
        return model
    report["notes"].append("an infusion's rate or duration is the dose record's own `rate` or `dur`")
    statements = model.statements
    return model.replace(statements=statements.before_odes + CompartmentalSystem(builder) + statements.after_odes)


def _read_back(code: str, package: dict[str, Any], source: Model, report: dict[str, Any]) -> None:
    """The text must hold the package's parameters and equations. Whether the importer also takes it
    is reported: it refuses one `Y` that selects among several errors by DVID."""
    scientific = package["scientific_model"]
    names = report["parameter_names"]
    units = {names[p["id"]]: p["unit"] for p in scientific["parameters"]}
    units |= {p["id"].upper(): p["unit"] for p in scientific["individual_parameters"]}
    symbols = {i: u["symbol"] if isinstance(u, dict) else u for i, u in units.items()}
    again = Model.parse_model_from_string(code)
    wanted = {names[p.name]: _value(p) for p in source.parameters}
    found = {p.name: _value(p) for p in again.parameters}
    if found != wanted:
        raise Refusal("read back", f"the text's parameters are {found}, the package's {wanted}")
    difference = _structural_difference(source, again, names)
    if difference:
        raise Refusal("read back", difference)
    # The writer names its PK variables itself (`CL = CL_I`); such a copy has the unit of what it copies.
    for statement in again.statements.before_odes:
        copied = str(statement.expression)
        if copied in symbols:
            symbols.setdefault(statement.symbol.name, symbols[copied])
    try:
        _, imported = from_pharmpy(again, unit_overrides=symbols)
        why = [f"{e['construct']}: {e['explanation']}" for e in imported["entries"] if e["class"] == "unsupported"]
        report["read_back"] = {"import": imported["status"], **({"reason": "; ".join(why)} if why else {})}
    except TranslationRefused as refused:
        report["read_back"] = {"import": "refused", "reason": str(refused)}


def _value(parameter: Any) -> tuple[Any, ...]:
    if parameter.fix:
        return float(parameter.init), "held"

    # NONMEM writes an infinite bound as 1000000.
    def bound(x: Any) -> float:
        return float("inf") * (1 if x > 0 else -1) if abs(float(x)) >= 1e6 else float(x)

    return float(parameter.init), bound(parameter.lower), bound(parameter.upper)


def _structural_difference(source: Model, again: Model, names: dict[str, str]) -> str | None:
    """Both models at the same numbers: rates, doses, `Y` and its response to each epsilon, and Omega."""

    def sym(x: Any) -> Any:
        return sympy.sympify(x._sympy_() if hasattr(x, "_sympy_") else x)

    def evaluate(model: Model, values: dict[str, float], states: list[float], eps: list[float], dvid: int) -> list[Any]:
        env = {sympy.Symbol(k): v for k, v in values.items()}
        env |= {sympy.Symbol(n): v for n, v in zip(model.random_variables.epsilons.names, eps)}
        system = model.statements.ode_system
        env[sym(system.t)] = env[sympy.Symbol("TIME")] = 1.5
        amounts = [sym(system.find_compartment(n).amount) for n in system.compartment_names]
        t = sym(system.t)
        plain = {a: sympy.Symbol(f"_state{i}") for i, a in enumerate(amounts)}
        env |= {s: v for s, v in zip(plain.values(), states)}
        out: list[Any] = []
        for statement in model.statements:
            if not hasattr(statement, "symbol"):
                rates = {sym(e.lhs).args[0]: sym(e.rhs) for e in system.eqs}
                out += [float(rates[a].xreplace(plain).subs(env)) for a in amounts]
                for name in system.compartment_names:
                    compartment = system.find_compartment(name)
                    out += [float(sym(compartment.lag_time).subs(env)), float(sym(compartment.bioavailability).subs(env))]
                    for dose in compartment.doses:
                        out += [type(dose).__name__, str(dose.amount)]
                        out += [None if getattr(dose, k, None) is None else float(sym(getattr(dose, k)).subs(env))
                                for k in ("rate", "duration")]
                continue
            target, value = sym(statement.symbol), sym(statement.expression).xreplace(plain).subs(env)
            if target.is_Symbol:
                env[target] = value
            else:
                out.append(float(value))
        y = {sym(k): v for k, v in model.dependent_variables.items()}
        ordered = sorted(y, key=lambda s: y[s])
        # Read back, several dependent variables are one that selects by DVID.
        out.append(float(env[ordered[dvid if len(ordered) > 1 else 0]]))
        effects = model.random_variables.etas
        cells = sym(effects.covariance_matrix).subs(env) if len(effects.names) else []
        return out + [float(c) for c in cells]

    def same(a: Any, b: Any) -> bool:
        numbers = isinstance(a, float) and isinstance(b, float)
        return abs(a - b) <= 1e-9 * max(1.0, abs(a)) if numbers else a == b

    rng = random.Random(20261227)
    try:
        for turn in range(4):
            theta = {p.name: float(p.init) * rng.uniform(0.7, 1.4) for p in source.parameters}
            etas = {n: rng.uniform(-0.4, 0.4) for n in source.random_variables.etas.names}
            dvid = turn % len(source.dependent_variables)
            data = {"DVID": float(sorted(source.dependent_variables.values())[dvid]), "OCC": 1.0, "AMT": 100.0, "RATE": 10.0}
            states = [rng.uniform(1, 90) for _ in source.statements.ode_system.compartment_names]
            for i in range(len(source.random_variables.epsilons.names) + 1):
                eps = [float(k + 1 == i) for k in range(len(source.random_variables.epsilons.names))]
                a = evaluate(source, theta | etas | data, states, eps, dvid)
                b = evaluate(again, {names[k]: v for k, v in theta.items()} | etas | data, states, eps, dvid)
                if len(a) != len(b) or not all(map(same, a, b)):
                    return f"the text's equations give {b} where the package's give {a}"
    except (TypeError, KeyError, AttributeError) as error:
        return f"the text's equations cannot be compared with the package's: {error}"
    return None
