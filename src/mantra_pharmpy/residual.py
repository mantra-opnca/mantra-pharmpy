"""The residual law of one dependent variable, matched on its total variance.

`Y` is written in the states and the pre-ODE symbols alone, so the match does not depend on what
the source calls its prediction (`IPRED`, `F`, `CONC`) or how it splits the error between helpers.
"""

from __future__ import annotations

from dataclasses import dataclass

import sympy

from .accounting import state_reads
from .errors import Refusal


@dataclass
class Residual:
    prediction: sympy.Expr
    kind: str
    # likelihood field -> (source parameter, "variance" or "sd")
    scales: dict[str, tuple[str, str]]
    guards: list[str]


def _same(a: sympy.Expr, b: sympy.Expr) -> bool:
    return a == b or sympy.simplify(a - b) == 0


def _remove_zero_guards(expression: sympy.Expr, prediction: sympy.Expr, found: list[str]) -> sympy.Expr:
    """Replace `Piecewise((c, Eq(f, 0)), (f, True))`, `f` the prediction, by `f`.

    The two differ at exactly `f = 0` and nowhere else. Every other branch stays, and is then refused.
    """
    for node in expression.atoms(sympy.Piecewise):
        if len(node.args) != 2 or node.args[1][1] != sympy.true:
            continue
        (guard, condition), (value, _) = node.args
        if (
            isinstance(condition, sympy.Eq)
            and guard.is_number
            and _same(condition.lhs - condition.rhs, prediction)
            and _same(value, prediction)
        ):
            expression = expression.xreplace({node: value})
            found.append(str(guard))
    return expression


def match_residual(
    symbol: str,
    y: sympy.Expr,
    variances: dict[sympy.Symbol, sympy.Expr],
    definitions: dict[sympy.Expr, sympy.Expr],
    parameters: set[str],
) -> Residual:
    """`definitions` are the individual parameters, for a residual scale named before the ODEs."""

    def refuse(why: str) -> Refusal:
        return Refusal(
            f"dependent_variables.{symbol}", f"unsupported residual error expression on {symbol}: {why}; {symbol} = {y}"
        )

    epsilons = sorted((s for s in y.free_symbols if s in variances), key=lambda s: s.name)
    if not epsilons:
        raise refuse("it has no residual variable")
    zero = {eps: sympy.Integer(0) for eps in epsilons}
    prediction = y.subs(zero)
    guards: list[str] = []
    y = _remove_zero_guards(y, prediction, guards)
    prediction = y.subs(zero)
    if prediction.has(sympy.Piecewise) and prediction.free_symbols & set(variances):
        raise refuse("a branch depends on the residual")

    ratio = sympy.simplify(y / prediction) if prediction != 0 else y
    log_scale = isinstance(ratio, sympy.exp)
    linear = ratio.args[0] if log_scale else sympy.expand(y - prediction)
    coefficients = {eps: sympy.diff(linear, eps) for eps in epsilons}
    if any(c.free_symbols & set(epsilons) for c in coefficients.values()):
        raise refuse("it is not linear in the residual variables")

    f = sympy.Dummy("f", positive=True)
    additive = proportional = sympy.Integer(0)
    for eps, coefficient in coefficients.items():
        square = coefficient**2
        parts = _in_powers_of(square, prediction, f)
        if parts is None:
            raise refuse(f"the scale of {eps} is neither constant nor proportional to the prediction")
        additive += parts[0] * variances[eps]
        proportional += parts[1] * variances[eps]
    if log_scale and proportional != 0:
        raise refuse("a log-scale residual whose variance depends on the prediction")

    def scale(square: sympy.Expr) -> tuple[str, str]:
        square = sympy.simplify(square)
        if not square.is_Symbol and square.free_symbols & set(definitions):
            square = sympy.simplify(square.subs(definitions))
        if square.is_Symbol and square.name in parameters:
            return square.name, "variance"
        base, power = square.as_base_exp()
        if power == 2 and base.is_Symbol and base in definitions:
            base = definitions[base]
        if power == 2 and base.is_Symbol and base.name in parameters:
            return base.name, "sd"
        raise refuse(f"the residual variance term {square} is not one parameter")

    # A scale named by an individual parameter (`W = THETA(3)`) is that parameter's definition.
    scales: dict[str, tuple[str, str]] = {}
    if log_scale:
        return Residual(prediction, "log_normal", {"sigma_log": scale(additive)}, guards)
    if additive != 0:
        scales["sigma_add"] = scale(additive)
    if proportional != 0:
        scales["sigma_prop"] = scale(proportional)
    if not scales:
        raise refuse("the residual has no variance")
    kind = {
        ("sigma_add",): "additive_normal",
        ("sigma_prop",): "proportional_normal",
        ("sigma_add", "sigma_prop"): "combined_normal",
    }[tuple(scales)]
    return Residual(prediction, kind, scales, guards)


def _in_powers_of(
    square: sympy.Expr, prediction: sympy.Expr, f: sympy.Dummy
) -> tuple[sympy.Expr, sympy.Expr] | None:
    """`(a, b)` with `square = a + b f^2` and neither reading a state, or `None`."""
    def constant(e: sympy.Expr) -> bool:
        return not state_reads(e) and not e.has(f)

    if constant(square) and not constant(prediction):
        return square, sympy.Integer(0)
    ratio = sympy.simplify(square / prediction**2)
    if constant(ratio):
        return sympy.Integer(0), ratio
    # Written in one state the prediction is proportional to, the square is a polynomial in it.
    reads = sorted(state_reads(prediction), key=str)
    if len(reads) == 1:
        slope = sympy.simplify(prediction / reads[0])
        if constant(slope):
            polynomial = sympy.Poly(sympy.expand(sympy.simplify(square.subs(reads[0], f / slope))), f) \
                if sympy.simplify(square.subs(reads[0], f / slope)).is_polynomial(f) else None
            if polynomial is not None and polynomial.degree() == 2 and polynomial.coeff_monomial(f) == 0:
                return polynomial.coeff_monomial(1), polynomial.coeff_monomial(f**2)
    return None
