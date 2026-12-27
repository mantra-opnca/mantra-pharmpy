"""Bidirectional expression conversion between MANTRA AST and SymPy/PharmPy expressions.
"""

from __future__ import annotations

from typing import Any
import sympy


def _omega_cell_symbol(
    node: dict[str, Any], omega_names: dict[tuple[str, str, str], str | None] | None
) -> sympy.Expr:
    """The SymPy expression for an `omega` leaf (issue #97).

    `omega_names` maps `(block, row, col)` to the PharmPy parameter that holds that covariance cell
    (`None` for a structural zero: an off-diagonal cell of a diagonal block, which PharmPy exports as
    independent Normals with no covariance parameter). The `variance` form is the parameter itself;
    `sd` is `sqrt(omega_ii)` on the diagonal and the correlation `omega_ij / sqrt(omega_ii omega_jj)`
    off it, each an exact algebraic identity of the covariance parameters.
    """
    if omega_names is None:
        raise ValueError("an omega leaf needs the covariance parameter names of its block")
    block, row, col, form = node["block"], node["row"], node["col"], node["form"]

    def cell(r: str, c: str) -> sympy.Expr:
        try:
            name = omega_names[(block, r, c)]
        except KeyError as error:
            raise ValueError(f"omega leaf names unknown cell {block}[{r}, {c}]") from error
        return sympy.Integer(0) if name is None else sympy.Symbol(name)

    if form == "variance":
        return cell(row, col)
    if form == "sd":
        if row == col:
            return sympy.sqrt(cell(row, row))
        return cell(row, col) / sympy.sqrt(cell(row, row) * cell(col, col))
    raise ValueError(f"unsupported omega form: {form}")


def mantra_ast_to_sympy(
    node: dict[str, Any],
    omega_names: dict[tuple[str, str, str], str | None] | None = None,
) -> sympy.Expr:
    """Convert a MANTRA JSON expression AST node into a SymPy expression.

    `omega_names` resolves `omega` leaves (see `_omega_cell_symbol`); a `sigma` leaf reads the
    residual parameter by its id, squared for the `variance` form.
    """
    return _mantra_ast_to_sympy(node, omega_names)


def _mantra_ast_to_sympy(
    node: dict[str, Any], omega_names: dict[tuple[str, str, str], str | None] | None
) -> sympy.Expr:
    op = node.get("op")
    if op == "omega":
        return _omega_cell_symbol(node, omega_names)
    if op == "sigma":
        symbol = sympy.Symbol(node["id"])
        if node["form"] == "scale":
            return symbol
        if node["form"] == "variance":
            return symbol**2
        raise ValueError(f"unsupported sigma form: {node['form']}")
    if op == "constant":
        val = node["value"]
        return sympy.Float(val) if isinstance(val, float) else sympy.Integer(val)
    elif op in ("fixed", "random_effect", "individual", "state"):
        return sympy.Symbol(node["id"])
    elif op == "add":
        return sympy.Add(*[_mantra_ast_to_sympy(a, omega_names) for a in node.get("args", [])])
    elif op == "subtract":
        return _mantra_ast_to_sympy(node["left"], omega_names) - _mantra_ast_to_sympy(node["right"], omega_names)
    elif op == "multiply":
        return sympy.Mul(*[_mantra_ast_to_sympy(a, omega_names) for a in node.get("args", [])])
    elif op == "divide":
        return _mantra_ast_to_sympy(node["numerator"], omega_names) / _mantra_ast_to_sympy(node["denominator"], omega_names)
    elif op == "negate":
        return -_mantra_ast_to_sympy(node["arg"], omega_names)
    elif op == "exp":
        return sympy.exp(_mantra_ast_to_sympy(node["arg"], omega_names))
    elif op == "log":
        return sympy.log(_mantra_ast_to_sympy(node["arg"], omega_names))
    elif op == "pow":
        return sympy.Pow(_mantra_ast_to_sympy(node["base"], omega_names), _mantra_ast_to_sympy(node["exponent"], omega_names))
    elif op == "sqrt":
        return sympy.sqrt(_mantra_ast_to_sympy(node["arg"], omega_names))
    elif op == "abs":
        return sympy.Abs(_mantra_ast_to_sympy(node["arg"], omega_names))
    elif op == "sin":
        return sympy.sin(_mantra_ast_to_sympy(node["arg"], omega_names))
    elif op == "cos":
        return sympy.cos(_mantra_ast_to_sympy(node["arg"], omega_names))
    elif op == "tan":
        return sympy.tan(_mantra_ast_to_sympy(node["arg"], omega_names))
    elif op == "sinh":
        return sympy.sinh(_mantra_ast_to_sympy(node["arg"], omega_names))
    elif op == "cosh":
        return sympy.cosh(_mantra_ast_to_sympy(node["arg"], omega_names))
    elif op == "tanh":
        return sympy.tanh(_mantra_ast_to_sympy(node["arg"], omega_names))
    elif op == "asin":
        return sympy.asin(_mantra_ast_to_sympy(node["arg"], omega_names))
    elif op == "acos":
        return sympy.acos(_mantra_ast_to_sympy(node["arg"], omega_names))
    elif op == "atan":
        return sympy.atan(_mantra_ast_to_sympy(node["arg"], omega_names))
    elif op == "asinh":
        return sympy.asinh(_mantra_ast_to_sympy(node["arg"], omega_names))
    elif op == "acosh":
        return sympy.acosh(_mantra_ast_to_sympy(node["arg"], omega_names))
    elif op == "atanh":
        return sympy.atanh(_mantra_ast_to_sympy(node["arg"], omega_names))
    raise ValueError(f"unsupported MANTRA expression operator: {op}")


class UnknownSymbolError(ValueError):
    """A symbol the translation cannot identify (issue #303)."""


class KnownSymbols(dict):
    """A `symbol_types` map that refuses a symbol it does not name, instead of the default reading
    as a fixed parameter (issue #303): a NONMEM data item such as `TIME` read as `fixed(TIME)`
    would compile against a parameter that does not exist, or worse, one that does."""

    def __init__(self, known: dict[str, Any], refusals: dict[str, str] | None = None) -> None:
        super().__init__(known)
        self.refusals = dict(refusals or {})

    def get(self, key: Any, default: Any = None) -> Any:
        if key in self.refusals:
            raise UnknownSymbolError(self.refusals[key])
        if key not in self:
            raise UnknownSymbolError(
                f"symbol {key} is not a parameter, random effect, individual parameter, state or "
                "the event time of the model, so it cannot be translated; a data item other than "
                "the time is read only when the caller declares it as a covariate (issue #303)"
            )
        return super().get(key)


def sympy_to_mantra_ast(expr: Any, symbol_types: dict[str, str] | None = None) -> dict[str, Any]:
    """Convert a SymPy expression back into a MANTRA JSON expression AST node.

    symbol_types maps symbol name -> 'fixed' | 'random_effect' | 'individual' | 'state', or to a
    complete leaf node (a dict, copied per occurrence) for a symbol that reads the model's own
    variability: `{"op": "omega", "block", "row", "col", "form"}` for a covariance parameter and
    `{"op": "sigma", "id", "form"}` for a residual parameter (issue #97), such as a `time` leaf.
    Defaults to 'fixed' if unspecified, unless `symbol_types` is a `KnownSymbols`, which refuses a
    symbol it does not name.
    """
    if symbol_types is None:
        symbol_types = {}

    # Check for PharmPy Expr wrapper if present
    if hasattr(expr, "_sympy_"):
        expr = expr._sympy_()

    if isinstance(expr, (int, float)):
        return {"op": "constant", "value": float(expr) if isinstance(expr, float) else int(expr)}
    elif expr.is_Number:
        val = float(expr)
        if val.is_integer() and not isinstance(expr, sympy.Float):
            return {"op": "constant", "value": int(val)}
        return {"op": "constant", "value": val}
    elif expr.is_Symbol:
        symb_name = expr.name
        kind = symbol_types.get(symb_name, "fixed")
        if isinstance(kind, dict):
            return dict(kind)
        return {"op": kind, "id": symb_name}
    elif expr.is_Add:
        # Separate positive and negative terms if appropriate, or emit add
        args = list(expr.args)
        return {"op": "add", "args": [sympy_to_mantra_ast(arg, symbol_types) for arg in args]}
    elif expr.is_Mul:
        # Check if leading coefficient is -1
        args = list(expr.args)
        if args[0] == -1:
            rest = sympy.Mul(*args[1:])
            return {"op": "negate", "arg": sympy_to_mantra_ast(rest, symbol_types)}
        # Check for division: e.g. a * (b**-1)
        numerators = []
        denominators = []
        for a in args:
            if a.is_Pow and a.exp.is_Number and a.exp < 0:
                denominators.append(a.base ** (-a.exp))
            else:
                numerators.append(a)
        if denominators:
            num_expr = sympy.Mul(*numerators) if numerators else sympy.Integer(1)
            den_expr = sympy.Mul(*denominators)
            return {
                "op": "divide",
                "numerator": sympy_to_mantra_ast(num_expr, symbol_types),
                "denominator": sympy_to_mantra_ast(den_expr, symbol_types),
            }
        return {"op": "multiply", "args": [sympy_to_mantra_ast(arg, symbol_types) for arg in args]}
    elif expr.is_Pow:
        if expr.exp == -1:
            return {
                "op": "divide",
                "numerator": {"op": "constant", "value": 1.0},
                "denominator": sympy_to_mantra_ast(expr.base, symbol_types),
            }
        elif expr.exp == sympy.Rational(1, 2):
            return {"op": "sqrt", "arg": sympy_to_mantra_ast(expr.base, symbol_types)}
        return {
            "op": "pow",
            "base": sympy_to_mantra_ast(expr.base, symbol_types),
            "exponent": sympy_to_mantra_ast(expr.exp, symbol_types),
        }
    elif isinstance(expr, sympy.exp):
        return {"op": "exp", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.log):
        return {"op": "log", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.Abs):
        return {"op": "abs", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.sin):
        return {"op": "sin", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.cos):
        return {"op": "cos", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.tan):
        return {"op": "tan", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.sinh):
        return {"op": "sinh", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.cosh):
        return {"op": "cosh", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.tanh):
        return {"op": "tanh", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.asin):
        return {"op": "asin", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.acos):
        return {"op": "acos", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.atan):
        return {"op": "atan", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.asinh):
        return {"op": "asinh", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.acosh):
        return {"op": "acosh", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.atanh):
        return {"op": "atanh", "arg": sympy_to_mantra_ast(expr.args[0], symbol_types)}
    elif isinstance(expr, sympy.Piecewise):
        return _piecewise_to_select(expr, symbol_types)
    elif expr.is_number and expr.is_real:
        return {"op": "constant", "value": float(expr)}
    raise ValueError(f"unsupported SymPy expression for MANTRA AST: {type(expr)} ({expr})")


# The leaves a `select` may compare: data, never a parameter or a random effect (`docs/model-ir.md`),
# since a branch taken on an estimate has no derivative at the switch.
_DATA_OPS = {"constant", "covariate", "time", "add", "subtract", "multiply", "divide", "negate"}


def _reads_only_data(node: Any) -> bool:
    if isinstance(node, dict):
        return node.get("op") in _DATA_OPS and all(
            _reads_only_data(value) for value in node.values() if isinstance(value, (dict, list))
        ) if "op" in node else True
    if isinstance(node, list):
        return all(_reads_only_data(value) for value in node)
    return True


def _piecewise_to_select(expr: sympy.Piecewise, symbol_types: Any) -> dict[str, Any]:
    """A `Piecewise` whose conditions compare data, as nested `select` nodes."""
    if expr.args[-1][1] != sympy.true:
        raise ValueError(f"{expr} has no value outside its conditions, and none is assumed")
    result = sympy_to_mantra_ast(expr.args[-1][0], symbol_types)
    for value, condition in reversed(expr.args[:-1]):
        result = _select(condition, sympy_to_mantra_ast(value, symbol_types), result, symbol_types)
    return result


def _select(condition: Any, then: Any, otherwise: Any, symbol_types: Any) -> dict[str, Any]:
    if isinstance(condition, sympy.And):
        for part in condition.args:
            then = _select(part, then, otherwise, symbol_types)
        return then
    if isinstance(condition, sympy.Or):
        for part in condition.args:
            otherwise = _select(part, then, otherwise, symbol_types)
        return otherwise
    if isinstance(condition, sympy.Not):
        return _select(condition.args[0], otherwise, then, symbol_types)
    if isinstance(condition, sympy.Ne):
        return _select(sympy.Eq(*condition.args, evaluate=False), otherwise, then, symbol_types)
    comparisons = {
        sympy.Eq: ("eq", 0, 1), sympy.StrictGreaterThan: ("gt", 0, 1), sympy.GreaterThan: ("ge", 0, 1),
        sympy.StrictLessThan: ("gt", 1, 0), sympy.LessThan: ("ge", 1, 0),
    }
    if type(condition) not in comparisons:
        raise ValueError(f"unsupported condition {condition}")
    cmp, left, right = comparisons[type(condition)]
    sides = [sympy_to_mantra_ast(side, symbol_types) for side in condition.args]
    if not all(_reads_only_data(side) for side in sides):
        raise ValueError(
            f"the condition {condition} depends on a parameter, a random effect or a state; a MANTRA "
            "expression branches on data only"
        )
    return {"op": "select", "cmp": cmp, "lhs": sides[left], "rhs": sides[right],
            "then": then, "otherwise": otherwise}
