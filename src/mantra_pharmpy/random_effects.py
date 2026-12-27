"""Subject-level random effects and residual variables of a PharmPy model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import sympy
from pharmpy.model import JointNormalDistribution, Model, NormalDistribution

from .accounting import to_sympy
from .errors import Refusal
from .ir import RandomEffectBlockIR, covariance_from_lower, same_covariance


def omega_leaf(block: str, row: str, col: str) -> dict[str, str]:
    """The `omega` leaf (variance form) for the PharmPy covariance parameter of one IIV cell."""
    return {"op": "omega", "block": block, "row": row, "col": col, "form": "variance"}


@dataclass
class SubjectEffects:
    blocks: list[RandomEffectBlockIR] = field(default_factory=list)
    parameters: set[str] = field(default_factory=set)
    symbol_types: dict[str, Any] = field(default_factory=dict)
    omega_names: dict[tuple[str, str, str], str | None] = field(default_factory=dict)


def _cells(dist: Any) -> list[list[sympy.Expr]]:
    if isinstance(dist, NormalDistribution):
        return [[to_sympy(dist.variance)]]
    size = len(dist.names)
    return [[to_sympy(dist.variance[r, c]) for c in range(size)] for r in range(size)]


def check_distributions(model: Model) -> None:
    """Refuse every distribution that is not a zero-mean normal at a level this import reads."""
    known = set(model.random_variables.iiv.names) | set(model.random_variables.iov.names)
    known |= set(model.random_variables.epsilons.names)
    for dist in model.random_variables:
        label = ", ".join(dist.names)
        if not isinstance(dist, (NormalDistribution, JointNormalDistribution)):
            raise Refusal(f"random_variables.{label}", f"{label} has a {type(dist).__name__}, not a normal")
        if not set(dist.names) <= known:
            raise Refusal(f"random_variables.{label}", f"{label} is at the level {dist.level}, which is not read")
        mean = dist.mean
        means = [to_sympy(mean)] if isinstance(dist, NormalDistribution) else [to_sympy(m) for m in mean]
        if any(value != 0 for value in means):
            raise Refusal(f"random_variables.{label}", f"{label} has the mean {means}; MANTRA's effects have mean zero")


def check_covariance_parameters(model: Model, names: set[str]) -> None:
    """A MANTRA covariance cell is bounded by positive definiteness alone."""
    for name in names:
        parameter = model.parameters[name]
        lower = float("-inf") if parameter.lower is None else float(parameter.lower)
        upper = float("inf") if parameter.upper is None else float(parameter.upper)
        diagonal_floor = lower == 0.0 or lower == float("-inf") or lower != lower
        open_above = upper == float("inf") or upper != upper or upper >= 1e6
        if not (diagonal_floor and open_above):
            raise Refusal(
                f"parameters.{name}.bounds",
                f"covariance parameter {name} is bounded to [{lower:g}, {upper:g}]; a MANTRA covariance "
                "cell carries no bounds of its own",
            )


def read_subject_effects(model: Model, mantra_meta: dict[str, Any]) -> SubjectEffects:
    result = SubjectEffects()
    seen: set[str] = set()
    groups: list[tuple[list[str], list[list[float]], list[tuple[str, str]]]] = []
    names_by_cell: dict[tuple[str, str], str] = {}
    for dist in model.random_variables.iiv:
        effects = list(dist.names)
        cells = _cells(dist)
        matrix: list[list[float]] = []
        fixed: list[tuple[str, str]] = []
        here: set[str] = set()
        for r, row in enumerate(cells):
            values = []
            for c, cell in enumerate(row):
                if cell.is_Symbol and cell.name in model.parameters:
                    parameter = model.parameters[cell.name]
                    values.append(float(parameter.init))
                    names_by_cell[(effects[r], effects[c])] = cell.name
                    if r <= c:
                        if cell.name in seen or cell.name in here:
                            raise Refusal(
                                f"random_variables.{effects[r]}",
                                f"covariance parameter {cell.name} is shared by several cells; MANTRA has "
                                "no equality between covariance cells",
                            )
                        here.add(cell.name)
                        if parameter.fix:
                            fixed.append((effects[r], effects[c]))
                elif cell.is_number:
                    values.append(float(cell))
                    if r <= c:
                        fixed.append((effects[r], effects[c]))
                else:
                    raise Refusal(
                        f"random_variables.{effects[r]}",
                        f"the covariance of {effects[r]} and {effects[c]} is the expression {cell}, not a parameter",
                    )
            matrix.append(values)
        seen |= here
        groups.append((effects, matrix, fixed))
    result.parameters = set(seen)
    check_covariance_parameters(model, seen)
    if not groups:
        return result

    effects_all = [effect for effects, _, _ in groups for effect in effects]
    covariance = [[0.0] * len(effects_all) for _ in effects_all]
    offset = 0
    for effects, matrix, _ in groups:
        for r in range(len(effects)):
            covariance[offset + r][offset : offset + len(effects)] = matrix[r]
        offset += len(effects)
    # Issue #34: several independent distributions are one MANTRA block whose declared structure has
    # a group per distribution; the covariances between groups are structural zeros in both.
    block = RandomEffectBlockIR(
        id="IIV",
        effects=effects_all,
        covariance=covariance,
        structure=[effects for effects, _, _ in groups] if len(groups) > 1 else None,
        fixed_covariances=[pair for _, _, fixed in groups for pair in fixed],
    )
    # The authored block id, and a covariance declared by its Cholesky factor (issue #278), are
    # restored only where the live covariance is still that factor's product.
    declared = mantra_meta.get("random_effects") or []
    if len(declared) == 1 and declared[0].get("effects") == effects_all:
        block.id = declared[0].get("id", block.id)
        factor = declared[0].get("covariance_cholesky")
        if factor is not None and block.structure is None and same_covariance(
            covariance_from_lower(factor), covariance
        ):
            block.covariance_cholesky = factor
            block.covariance_declared = bool(declared[0].get("covariance_declared", False))
    for a in effects_all:
        result.symbol_types[a] = "random_effect"
        for b in effects_all:
            name = names_by_cell.get((a, b))
            result.omega_names[(block.id, a, b)] = name
            if name is not None:
                result.symbol_types.setdefault(name, omega_leaf(block.id, a, b))
    result.blocks.append(block)
    return result


@dataclass
class ResidualVariables:
    # epsilon -> its variance, a parameter's symbol or a number
    variances: dict[sympy.Symbol, sympy.Expr]
    unit_parameters: set[str]


def read_residual_variables(model: Model) -> ResidualVariables:
    variances: dict[sympy.Symbol, sympy.Expr] = {}
    unit: set[str] = set()
    for dist in model.random_variables.epsilons:
        if not isinstance(dist, NormalDistribution):
            raise Refusal(
                f"random_variables.{', '.join(dist.names)}",
                f"residuals {', '.join(dist.names)} are correlated; no MANTRA law this import writes has that",
            )
        variance = to_sympy(dist.variance)
        if variance.is_Symbol and variance.name in model.parameters:
            parameter = model.parameters[variance.name]
            if parameter.fix and float(parameter.init) == 1.0:
                unit.add(variance.name)
                variance = sympy.Integer(1)
        elif not variance.is_number:
            raise Refusal(f"random_variables.{dist.names[0]}", f"{dist.names[0]} has the variance {variance}")
        variances[sympy.Symbol(dist.names[0])] = variance
    return ResidualVariables(variances, unit)
