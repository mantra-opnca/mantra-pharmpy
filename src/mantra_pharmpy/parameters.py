"""One way to build a PharmPy parameter."""

from __future__ import annotations

from pharmpy.model import Parameter


def make_parameter(
    name: str, init: float, lower: float | None = None, upper: float | None = None, fix: bool = False
) -> Parameter:
    """An absent bound is an infinite one, which is what PharmPy's code writers read."""
    bounds = {k: v for k, v in (("lower", lower), ("upper", upper)) if v is not None}
    return Parameter.create(name=name, init=init, fix=fix, **bounds)
