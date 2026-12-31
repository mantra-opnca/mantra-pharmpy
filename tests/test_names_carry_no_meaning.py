"""What a compartment, an effect or a helper is called decides nothing (mantra issue #507): the same
source under other names gives the same package, and a statement is recognized by what it says."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import sympy
from pharmpy import modeling
from pharmpy.model import Assignment, Compartment, CompartmentalSystem, CompartmentalSystemBuilder, output

from mantra_pharmpy import from_pharmpy, to_pharmpy
from mantra_pharmpy.accounting import intravenous_compartment, to_sympy
from mantra_pharmpy.fingerprint import _eval_before_odes_env
from mantra_pharmpy.iov import strip_zeroed_iov_piecewise

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures"


def exported(name: str):
    """A fixture as a PharmPy model that says nothing of the package it came from."""
    model, _ = to_pharmpy(json.loads((FIXTURES / name).read_text()))
    return model.replace(description="")


def with_compartments(model, names: dict[str, str]):
    """`model` with its compartments called by the values of `names`."""
    system = model.statements.ode_system
    old = [system.find_compartment(name) for name in system.compartment_names]
    new = [
        Compartment.create(
            names[c.name], doses=c.doses, input=c.input, lag_time=c.lag_time, bioavailability=c.bioavailability
        )
        for c in old
    ]
    builder = CompartmentalSystemBuilder()
    for c in new:
        builder.add_compartment(c)
    for a, x in zip(old, new):
        for b, y in [*zip(old, new), (output, output)]:
            if a is not b and system.get_flow(a, b) != 0:
                builder.add_flow(x, y, system.get_flow(a, b))
    amounts = {to_sympy(a.amount): to_sympy(x.amount) for a, x in zip(old, new)}
    after = [Assignment.create(s.symbol, to_sympy(s.expression).xreplace(amounts)) for s in model.statements.after_odes]
    return model.replace(statements=model.statements.before_odes + CompartmentalSystem(builder) + after)


@pytest.mark.parametrize(
    ("fixture", "names"),
    [
        ("one_compartment_oral.model.json", {"DEPOT": "GUT", "CENTRAL": "BLOOD"}),
        ("one_compartment_oral.model.json", {"DEPOT": "CENTRAL", "CENTRAL": "DEPOT"}),
        ("mammillary_two_compartment.model.json", {"CENTRAL": "PERIPHERAL1", "PERIPHERAL1": "CENTRAL"}),
    ],
)
def test_a_compartment_is_what_its_flows_make_it(fixture, names):
    model = exported(fixture)
    plain, _ = from_pharmpy(model)
    renamed, _ = from_pharmpy(with_compartments(model, names))
    assert plain["scientific_model"]["components"][0]["kind"] != "generic_ode"
    assert renamed["scientific_model"]["components"] == plain["scientific_model"]["components"]
    assert renamed["scientific_model"]["endpoints"] == plain["scientific_model"]["endpoints"]


def test_the_intravenous_compartment_is_the_one_the_other_dose_reaches():
    flows = {("a", "b"), ("b", "c"), ("c", "b"), ("b", None), ("c", None)}
    assert intravenous_compartment(flows, {"a", "b"}) == "b"
    assert intravenous_compartment({("a", "x"), ("x", "b"), ("b", None)}, {"a", "b"}) == "b"
    assert intravenous_compartment(flows, {"b", "c"}) is None
    assert intravenous_compartment({("a", None), ("b", None)}, {"a", "b"}) is None


def test_every_random_effect_is_zero_at_the_typical_value():
    model = modeling.rename_symbols(exported("one_compartment_oral.model.json"), {"ETA_CL": "wobble"})
    assert "wobble" in model.random_variables.names
    values = _eval_before_odes_env(model, {p.symbol: float(p.init) for p in model.parameters}, None)
    assert {str(symbol): value for symbol, value in values.items()}["CL_i"] == pytest.approx(4.0)


def test_a_zeroed_occasion_sum_is_dropped_unless_something_else_reads_it():
    eta, helper, total, cl = sympy.symbols("eta helper total CL")
    occasion = sympy.Symbol("OCC")
    statements = [
        Assignment.create(helper, sympy.Piecewise((0, sympy.Eq(occasion, 1)), (0, sympy.Eq(occasion, 2)))),
        Assignment.create(total, eta + helper),
        Assignment.create(cl, sympy.exp(total)),
    ]
    cleaned, _ = strip_zeroed_iov_piecewise(statements, {"eta"}, set())
    assert [(to_sympy(s.symbol), to_sympy(s.expression)) for s in cleaned] == [(cl, sympy.exp(eta))]
    kept, _ = strip_zeroed_iov_piecewise(statements, {"eta"}, {"total"})
    assert [to_sympy(s.symbol) for s in kept] == [total, cl]
    # `total` is a parameter's own sum where `eta` is no random effect.
    other, _ = strip_zeroed_iov_piecewise(statements, set(), set())
    assert [to_sympy(s.symbol) for s in other] == [total, cl]
