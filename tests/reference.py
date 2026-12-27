"""A record-by-record evaluator of a PharmPy model that shares no code with the adapter.

It substitutes numbers into the model object's own statements, integrates its own equations with
scipy between records, and reads each record's Gaussian law off `Y` by differencing in the epsilons.
A row's covariates hold from the previous record to that row, as NONMEM reads a dataset.
"""

from __future__ import annotations

import math

import numpy as np
import sympy
from scipy.integrate import solve_ivp


def _sym(x):
    return sympy.sympify(x._sympy_() if hasattr(x, "_sympy_") else x)


class Reference:
    def __init__(self, model, parameters, etas):
        self.model = model
        self.base = {sympy.Symbol(p.name): float(parameters.get(p.name, p.init)) for p in model.parameters}
        self.base |= {sympy.Symbol(n): float(etas.get(n, 0.0)) for n in model.random_variables.etas.names}
        self.system = model.statements.ode_system
        self.t = _sym(self.system.t)
        self.names = list(self.system.compartment_names)
        self.amounts = [_sym(self.system.find_compartment(n).amount) for n in self.names]
        self.rhs = {_sym(e.lhs).args[0]: _sym(e.rhs) for e in self.system.eqs}

    def environment(self, covariates, time):
        env = self.base | {sympy.Symbol(k): v for k, v in covariates.items()}
        env[sympy.Symbol("TIME")] = time
        self.initial = {}
        for s in self.model.statements.before_odes:
            target, value = _sym(s.symbol), float(_sym(s.expression).subs(env))
            if target.is_Symbol:
                env[target] = value
            else:
                self.initial[target.func.__name__] = value
        return env

    def predictions(self, rows, doses, times):
        """The state at each of `times`. `rows` are `(time, covariates)`; `doses` are
        `(time, compartment, amount)`, each given its lag, bioavailability, rate or duration here."""
        def covariates_at(t):
            return next((c for time, c in rows if time >= t), rows[-1][1])

        events, windows = {}, []
        for time, name, amount in doses:
            compartment = self.system.find_compartment(name)
            env = self.environment(covariates_at(time), time)
            start = time + float(_sym(compartment.lag_time).subs(env))
            amount = amount * float(_sym(compartment.bioavailability).subs(env))
            dose = compartment.doses[0]
            if type(dose).__name__ == "Infusion":
                length = float(_sym(dose.duration).subs(env)) if dose.duration is not None else (
                    amount / float(_sym(dose.rate).subs(env)))
                windows.append((start, start + length, self.names.index(name), amount / length))
            else:
                events.setdefault(start, []).append((self.names.index(name), amount))
        self.environment(rows[0][1], 0.0)
        state = np.array([self.initial.get(a.func.__name__, 0.0) for a in self.amounts])
        stops = sorted({0.0, *events, *times, *(t for t, _ in rows), *(w[0] for w in windows), *(w[1] for w in windows)})
        found, now = {}, 0.0
        for stop in stops:
            if stop > now:
                env = {k: v for k, v in self.environment(covariates_at(stop), stop).items() if k != sympy.Symbol("TIME")}
                feed = np.zeros(len(state))
                for a, b, i, rate in windows:
                    if a <= now and stop <= b:
                        feed[i] += rate
                f = sympy.lambdify((self.t, self.amounts), [
                    self.rhs[a].subs(env).subs(sympy.Symbol("TIME"), self.t) for a in self.amounts], "math")
                state = solve_ivp(lambda t, y: np.array(f(t, y), dtype=float) + feed, (now, stop), state,
                                  method="DOP853", rtol=1e-12, atol=1e-14).y[:, -1]
                now = stop
            if stop in times:
                found[stop] = state.copy()
            for i, amount in events.get(stop, []):
                state = state + np.eye(len(state))[i] * amount
        return [found[t] for t in times]

    def law(self, state, covariates, time, symbol="Y"):
        """`(prediction, variance)` of one record."""
        env = self.environment(covariates, time) | dict(zip(self.amounts, state))
        epsilons = self.model.random_variables.epsilons

        def y(**moved):
            local = dict(env)
            local |= {sympy.Symbol(n): moved.get(n, 0.0) for n in epsilons.names}
            for s in self.model.statements.after_odes:
                local[_sym(s.symbol)] = float(_sym(s.expression).subs(local))
            return local[sympy.Symbol(symbol)]

        variance = 0.0
        for name in epsilons.names:
            slope = (y(**{name: 0.5}) - y(**{name: -0.5}))
            variance += slope**2 * float(_sym(epsilons[name].variance).subs(env))
        return y(), variance


def normal_nll(value, mean, variance):
    return 0.5 * (math.log(2 * math.pi * variance) + (value - mean) ** 2 / variance)


def prior_nll(eta, omega):
    eta, omega = np.asarray(eta), np.asarray(omega)
    return 0.5 * (len(eta) * math.log(2 * math.pi) + np.linalg.slogdet(omega)[1] + eta @ np.linalg.solve(omega, eta))
