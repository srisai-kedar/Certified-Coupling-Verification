"""Coupled-system representation, connection algebra and the monolithic reference.

A connection sets one FMU input from one FMU output, in *declared (raw)* units:
    in_raw = gain * out_raw + offset
This is the SSP 'linear transformation' connection; it is what the LLM proposes.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

from .spec import Component
from .units import unit


@dataclass
class Conn:
    src: str  # "inst.var" (an output)
    dst: str  # "inst.var" (an input)
    gain: float = 1.0
    offset: float = 0.0

    def key(self):
        return (self.src, self.dst)


def split(ref: str):
    inst, var = ref.split(".", 1)
    return inst, var


def si_conn(comps: dict, src: str, dst: str, k_si: float, c_si: float = 0.0) -> Conn:
    """Connection realising  dst_SI = k_si * src_SI + c_si  in raw declared units."""
    si, sv = split(src)
    di, dv = split(dst)
    us = unit(_ifvar(comps[si], sv).unit)
    ud = unit(_ifvar(comps[di], dv).unit)
    g = k_si * us.factor / ud.factor
    o = (k_si * us.offset + c_si - ud.offset) / ud.factor
    return Conn(src, dst, g, o)


def _ifvar(c: Component, var: str):
    for u in c.inputs:
        if u.name == var:
            return u
    for (v, _) in c.outputs:
        if v.name == var:
            return v
    raise KeyError(f"{c.name}.{var}")


@dataclass
class System:
    name: str
    family: str
    description: str
    comps: dict  # inst -> Component
    conns: list  # correct coupling (list[Conn])
    H_nom: float  # nominal communication step (correct, accurate)
    stop_time: float
    observables: list  # "inst.var" outputs compared against the reference
    facts: dict = field(default_factory=dict)  # numeric task facts (gear ratio, displacement, area...)
    transformers: list = field(default_factory=list)  # [(bond_ports, modulus_SI, kind)] oracle info

    def copy(self):
        return copy.deepcopy(self)


class Monolithic:
    """Monolithic ODE of a coupled system (independent of FMUs and of co-simulation)."""

    def __init__(self, comps: dict, conns: list):
        self.comps = comps
        self.conns = conns
        self.inst = list(comps)
        self.xoff = {}
        n = 0
        self.funcs = {}
        for k in self.inst:
            c = comps[k]
            self.xoff[k] = n
            n += len(c.states)
            xs = [x.s for x in c.states]
            us = [u.s for u in c.inputs]
            pv = c.param_values()
            f = [sp.sympify(c.der[x.name]).subs(pv) for x in c.states]
            g = [sp.sympify(e).subs(pv) for (_, e) in c.outputs]
            fl = sp.lambdify([xs, us], f, "numpy") if f else (lambda x, u: [])
            gl = sp.lambdify([xs, us], g, "numpy") if g else (lambda x, u: [])
            ufac = np.array([unit(u.unit).factor for u in c.inputs])
            uoff = np.array([unit(u.unit).offset for u in c.inputs])
            yfac = np.array([unit(v.unit).factor for (v, _) in c.outputs])
            yoff = np.array([unit(v.unit).offset for (v, _) in c.outputs])
            u0 = np.array([u.start for u in c.inputs], dtype=float)
            self.funcs[k] = (fl, gl, ufac, uoff, yfac, yoff, u0,
                             {u.name: i for i, u in enumerate(c.inputs)},
                             {v.name: i for i, (v, _) in enumerate(c.outputs)})
        self.nx = n
        self.x0 = np.concatenate([[x.start for x in comps[k].states] for k in self.inst]) if n else np.zeros(0)
        self.loop_solves = 0

    def _outputs_raw(self, X, Uraw):
        Y = {}
        for k in self.inst:
            fl, gl, ufac, uoff, yfac, yoff, *_ = self.funcs[k]
            x = X[self.xoff[k]: self.xoff[k] + len(self.comps[k].states)]
            usi = ufac * Uraw[k] + uoff
            y = np.atleast_1d(np.array(gl(list(x), list(usi)), dtype=float))
            Y[k] = (y - yoff) / yfac if len(y) else y
        return Y

    def _apply(self, Y, Uraw):
        U = {k: v.copy() for k, v in Uraw.items()}
        for cn in self.conns:
            si, sv = split(cn.src)
            di, dv = split(cn.dst)
            U[di][self.funcs[di][7][dv]] = cn.gain * Y[si][self.funcs[si][8][sv]] + cn.offset
        return U

    def inputs(self, X, Uguess=None):
        U = Uguess or {k: self.funcs[k][6].copy() for k in self.inst}
        for _ in range(60):
            Y = self._outputs_raw(X, U)
            Un = self._apply(Y, U)
            err = max((np.max(np.abs(Un[k] - U[k]) / (1 + np.abs(U[k]))) if len(U[k]) else 0.0) for k in self.inst)
            U = Un
            if err < 1e-12:
                return U, Y
        # algebraic loop not converging by plain iteration -> Newton
        keys = [(k, i) for k in self.inst for i in range(len(U[k]))]

        def res(v):
            Ug = {k: U[k].copy() for k in self.inst}
            for (k, i), val in zip(keys, v):
                Ug[k][i] = val
            Un = self._apply(self._outputs_raw(X, Ug), Ug)
            return np.array([Un[k][i] - Ug[k][i] for (k, i) in keys])

        v0 = np.array([U[k][i] for (k, i) in keys])
        v = fsolve(res, v0, xtol=1e-12)
        self.loop_solves += 1
        for (k, i), val in zip(keys, v):
            U[k][i] = val
        return U, self._outputs_raw(X, U)

    def rhs(self, t, X):
        U, _ = self.inputs(X)
        dX = np.zeros(self.nx)
        for k in self.inst:
            fl, gl, ufac, uoff, *_ = self.funcs[k]
            n = len(self.comps[k].states)
            if n == 0:
                continue
            x = X[self.xoff[k]: self.xoff[k] + n]
            dX[self.xoff[k]: self.xoff[k] + n] = fl(list(x), list(ufac * U[k] + uoff))
        return dX

    def simulate(self, stop_time, t_eval, rtol=1e-9, atol=1e-11):
        sol = solve_ivp(self.rhs, (0, stop_time), self.x0, method="Radau", t_eval=t_eval, rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(sol.message)
        out = {}
        for j, t in enumerate(sol.t):
            _, Y = self.inputs(sol.y[:, j])
            for k in self.inst:
                for name, i in self.funcs[k][8].items():
                    out.setdefault(f"{k}.{name}", []).append(Y[k][i])
        return sol.t, {k: np.array(v) for k, v in out.items()}
