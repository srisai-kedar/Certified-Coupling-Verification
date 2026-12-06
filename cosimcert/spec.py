"""Symbolic component specifications (SI equations, declared interface units).

A component is an ODE  x' = f(x, u, p),  y = g(x, u, p)  written in SI.
Interface variables carry a *declared* unit; the generated FMU converts
between declared and SI values, exactly as a tool-exported FMU with a
non-SI displayUnit/unit would expose them.

Port naming follows the Modelica Standard Library: "<port>.<var>" with an
across variable (w, v, p, T) and a through variable (tau, f, i, q, Q_flow),
through variables positive *into* the component.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import sympy as sp


def sym(name: str) -> sp.Symbol:
    return sp.Symbol(re.sub(r"[^0-9a-zA-Z_]", "_", name), real=True)


@dataclass
class IfVar:
    name: str
    unit: str
    start: float = 0.0
    desc: str = ""

    @property
    def s(self):
        return sym(self.name)


@dataclass
class Param:
    name: str
    value: float
    unit: str = "1"
    desc: str = ""

    @property
    def s(self):
        return sym(self.name)


@dataclass
class State:
    name: str
    start: float
    unit: str = "1"

    @property
    def s(self):
        return sym(self.name)


@dataclass
class PortInfo:
    """Ground-truth port annotation (used only for benchmark generation/oracle)."""
    name: str
    domain: str  # rotational | translational | electrical | hydraulic | thermal
    across: str  # interface variable name
    through: str


@dataclass
class Component:
    name: str
    description: str
    params: list[Param] = field(default_factory=list)
    states: list[State] = field(default_factory=list)
    inputs: list[IfVar] = field(default_factory=list)
    outputs: list[tuple[IfVar, sp.Expr]] = field(default_factory=list)
    der: dict = field(default_factory=dict)  # state name -> expr
    ports: list[PortInfo] = field(default_factory=list)

    # ---- helpers -------------------------------------------------------
    def P(self, name):
        for p in self.params:
            if p.name == name:
                return p.s
        raise KeyError(name)

    def X(self, name):
        for x in self.states:
            if x.name == name:
                return x.s
        raise KeyError(name)

    def U(self, name):
        for u in self.inputs:
            if u.name == name:
                return u.s
        raise KeyError(name)

    def param_values(self) -> dict:
        return {p.s: p.value for p in self.params}

    def set_params(self, **kw):
        for p in self.params:
            key = re.sub(r"[^0-9a-zA-Z_]", "_", p.name)
            if key in kw:
                p.value = float(kw[key])
            elif p.name in kw:
                p.value = float(kw[p.name])
        return self

    @property
    def ident(self) -> str:
        return re.sub(r"[^0-9a-zA-Z_]", "_", self.name)
