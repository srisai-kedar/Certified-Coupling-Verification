"""SI unit handling for FMI 2.0 unit definitions.

value_SI = factor * value + offset   (FMI 2.0 BaseUnit semantics)
Exponent order follows FMI 2.0 BaseUnit: kg, m, s, A, K, mol, cd, rad.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

BASE = ("kg", "m", "s", "A", "K", "mol", "cd", "rad")


@dataclass(frozen=True)
class Unit:
    name: str
    exp: tuple  # 8 integers
    factor: float = 1.0
    offset: float = 0.0

    @property
    def dim(self) -> np.ndarray:
        return np.array(self.exp, dtype=int)

    def to_si(self, v):
        return self.factor * v + self.offset

    def from_si(self, v):
        return (v - self.offset) / self.factor


def _e(kg=0, m=0, s=0, A=0, K=0, mol=0, cd=0, rad=0):
    return (kg, m, s, A, K, mol, cd, rad)


# Library of units used by the benchmark components (MSL-style names).
UNITS: dict[str, Unit] = {}


def _add(name, exp, factor=1.0, offset=0.0):
    UNITS[name] = Unit(name, exp, factor, offset)


_add("1", _e())
_add("s", _e(s=1))
# rotational
_add("rad", _e(rad=1))
_add("rad/s", _e(s=-1, rad=1))
_add("rpm", _e(s=-1, rad=1), 2 * math.pi / 60.0)
_add("deg/s", _e(s=-1, rad=1), math.pi / 180.0)
_add("N.m", _e(kg=1, m=2, s=-2))
_add("N.mm", _e(kg=1, m=2, s=-2), 1e-3)
_add("kg.m2", _e(kg=1, m=2))
_add("N.m/rad", _e(kg=1, m=2, s=-2, rad=-1))
_add("N.m.s/rad", _e(kg=1, m=2, s=-1, rad=-1))
# translational
_add("m", _e(m=1))
_add("m/rad", _e(m=1, rad=-1))
_add("mm", _e(m=1), 1e-3)
_add("m/s", _e(m=1, s=-1))
_add("mm/s", _e(m=1, s=-1), 1e-3)
_add("N", _e(kg=1, m=1, s=-2))
_add("kN", _e(kg=1, m=1, s=-2), 1e3)
_add("kg", _e(kg=1))
_add("N/m", _e(kg=1, s=-2))
_add("N.s/m", _e(kg=1, s=-1))
_add("m2", _e(m=2))
_add("cm2", _e(m=2), 1e-4)
# electrical
_add("V", _e(kg=1, m=2, s=-3, A=-1))
_add("A", _e(A=1))
_add("mA", _e(A=1), 1e-3)
_add("Ohm", _e(kg=1, m=2, s=-3, A=-2))
_add("H", _e(kg=1, m=2, s=-2, A=-2))
_add("F", _e(kg=-1, m=-2, s=4, A=2))
_add("V.s/rad", _e(kg=1, m=2, s=-2, A=-1, rad=-1))
_add("N.m/A", _e(kg=1, m=2, s=-2, A=-1))
# hydraulic
_add("Pa", _e(kg=1, m=-1, s=-2))
_add("bar", _e(kg=1, m=-1, s=-2), 1e5)
_add("m3/s", _e(m=3, s=-1))
_add("l/min", _e(m=3, s=-1), 1e-3 / 60.0)
_add("m3", _e(m=3))
_add("m3/rad", _e(m=3, rad=-1))
_add("cm3/rev", _e(m=3, rad=-1), 1e-6 / (2 * math.pi))
_add("m3/Pa", _e(kg=-1, m=4, s=2))
_add("m3/(s.Pa)", _e(kg=-1, m=4, s=1))
_add("kg/m4", _e(kg=1, m=-4))
_add("Pa.s/m3", _e(kg=1, m=-4, s=-1))
# thermal
_add("K", _e(K=1))
_add("degC", _e(K=1), 1.0, 273.15)
_add("W", _e(kg=1, m=2, s=-3))
_add("kW", _e(kg=1, m=2, s=-3), 1e3)
_add("J/K", _e(kg=1, m=2, s=-2, K=-1))
_add("W/K", _e(kg=1, m=2, s=-3, K=-1))
_add("J", _e(kg=1, m=2, s=-2))

POWER_DIM = np.array(_e(kg=1, m=2, s=-3), dtype=int)
TEMP_DIM = np.array(_e(K=1), dtype=int)


def unit(name: str) -> Unit:
    return UNITS[name]


def power_dim_equal(d: np.ndarray) -> bool:
    """Power, allowing the 'rad' exponent to be dropped (rad is dimensionless in SI)."""
    a = d.copy()
    a[7] = 0
    return bool(np.all(a == POWER_DIM))


def same_dim(d1, d2, ignore_rad=False) -> bool:
    a, b = np.array(d1).copy(), np.array(d2).copy()
    if ignore_rad:
        a[7] = 0
        b[7] = 0
    return bool(np.all(a == b))


def unit_from_fmi(name: str, exp: dict, factor: float, offset: float) -> Unit:
    return Unit(name, tuple(int(exp.get(k, 0)) for k in BASE), factor, offset)
