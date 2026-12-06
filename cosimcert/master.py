"""Co-simulation master over real FMI 2.0 CS FMUs (FMPy low-level API).

Jacobi (default) or Gauss-Seidel orchestration, zero-order hold on inputs,
fixed-point iteration of algebraic loops at communication points.
Connections are SSP-style linear transformations in declared units.
"""
from __future__ import annotations

import hashlib
import os
import shutil
from dataclasses import dataclass

import numpy as np
from fmpy import extract, read_model_description
from fmpy.fmi2 import FMU2Model, FMU2Slave

from .fmugen import build_fmu, generate_c
from .model import split

CACHE = os.environ.get("COSIMCERT_CACHE", "/home/claude/cosimcert/_fmu_cache")


def fmu_for(component, h_int=1e-4) -> str:
    """Build (or fetch from cache) the FMU of a component; keyed by generated source.
    With COSIMCERT_BACKEND=om the OpenModelica-exported FMU of the component type is returned instead."""
    if os.environ.get("COSIMCERT_BACKEND") == "om":
        from .modelica import om_fmu
        return om_fmu(component)
    key = hashlib.md5((generate_c(component, h_int) + component.name).encode()).hexdigest()[:16]
    d = os.path.join(CACHE, key)
    path = os.path.join(d, component.ident + ".fmu")
    if not os.path.exists(path):
        build_fmu(component, d, h_int)
    return path


class Unit_:
    """A loaded FMU (description + extracted dir), reusable across runs."""

    def __init__(self, path, inst, params=None):
        self.path = path
        self.inst = inst
        self.params = params or {}
        self.md = read_model_description(path)
        key = hashlib.md5(open(path, "rb").read()).hexdigest()[:12]
        self.dir = os.path.join(CACHE, "_x", key)
        if not os.path.exists(self.dir):
            tmp = extract(path)
            shutil.copytree(tmp, self.dir, dirs_exist_ok=True)
            shutil.rmtree(tmp, ignore_errors=True)
        self.vars = {v.name: v for v in self.md.modelVariables}
        self.inputs = [v.name for v in self.md.modelVariables if v.causality == "input"]
        self.outputs = [v.name for v in self.md.modelVariables if v.causality == "output"]
        self.vr_in = [self.vars[n].valueReference for n in self.inputs]
        self.vr_out = [self.vars[n].valueReference for n in self.outputs]
        self.feedthrough = {}
        for o in self.md.outputs:
            self.feedthrough[o.variable.name] = [d.name for d in (o.dependencies or []) if d.causality == "input"]
        self.has_ft = any(self.feedthrough.values())
        self.vr_x = [d.variable.derivative.valueReference for d in self.md.derivatives]
        self.start_in = np.array([float(self.vars[n].start or 0.0) for n in self.inputs])
        self.slave = None

    def new_slave(self):
        if self.slave is None:
            self.slave = FMU2Slave(guid=self.md.guid, unzipDirectory=self.dir,
                                   modelIdentifier=self.md.coSimulation.modelIdentifier, instanceName=self.inst)
            self.slave.instantiate()
        else:
            self.slave.reset()
        self._apply_params(self.slave)
        return self.slave

    def _apply_params(self, inst):
        for name, val in self.params.items():
            if name in self.vars:
                inst.setReal([self.vars[name].valueReference], [float(val)])

    def new_model(self):
        m = FMU2Model(guid=self.md.guid, unzipDirectory=self.dir,
                      modelIdentifier=self.md.modelExchange.modelIdentifier, instanceName=self.inst + "_me")
        m.instantiate()
        self._apply_params(m)
        return m


@dataclass
class Trace:
    t: np.ndarray
    y: dict  # "inst.var" -> raw output samples at communication points (N+1)
    u: dict  # "inst.var" -> raw input samples held over [t_n, t_n+1) (N+1, last = final consistent)
    H: float
    loop_iters: int
    loop_failed: bool
    diverged: bool


class CoSim:
    def __init__(self, fmus: dict, conns: list):
        """fmus: inst -> FMU path (or Unit_)."""
        self.units = {k: (v if isinstance(v, Unit_) else Unit_(v, k)) for k, v in fmus.items()}
        self.order = list(self.units)
        self.set_conns(conns)

    def set_conns(self, conns):
        self.conns = list(conns)
        self._plan = []
        for c in self.conns:
            si, sv = split(c.src)
            di, dv = split(c.dst)
            us, ud = self.units[si], self.units[di]
            self._plan.append((si, us.outputs.index(sv), di, ud.inputs.index(dv), c.gain, c.offset))

    def _apply(self, Y, U):
        for (si, io, di, ii, g, o) in self._plan:
            U[di][ii] = g * Y[si][io] + o
        return U

    def _consistent(self, Y, U, max_iter=60, tol=1e-11):
        it = 0
        U = self._apply(Y, U)
        ft = [k for k in self.order if self.units[k].has_ft]
        if not ft:
            return Y, U, 0, False
        for it in range(1, max_iter + 1):
            for k in ft:
                s = self.units[k].slave
                s.setReal(self.units[k].vr_in, list(U[k]))
                Y[k] = np.array(s.getReal(self.units[k].vr_out))
            Un = self._apply(Y, {k: v.copy() for k, v in U.items()})
            err = max((np.max(np.abs(Un[k] - U[k]) / (1.0 + np.abs(U[k]))) if len(U[k]) else 0.0) for k in self.order)
            U = Un
            if not np.isfinite(err):
                return Y, U, it, True
            if err < tol:
                return Y, U, it, False
        return Y, U, it, True

    def run(self, H, T, method="jacobi", start_values=None, blowup=1e12, max_steps=None, snap_times=()):
        N = int(round(T / H))
        snap_n = {int(round(ts / H)): ts for ts in snap_times}
        snaps = {}
        if max_steps:
            N = min(N, max_steps)
        for k in self.order:
            s = self.units[k].new_slave()
            s.setupExperiment(startTime=0.0)
            if start_values and k in start_values:
                for name, val in start_values[k].items():
                    s.setReal([self.units[k].vars[name].valueReference], [val])
            s.enterInitializationMode()
            s.exitInitializationMode()
        U = {k: self.units[k].start_in.copy() for k in self.order}
        Y = {k: np.array(self.units[k].slave.getReal(self.units[k].vr_out)) if self.units[k].vr_out else np.zeros(0)
             for k in self.order}
        ts = np.zeros(N + 1)
        Ys = {k: np.zeros((N + 1, len(self.units[k].outputs))) for k in self.order}
        Us = {k: np.zeros((N + 1, len(self.units[k].inputs))) for k in self.order}
        loop_iters, loop_failed, diverged = 0, False, False
        n_done = N
        for n in range(N + 1):
            t = n * H
            Y, U, it, fail = self._consistent(Y, U)
            loop_iters += it
            loop_failed |= fail
            for k in self.order:
                if len(U[k]):
                    self.units[k].slave.setReal(self.units[k].vr_in, list(U[k]))
                Ys[k][n] = Y[k]
                Us[k][n] = U[k]
            ts[n] = t
            if n in snap_n:
                snaps[snap_n[n]] = {k: (np.array(self.units[k].slave.getReal(self.units[k].vr_x)) if self.units[k].vr_x
                                        else np.zeros(0), U[k].copy()) for k in self.order}
            if n == N:
                break
            if method == "jacobi":
                for k in self.order:
                    self.units[k].slave.doStep(currentCommunicationPoint=t, communicationStepSize=H)
                for k in self.order:
                    if self.units[k].vr_out:
                        Y[k] = np.array(self.units[k].slave.getReal(self.units[k].vr_out))
            else:  # Gauss-Seidel in self.order
                for k in self.order:
                    U = self._apply(Y, U)
                    if len(U[k]):
                        self.units[k].slave.setReal(self.units[k].vr_in, list(U[k]))
                        Us[k][n] = U[k]
                    self.units[k].slave.doStep(currentCommunicationPoint=t, communicationStepSize=H)
                    if self.units[k].vr_out:
                        Y[k] = np.array(self.units[k].slave.getReal(self.units[k].vr_out))
            mx = max((np.max(np.abs(v)) if len(v) else 0.0) for v in Y.values())
            if not np.isfinite(mx) or mx > blowup:
                diverged = True
                n_done = n + 1
                break
        if diverged:
            ts = ts[:n_done + 1]
            Ys = {k: v[:n_done + 1] for k, v in Ys.items()}
            Us = {k: v[:n_done + 1] for k, v in Us.items()}
            for k in self.order:
                Ys[k][-1] = np.nan
        y = {f"{k}.{name}": Ys[k][:, i] for k in self.order for i, name in enumerate(self.units[k].outputs)}
        u = {f"{k}.{name}": Us[k][:, i] for k in self.order for i, name in enumerate(self.units[k].inputs)}
        tr = Trace(ts, y, u, H, loop_iters, loop_failed, diverged)
        tr.snaps = snaps
        return tr


def load_system(system, h_int=1e-4) -> CoSim:
    if os.environ.get("COSIMCERT_BACKEND") == "om":
        from .modelica import om_params
        fmus = {k: Unit_(fmu_for(c), k, om_params(c)) for k, c in system.comps.items()}
    else:
        fmus = {k: fmu_for(c, h_int) for k, c in system.comps.items()}
    return CoSim(fmus, system.conns)
