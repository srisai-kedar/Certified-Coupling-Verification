"""Runtime energy residual per bond from communication-point data only (black-box).

ZOH Jacobi: over [t_n, t_n+H] each port's input is held, its output is integrated by the
trapezoidal rule from the two communication points. Energy into port p over step n:
    E_pn = H * in_pn * (out_pn + out_p,n+1)/2        (power ports)
    E_pn = H * Q_flow (held or trapezoid)              (heat ports: conserved quantity is heat)
Bond defect dE_n = sum_p E_pn. For a power-conserving coupling the instantaneous balance holds
at t_n, so  dE_n = (H/2) sum_p in_pn (out_p,n+1 - out_pn) = (H^2/2)(e f' - e' f) + O(H^3)
and the cumulative normalised residual is R(H) = kappa*H + O(H^2).  A structural power error
(Psi != 0) adds an O(1), H-independent term.  Two runs (H, H/2) separate them (Richardson):
    R_struct = 2 R(H/2) - R(H),    R_disc(H) = R(H) - R_struct.
"""
from __future__ import annotations

import numpy as np

from .certify import bonds


def bond_residuals(meta, conns, tr, E0_frac=1e-9):
    H = tr.H
    res = []
    for bond in bonds(meta, conns):
        dE = 0.0
        thr = 0.0
        n = len(tr.t) - 1
        if n < 1:
            continue
        tot = np.zeros(n)
        absum = np.zeros(n)
        for p in bond:
            ui, yo = meta.si[p.inp], meta.si[p.out]
            if p.inp not in tr.u or p.out not in tr.y:
                continue
            uin = ui.to_si(tr.u[p.inp])
            yout = yo.to_si(tr.y[p.out])
            if p.heat:
                if p.through == p.out:
                    E = H * 0.5 * (yout[:-1] + yout[1:])
                else:
                    E = H * uin[:-1]
            else:
                E = H * uin[:-1] * 0.5 * (yout[:-1] + yout[1:])
            tot += E
            absum += np.abs(E)
        dE = np.cumsum(tot)
        thr = np.cumsum(absum) / 2
        if not np.all(np.isfinite(dE)):
            res.append({"ports": [q.key for q in bond], "R": np.nan, "series": None})
            continue
        E0 = E0_frac * (thr[-1] + 1e-30)
        res.append({"ports": [q.key for q in bond], "R": float(dE[-1] / (thr[-1] + E0)),
                    "series": dE / (thr + E0 + 1e-30)})
    return res


def richardson(meta, conns, tr_H, tr_H2):
    a = {tuple(r["ports"]): r["R"] for r in bond_residuals(meta, conns, tr_H)}
    b = {tuple(r["ports"]): r["R"] for r in bond_residuals(meta, conns, tr_H2)}
    out = []
    for k in a:
        RH, RH2 = a[k], b.get(k, np.nan)
        out.append({"ports": list(k), "R_H": RH, "R_H2": RH2, "R_struct": 2 * RH2 - RH, "R_disc": 2 * (RH - RH2)})
    return out


def step_doubling_error(tr_H, tr_H2, observables):
    """First-order (ZOH Jacobi) step-doubling estimate of the global error at H, relative to range."""
    e = 0.0
    for o in observables:
        yH = tr_H.y[o]
        y2 = tr_H2.y[o][::2][: len(yH)]
        m = min(len(yH), len(y2))
        if m < 2 or not (np.all(np.isfinite(yH[:m])) and np.all(np.isfinite(y2[:m]))):
            return np.inf
        rng = np.ptp(y2[:m]) + 1e-12
        e = max(e, float(np.sqrt(np.mean((2 * (yH[:m] - y2[:m])) ** 2)) / rng))
    return e
