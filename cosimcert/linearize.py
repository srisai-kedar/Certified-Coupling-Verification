"""C2: local linearisation of black-box FMUs and the co-simulation step certificate.

Each FMU is linearised through its Model-Exchange interface with fmi2GetDirectionalDerivative
(A = df/dx, B = df/du, C = dg/dx, D = dg/du; inputs/outputs converted to SI, states raw).
The Jacobi/ZOH co-simulation step matrix is
    A_cs(H) = Phi(H) + Gamma(H) K,    K = (I - G D)^-1 G C,
with Phi, Gamma the exact ZOH discretisation of each FMU (block diagonal) and G the SI
coupling matrix. The monolithic linearisation is A_mono = A + B K.
"""
from __future__ import annotations

import ctypes

import numpy as np
from scipy.linalg import expm

from .model import split


class LinUnit:
    def __init__(self, A, B, C, D, xnames, unames, ynames):
        self.A, self.B, self.C, self.D = A, B, C, D
        self.xnames, self.unames, self.ynames = xnames, unames, ynames


def state_vrs(unit_):
    md = unit_.md
    xs = [d.variable.derivative for d in md.derivatives]
    return [x.valueReference for x in xs], [x.name for x in xs], [d.variable.valueReference for d in md.derivatives]


def linearize_unit(unit_, meta, x=None, u_raw=None, t=0.0) -> LinUnit:
    m = unit_.new_model()
    m.setupExperiment(startTime=t)
    m.enterInitializationMode()
    m.exitInitializationMode()
    m.enterContinuousTimeMode()
    xvr, xnames, dvr = state_vrs(unit_)
    nx, nu, ny = len(xvr), len(unit_.vr_in), len(unit_.vr_out)
    if x is not None and nx:
        arr = (ctypes.c_double * nx)(*list(x))
        m.setContinuousStates(arr, nx)
    m.setTime(t)
    if u_raw is not None and nu:
        m.setReal(unit_.vr_in, list(u_raw))
    elif nu:
        m.setReal(unit_.vr_in, list(unit_.start_in))
    uf = np.array([meta.si[f"{unit_.inst}.{n}"].factor for n in unit_.inputs])
    yf = np.array([meta.si[f"{unit_.inst}.{n}"].factor for n in unit_.outputs])
    A, B = np.zeros((nx, nx)), np.zeros((nx, nu))
    C, D = np.zeros((ny, nx)), np.zeros((ny, nu))
    if not getattr(unit_.md.modelExchange, "providesDirectionalDerivative", False):
        A, B, C, D = _fd_jac(m, unit_, xvr, nx, nu, ny, x, u_raw)
        m.terminate(); m.freeInstance()
        if nu:
            B = B / uf[None, :]; D = D / uf[None, :]
        if ny:
            C = C * yf[:, None]; D = D * yf[:, None]
        return LinUnit(A, B, C, D, xnames, list(unit_.inputs), list(unit_.outputs))
    for j in range(nx):
        if nx:
            A[:, j] = m.getDirectionalDerivative(dvr, [xvr[j]], [1.0])
        if ny:
            C[:, j] = m.getDirectionalDerivative(unit_.vr_out, [xvr[j]], [1.0])
    for j in range(nu):
        if nx:
            B[:, j] = m.getDirectionalDerivative(dvr, [unit_.vr_in[j]], [1.0])
        if ny:
            D[:, j] = m.getDirectionalDerivative(unit_.vr_out, [unit_.vr_in[j]], [1.0])
    m.terminate()
    m.freeInstance()
    # raw -> SI on interface variables
    if nu:
        B = B / uf[None, :]
        D = D / uf[None, :]
    if ny:
        C = C * yf[:, None]
        D = D * yf[:, None]
    return LinUnit(A, B, C, D, xnames, list(unit_.inputs), list(unit_.outputs))


def _fd_jac(m, unit_, xvr, nx, nu, ny, x, u_raw):
    """Central finite differences through the ME interface (for FMUs without directional derivatives)."""
    x0 = np.array(m.getReal(xvr)) if nx else np.zeros(0)
    if x is not None and nx:
        x0 = np.array(x, dtype=float)
    u0 = np.array(u_raw if u_raw is not None else unit_.start_in, dtype=float)

    def f(xv, uv):
        if nx:
            m.setContinuousStates((ctypes.c_double * nx)(*xv), nx)
        if nu:
            m.setReal(unit_.vr_in, list(uv))
        dx = np.zeros(nx)
        if nx:
            buf = (ctypes.c_double * nx)()
            m.getDerivatives(buf, nx)
            dx = np.array(buf[:])
        y = np.array(m.getReal(unit_.vr_out)) if ny else np.zeros(0)
        return dx, y

    A, B, C, D = np.zeros((nx, nx)), np.zeros((nx, nu)), np.zeros((ny, nx)), np.zeros((ny, nu))
    for j in range(nx):
        h = 1e-6 * max(1.0, abs(x0[j]))
        xp, xm = x0.copy(), x0.copy(); xp[j] += h; xm[j] -= h
        (fp, yp), (fm, ym) = f(xp, u0), f(xm, u0)
        A[:, j], C[:, j] = (fp - fm) / (2 * h), (yp - ym) / (2 * h)
    for j in range(nu):
        h = 1e-6 * max(1.0, abs(u0[j]))
        up, um = u0.copy(), u0.copy(); up[j] += h; um[j] -= h
        (fp, yp), (fm, ym) = f(x0, up), f(x0, um)
        B[:, j], D[:, j] = (fp - fm) / (2 * h), (yp - ym) / (2 * h)
    f(x0, u0)
    return A, B, C, D


def feedthrough_jacobians(units, meta, states=None, inputs=None):
    """{(out_ref, in_ref): dy_SI/du_SI} for every FMU (used by the loop contractivity test)."""
    D = {}
    for k, u in units.items():
        lu = linearize_unit(u, meta, None if states is None else states.get(k),
                            None if inputs is None else inputs.get(k))
        for i, yn in enumerate(lu.ynames):
            for j, un in enumerate(lu.unames):
                if lu.D[i, j] != 0.0:
                    D[(f"{k}.{yn}", f"{k}.{un}")] = lu.D[i, j]
    return D


class Composite:
    def __init__(self, lins: dict, meta, conns):
        self.order = list(lins)
        self.lins = lins
        xo, uo, yo = {}, {}, {}
        nx = nu = ny = 0
        for k in self.order:
            L = lins[k]
            xo[k], uo[k], yo[k] = nx, nu, ny
            nx += L.A.shape[0]
            nu += L.B.shape[1] if L.B.size or L.D.size else len(L.unames)
            ny += len(L.ynames)
        self.nx, self.nu, self.ny = nx, nu, ny
        A, B = np.zeros((nx, nx)), np.zeros((nx, nu))
        C, D = np.zeros((ny, nx)), np.zeros((ny, nu))
        self.uidx, self.yidx = {}, {}
        for k in self.order:
            L = lins[k]
            a, b, c = xo[k], uo[k], yo[k]
            n, m_, p = L.A.shape[0], len(L.unames), len(L.ynames)
            A[a:a + n, a:a + n] = L.A
            if n and m_:
                B[a:a + n, b:b + m_] = L.B
            if p and n:
                C[c:c + p, a:a + n] = L.C
            if p and m_:
                D[c:c + p, b:b + m_] = L.D
            for j, un in enumerate(L.unames):
                self.uidx[f"{k}.{un}"] = b + j
            for i, yn in enumerate(L.ynames):
                self.yidx[f"{k}.{yn}"] = c + i
        G = np.zeros((nu, ny))
        for cn in conns:
            if cn.src in self.yidx and cn.dst in self.uidx:
                G[self.uidx[cn.dst], self.yidx[cn.src]] += meta.k_si(cn)[0]
        self.A, self.B, self.C, self.D, self.G = A, B, C, D, G
        M = np.eye(nu) - G @ D
        self.K = np.linalg.solve(M, G @ C) if nu else np.zeros((0, nx))
        self.A_mono = A + B @ self.K
        self.xo = xo
        self.blocks = [(xo[k], lins[k].A.shape[0], uo[k], len(lins[k].unames)) for k in self.order]

    def discretize(self, H):
        Phi = np.zeros((self.nx, self.nx))
        Gam = np.zeros((self.nx, self.nu))
        for (a, n, b, m_) in self.blocks:
            if n == 0:
                continue
            Ab = self.A[a:a + n, a:a + n]
            Bb = self.B[a:a + n, b:b + m_] if m_ else np.zeros((n, 0))
            Maug = np.zeros((n + m_, n + m_))
            Maug[:n, :n] = Ab * H
            Maug[:n, n:] = Bb * H
            E = expm(Maug)
            Phi[a:a + n, a:a + n] = E[:n, :n]
            if m_:
                Gam[a:a + n, b:b + m_] = E[:n, n:]
        return Phi, Gam

    def A_cs(self, H):
        Phi, Gam = self.discretize(H)
        return Phi + Gam @ self.K

    def growth_mono(self):
        return float(np.max(np.real(np.linalg.eigvals(self.A_mono)))) if self.nx else 0.0

    def spectral_radius_cs(self, H):
        return float(np.max(np.abs(np.linalg.eigvals(self.A_cs(H))))) if self.nx else 0.0

    def stable_at(self, H, slack=1e-9):
        """Co-simulation introduces no spurious unstable mode: the number of step-matrix eigenvalues
        outside the unit circle does not exceed the number of growing monolithic modes. (Locally growing
        modes appear at transient linearisation points, e.g. gas volumes while filling.)"""
        if self.nx == 0:
            return True
        mu = np.abs(np.linalg.eigvals(self.A_cs(H)))
        if not np.all(np.isfinite(mu)):
            return False
        if not hasattr(self, "_lam"):
            self._lam = np.linalg.eigvals(self.A_mono)
        n_cs = int(np.sum(mu > 1 + slack))
        n_mono = int(np.sum(self._lam.real * H > slack))
        return n_cs <= n_mono

    def H_star(self, H_lo=1e-6, H_hi=1.0, iters=40):
        """Largest H on a log grid (then bisected) for which the linear co-simulation is stable."""
        grid = np.logspace(np.log10(H_lo), np.log10(H_hi), 61)
        last_ok = None
        for H in grid:
            if self.stable_at(H):
                last_ok = H
            else:
                break
        if last_ok is None:
            return 0.0
        if last_ok == grid[-1]:
            return float(H_hi)
        lo, hi = last_ok, grid[np.searchsorted(grid, last_ok) + 1]
        for _ in range(iters):
            mid = np.sqrt(lo * hi)
            if self.stable_at(mid):
                lo = mid
            else:
                hi = mid
        return float(lo)

    def predicted_error(self, H, T, x_dev, obs_idx):
        """Linear co-simulation vs linear monolithic response from deviation x_dev over [0,T];
        returns max relative deviation of the observed outputs (an a-priori accuracy estimate)."""
        N = max(1, int(round(T / H)))
        Acs = self.A_cs(H)
        Ed = expm(self.A_mono * H)
        Cy = (np.eye(self.ny) + self.D @ np.linalg.solve(np.eye(self.nu) - self.G @ self.D, self.G)) @ self.C
        Co = Cy[obs_idx]
        xc = x_dev.copy()
        xm = x_dev.copy()
        err = np.zeros(len(obs_idx))
        rng = np.zeros(len(obs_idx))
        lo = Co @ xm
        hi = lo.copy()
        for _ in range(N):
            xc = Acs @ xc
            xm = Ed @ xm
            ym = Co @ xm
            err = np.maximum(err, np.abs(Co @ xc - ym))
            lo, hi = np.minimum(lo, ym), np.maximum(hi, ym)
            if not np.all(np.isfinite(xc)):
                return np.inf
        return float(np.max(err / np.maximum(hi - lo, 1e-300)))


def linearize_system(cosim, meta, conns, H_probe=1e-4, checkpoints=(0.0,)):
    """Linearise all FMUs at checkpoints taken from a short fine-step pilot run (states are read
    through the FMUs' exposed state variables)."""
    snaps = {}
    if any(c > 0 for c in checkpoints):
        tr = cosim.run(H_probe, max(checkpoints), snap_times=[c for c in checkpoints if c > 0])
        snaps = tr.snaps
    out = []
    for tc in checkpoints:
        sn = snaps.get(tc)
        lins = {}
        for k, u in cosim.units.items():
            x, ur = (sn[k] if sn else (None, None))
            lins[k] = linearize_unit(u, meta, x, ur, t=tc)
        out.append(Composite(lins, meta, conns))
    return out
