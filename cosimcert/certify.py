"""Static certificates for a proposed coupling of black-box FMUs.

C0  typed power-port inference from FMI metadata (names + UnitDefinitions only)
C1a structure/units: drivenness, port completeness, dimensions, affine offsets
C1b algebraic loops from ModelStructure direct dependencies (+ contractivity)
C1c multiport power-conservation (Dirac) certificate  Psi = sym(M G) = 0
     and the thermal rule (heat-flow conservation, temperature continuity)
C3  spec certificate: transformer/gyrator moduli stated in the task text
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from .model import split
from .units import Unit, unit_from_fmi

DOMAINS = {  # (across dim, through dim) with rad dropped; order: kg m s A K mol cd rad
    "rotational": ((0, 0, -1, 0, 0, 0, 0, 0), (1, 2, -2, 0, 0, 0, 0, 0)),
    "translational": ((0, 1, -1, 0, 0, 0, 0, 0), (1, 1, -2, 0, 0, 0, 0, 0)),
    "electrical": ((1, 2, -3, -1, 0, 0, 0, 0), (0, 0, 0, 1, 0, 0, 0, 0)),
    "hydraulic": ((1, -1, -2, 0, 0, 0, 0, 0), (0, 3, -1, 0, 0, 0, 0, 0)),
    "thermal": ((0, 0, 0, 0, 1, 0, 0, 0), (1, 2, -3, 0, 0, 0, 0, 0)),
}


def _norad(d):
    d = list(d)
    d[7] = 0
    return tuple(d)


@dataclass
class Port:
    inst: str
    name: str
    domain: str
    across: str  # full ref "inst.var"
    through: str
    across_is_output: bool

    @property
    def key(self):
        return f"{self.inst}.{self.name}"

    @property
    def out(self):
        return self.across if self.across_is_output else self.through

    @property
    def inp(self):
        return self.through if self.across_is_output else self.across

    @property
    def heat(self):
        return self.domain == "thermal"


@dataclass
class Violation:
    stage: str
    code: str
    msg: str
    refs: list = field(default_factory=list)

    def __str__(self):
        return f"[{self.stage}:{self.code}] {self.msg}"


@dataclass
class Report:
    violations: list
    info: dict

    def stage_flags(self):
        return {s: any(v.stage == s for v in self.violations) for s in ("units", "loops", "power", "spec")}

    @property
    def ok(self):
        return not self.violations


class Meta:
    """Black-box view of a set of FMUs: variables, causality, SI units, dependencies, ports."""

    def __init__(self, units_by_inst: dict):
        self.units = units_by_inst  # inst -> master.Unit_
        self.si = {}  # ref -> Unit
        self.causality = {}
        self.ft = {}  # output ref -> [input refs]
        for k, u in units_by_inst.items():
            udefs = {d.name: d for d in u.md.unitDefinitions}
            for v in u.md.modelVariables:
                if v.causality not in ("input", "output"):
                    continue
                ref = f"{k}.{v.name}"
                self.causality[ref] = v.causality
                un = getattr(v, "unit", None) or (v.declaredType.unit if v.declaredType else None)
                if un and un in udefs and udefs[un].baseUnit is not None:
                    b = udefs[un].baseUnit
                    exp = {n: getattr(b, n) for n in ("kg", "m", "s", "A", "K", "mol", "cd", "rad")}
                    self.si[ref] = unit_from_fmi(un, exp, b.factor, b.offset)
                else:
                    from .units import UNITS
                    self.si[ref] = UNITS.get(un or "1", Unit(un or "1", (0,) * 8))
                    if un and un in UNITS:
                        self.unit_fallbacks = getattr(self, "unit_fallbacks", set()) | {un}
            for out, deps in u.feedthrough.items():
                self.ft[f"{k}.{out}"] = [f"{k}.{d}" for d in deps]
        self.ports = self._infer_ports()
        self.port_of = {}
        for p in self.ports:
            self.port_of[p.across] = p
            self.port_of[p.through] = p

    def _infer_ports(self):
        groups = defaultdict(list)
        for ref in self.causality:
            inst, var = split(ref)
            if "." in var:
                groups[(inst, var.rsplit(".", 1)[0])].append(ref)
        ports = []
        for (inst, pname), refs in groups.items():
            if len(refs) != 2:
                continue
            a, b = refs
            if {self.causality[a], self.causality[b]} != {"input", "output"}:
                continue
            da, db = _norad(self.si[a].exp), _norad(self.si[b].exp)
            for dom, (dA, dT) in DOMAINS.items():
                if (da, db) == (dA, dT) or (db, da) == (dA, dT):
                    across, through = (a, b) if da == dA else (b, a)
                    ports.append(Port(inst, pname, dom, across, through, self.causality[across] == "output"))
                    break
        return ports

    def k_si(self, conn):
        us, ud = self.si[conn.src], self.si[conn.dst]
        k = ud.factor * conn.gain / us.factor
        c = ud.factor * (conn.offset - conn.gain * us.offset / us.factor) + ud.offset
        return k, c


# ----------------------------------------------------------------------------- C1a
def check_units(meta: Meta, conns) -> list:
    V = []
    drivers = defaultdict(list)
    for cn in conns:
        if cn.src not in meta.causality or meta.causality[cn.src] != "output":
            V.append(Violation("units", "BAD_SOURCE", f"{cn.src} is not an output", [cn.key()]))
            continue
        if cn.dst not in meta.causality or meta.causality[cn.dst] != "input":
            V.append(Violation("units", "BAD_TARGET", f"{cn.dst} is not an input", [cn.key()]))
            continue
        drivers[cn.dst].append(cn)
    for ref, c in meta.causality.items():
        if c == "input" and not drivers.get(ref):
            p = meta.port_of.get(ref)
            V.append(Violation("units", "UNDRIVEN_INPUT",
                               f"input {ref} is not driven" + (f" (return path of port {p.key} missing)" if p else ""),
                               [ref]))
    for ref, ds in drivers.items():
        if len(ds) > 1:
            V.append(Violation("units", "MULTI_DRIVEN", f"input {ref} has {len(ds)} drivers", [d.key() for d in ds]))
    # dimensions + offsets + port pairing
    partner = defaultdict(set)
    for cn in conns:
        if cn.src not in meta.si or cn.dst not in meta.si:
            continue
        ps, pd = meta.port_of.get(cn.src), meta.port_of.get(cn.dst)
        k, c = meta.k_si(cn)
        ds, dd = _norad(meta.si[cn.src].exp), _norad(meta.si[cn.dst].exp)
        if ps and pd:
            partner[ps.key].add(pd.key)
            partner[pd.key].add(ps.key)
            scale = max(abs(k) * 1.0, 1e-30)
            if pd.heat or ps.heat:
                if ps.heat != pd.heat:
                    V.append(Violation("units", "DOMAIN_MISMATCH", f"{cn.src} -> {cn.dst} connects a heat port to a power port",
                                       [cn.key()]))
            if abs(c) > 1e-9 * (1 + abs(k)) and not (pd.heat and cn.dst == pd.across and abs(c) < 1e-9):
                V.append(Violation("units", "AFFINE_OFFSET",
                                   f"{cn.src} -> {cn.dst} has an SI offset of {c:.6g} (unit offset not compensated)",
                                   [cn.key()]))
            same_type = (cn.src == ps.across) == (cn.dst == pd.across)
            if same_type and ds != dd and not (ps.domain != pd.domain):
                V.append(Violation("units", "DIM_MISMATCH", f"{cn.src} [{meta.si[cn.src].name}] -> {cn.dst} "
                                   f"[{meta.si[cn.dst].name}] have different SI dimensions", [cn.key()]))
            _ = scale
        else:
            if ds != dd:
                V.append(Violation("units", "DIM_MISMATCH", f"{cn.src} -> {cn.dst} have different SI dimensions",
                                   [cn.key()]))
    for p in meta.ports:
        conn_vars = [cn for cn in conns if cn.src in (p.across, p.through) or cn.dst in (p.across, p.through)]
        if not conn_vars:
            continue
        if len(partner[p.key]) > 1:
            V.append(Violation("units", "SPLIT_PORT", f"port {p.key} is coupled to several ports {sorted(partner[p.key])}; "
                               "effort and flow of one port must go to the same partner port", [p.key]))
        has_out = any(cn.src == p.out for cn in conns)
        has_in = any(cn.dst == p.inp for cn in conns)
        if has_out != has_in:
            V.append(Violation("units", "MISSING_PATH", f"port {p.key}: only one direction of the power bond is connected",
                               [p.key]))
    return V


# ----------------------------------------------------------------------------- C1b
def loop_graph(meta: Meta, conns):
    G = nx.DiGraph()
    for out, ins in meta.ft.items():
        for i in ins:
            G.add_edge(i, out)
    for cn in conns:
        G.add_edge(cn.src, cn.dst)
    return G


def check_loops(meta: Meta, conns, Dmats=None) -> tuple[list, dict]:
    """Detect algebraic loops (SCCs of the feedthrough+connection graph). If Dmats (local
    output/input Jacobians, SI) are given, classify each loop as contractive (spectral radius of the
    loop gain < 1: fixed-point iteration converges) or not."""
    G = loop_graph(meta, conns)
    V, info = [], {"loops": []}
    for scc in nx.strongly_connected_components(G):
        if len(scc) < 2:
            continue
        loop = sorted(scc)
        rho = None
        if Dmats is not None:
            rho = loop_gain_radius(meta, conns, loop, Dmats)
        info["loops"].append({"vars": loop, "rho": rho})
        if rho is not None and rho >= 1.0:
            V.append(Violation("loops", "LOOP_NONCONTRACTIVE",
                               f"algebraic loop through {loop} has loop-gain spectral radius {rho:.3g} >= 1", loop))
        elif rho is None:
            V.append(Violation("loops", "LOOP_UNRESOLVED", f"algebraic loop through {loop}", loop))
    return V, info


def loop_gain_radius(meta, conns, loop_vars, Dmats):
    outs = [v for v in loop_vars if meta.causality.get(v) == "output"]
    ins = [v for v in loop_vars if meta.causality.get(v) == "input"]
    io, ii = {v: n for n, v in enumerate(outs)}, {v: n for n, v in enumerate(ins)}
    Gm = np.zeros((len(ins), len(outs)))
    for cn in conns:
        if cn.src in io and cn.dst in ii:
            Gm[ii[cn.dst], io[cn.src]] = meta.k_si(cn)[0]
    Dm = np.zeros((len(outs), len(ins)))
    for o in outs:
        for i in ins:
            Dm[io[o], ii[i]] = Dmats.get((o, i), 0.0)
    if Gm.size == 0:
        return 0.0
    return float(np.max(np.abs(np.linalg.eigvals(Gm @ Dm)))) if Gm.shape[0] else 0.0


# ----------------------------------------------------------------------------- C1c
def bonds(meta: Meta, conns):
    """Group ports into bonds (connected components of the port-coupling graph)."""
    G = nx.Graph()
    for cn in conns:
        ps, pd = meta.port_of.get(cn.src), meta.port_of.get(cn.dst)
        if ps and pd:
            G.add_edge(ps.key, pd.key)
    pk = {p.key: p for p in meta.ports}
    return [[pk[k] for k in sorted(cc)] for cc in nx.connected_components(G)]


def dirac_certificate(meta: Meta, conns, bond, rtol=1e-6):
    """Psi = sym(M G) for one bond. Returns (ok, psi_rel, worst, classification, detail)."""
    outs = [p.out for p in bond]
    ins = [p.inp for p in bond]
    io, ii = {v: n for n, v in enumerate(outs)}, {v: n for n, v in enumerate(ins)}
    G = np.zeros((len(ins), len(outs)))
    used = []
    for cn in conns:
        if cn.src in io and cn.dst in ii:
            G[ii[cn.dst], io[cn.src]] += meta.k_si(cn)[0]
            used.append(cn)
    if any(p.heat for p in bond):
        return _thermal_rule(meta, bond, G, io, ii, rtol)
    # power P = sum_p out_p * in_p = z^T M G z ;  M[out_p, in_p] = 1
    M = np.zeros((len(outs), len(ins)))
    for p in bond:
        M[io[p.out], ii[p.inp]] = 1.0
    MG = M @ G
    Psi = 0.5 * (MG + MG.T)
    absMG = np.abs(MG) + np.abs(MG.T)
    rel = np.abs(Psi) * 2 / np.maximum(absMG, 1e-300)
    rel[absMG == 0] = 0.0
    worst = np.unravel_index(np.argmax(rel), rel.shape) if rel.size else (0, 0)
    r = float(rel.max()) if rel.size else 0.0
    ok = r <= rtol
    cls = "lossless"
    if not ok:
        # scale-free classification on the normalised Psi
        Dn = np.diag(1.0 / np.sqrt(np.maximum(np.max(absMG, axis=1), 1e-300)))
        ev = np.linalg.eigvalsh(Dn @ Psi @ Dn)
        cls = "passive (dissipates)" if ev.max() <= 1e-9 * max(1, abs(ev).max()) else "active (creates energy)"
    detail = {"outputs": outs, "inputs": ins, "MG": MG, "Psi": Psi, "worst": (outs[worst[0]], outs[worst[1]])}
    return ok, r, detail["worst"], cls, detail


def _thermal_rule(meta, bond, G, io, ii, rtol):
    # heat-flow conservation (sum of Q_flow into the ports = 0) and temperature continuity (k_T = 1)
    if len(bond) != 2 or not all(p.heat for p in bond):
        return False, 1.0, (bond[0].key, bond[-1].key), "invalid thermal bond", {}
    a, b = bond
    worst, r = None, 0.0
    for p, q in ((a, b), (b, a)):
        if p.across_is_output:  # T: p -> q must have gain 1; Q: q.out -> p.in must have gain -1
            kT = G[ii[q.inp], io[p.out]] if q.inp == q.across else None
            if kT is not None:
                e = abs(kT - 1.0)
                if e > r:
                    r, worst = e, (p.across, q.across)
        else:
            kQ = G[ii[q.inp], io[p.out]] if q.inp == q.through else None
            if kQ is not None:
                e = abs(kQ + 1.0)
                if e > r:
                    r, worst = e, (p.through, q.through)
    ok = r <= rtol
    return ok, r, worst, "lossless" if ok else "heat not conserved / temperature discontinuous", {}


def check_power(meta: Meta, conns, rtol=1e-6):
    V, info = [], {"bonds": []}
    for bond in bonds(meta, conns):
        ok, r, worst, cls, det = dirac_certificate(meta, conns, bond, rtol)
        info["bonds"].append({"ports": [p.key for p in bond], "psi_rel": r, "class": cls})
        if not ok:
            V.append(Violation("power", "PSI_NONZERO",
                               f"bond {[p.key for p in bond]} is not power-conserving ({cls}); relative mismatch {r:.3g} "
                               f"between {worst[0]} and {worst[1]}", [p.key for p in bond]))
    return V, info


# ----------------------------------------------------------------------------- C3 (spec)
def spec_moduli(meta: Meta, conns, facts: dict, rtol=1e-3):
    """Compare the SI modulus implied by the coupling with the modulus stated in the task text.
    facts: {"bond:<portA>|<portB>": {"kind": "transformer", "across_ratio": r} or
                                    {"kind": "gyrator", "through_per_across": D}}"""
    V = []
    for key, f in (facts or {}).items():
        if not key.startswith("bond:"):
            continue
        pa, pb = key[5:].split("|")
        cands = [cn for cn in conns if meta.port_of.get(cn.src) and meta.port_of.get(cn.dst)
                 and {meta.port_of[cn.src].key, meta.port_of[cn.dst].key} == {pa, pb}]
        A = {p.key: p for p in meta.ports}
        if pa not in A or pb not in A or not cands:
            continue
        a, b = A[pa], A[pb]
        if f["kind"] == "transformer":
            # across of b (or its input) as function of across of a: find conn a.across -> b.(input)
            want = f["across_ratio"]
            got = None
            for cn in cands:
                k, _ = meta.k_si(cn)
                if cn.src == a.across:
                    got = k
                elif cn.dst == a.across and cn.src == b.across:
                    got = 1.0 / k if k else np.inf
                elif cn.src == b.across and cn.dst != a.across:
                    pass
            if got is None:  # modulus enters through the through-path: tau_a = -r * tau_b  (power conserving)
                for cn in cands:
                    k, _ = meta.k_si(cn)
                    if cn.src == b.through and cn.dst == a.through:
                        got = -k
                    elif cn.src == a.through and cn.dst == b.through:
                        got = -1.0 / k if k else np.inf
            if got is None:
                # cross-domain transformer expressed across->through (e.g. piston: f = A p)
                for cn in cands:
                    k, _ = meta.k_si(cn)
                    if cn.src == a.across and cn.dst == b.through:
                        got = k
            if got is None or abs(got - want) > rtol * abs(want):
                V.append(Violation("spec", "MODULUS_MISMATCH",
                                   f"{f.get('text', key)}: coupling implies modulus {got if got is not None else 'n/a'}, "
                                   f"task states {want:.6g} (SI)", [key]))
        elif f["kind"] == "gyrator":
            want = f["through_per_across"]
            got = None
            for cn in cands:
                k, _ = meta.k_si(cn)
                if cn.src == a.across and cn.dst == b.through:
                    got = k
                elif cn.src == b.across and cn.dst == a.through:
                    got = got if got is not None else -k
            if got is None or abs(got - want) > rtol * abs(want):
                V.append(Violation("spec", "MODULUS_MISMATCH",
                                   f"{f.get('text', key)}: coupling implies {got} (SI), task states {want:.6g}", [key]))
    # default contract: every bond the task does not describe as a converter is a physical identity
    # (same domain, across continuous, k_across = 1 in SI)
    stated = set()
    for key in (facts or {}):
        if key.startswith("bond:"):
            stated.add(frozenset(key[5:].split("|")))
    for bond in bonds(meta, conns):
        if len(bond) != 2 or frozenset(p.key for p in bond) in stated:
            continue
        a, b = bond
        if a.domain != b.domain:
            V.append(Violation("spec", "UNSTATED_CONVERTER",
                               f"{a.key} ({a.domain}) coupled to {b.key} ({b.domain}) but the task states no converter",
                               [a.key, b.key]))
            continue
        for cn in conns:
            if {cn.src, cn.dst} == {a.across, b.across}:
                k, _ = meta.k_si(cn)
                if abs(k - 1.0) > rtol:
                    V.append(Violation("spec", "IDENTITY_SCALED",
                                       f"{cn.src} -> {cn.dst}: across quantity scaled by {k:.6g} (SI) on a bond the "
                                       "task describes as a direct connection", [cn.key()]))
    return V


# ----------------------------------------------------------------------------- cascade
def certify_static(meta: Meta, conns, facts=None, Dmats=None, rtol=1e-6) -> Report:
    V = []
    V += check_units(meta, conns)
    lv, linfo = check_loops(meta, conns, Dmats)
    V += lv
    pv, pinfo = check_power(meta, conns, rtol)
    V += pv
    V += spec_moduli(meta, conns, facts)
    return Report(V, {**linfo, **pinfo})
