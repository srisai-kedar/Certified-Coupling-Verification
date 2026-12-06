"""C4: minimal certified repair.

For every two-port bond, the proposal's two path gains (SI) are projected onto the discrete set of
gain pairs that satisfy (i) the multiport power certificate Psi = 0, (ii) the stated modulus or the
default identity contract, choosing the pair closest in |log| distance to what was proposed. Missing
return paths are re-created; unit offsets are compensated. A repair is returned only if the repaired
coupling passes all static certificates (otherwise None: the bond needs the LLM/human).
"""
from __future__ import annotations

import copy
import itertools
import math

import numpy as np

from .certify import certify_static, check_power, spec_moduli
from .model import Conn


def _raw(meta, src, dst, k, c=0.0):
    us, ud = meta.si[src], meta.si[dst]
    g = k * us.factor / ud.factor
    o = (k * us.offset + c - ud.offset) / ud.factor
    return Conn(src, dst, g, o)


def _bond_ports_from(meta, conns):
    pairs = set()
    for cn in conns:
        a, b = meta.port_of.get(cn.src), meta.port_of.get(cn.dst)
        if a and b:
            pairs.add(frozenset((a.key, b.key)))
    return pairs


def repair(meta, conns, facts, Dmats=None):
    rep0 = certify_static(meta, conns, facts, Dmats)
    if rep0.ok:
        return conns, []
    if any(v.code in ("SPLIT_PORT", "MULTI_DRIVEN", "BAD_SOURCE", "BAD_TARGET", "DOMAIN_MISMATCH") for v in rep0.violations):
        return None, ["port pairing ambiguous: needs the proposer"]
    P = {p.key: p for p in meta.ports}
    fixed = [cn for cn in conns if not (meta.port_of.get(cn.src) and meta.port_of.get(cn.dst))]
    edits = []
    stated = {frozenset(k[5:].split("|")): (k, f) for k, f in (facts or {}).items() if k.startswith("bond:")}
    for pair in _bond_ports_from(meta, conns):
        a, b = (P[k] for k in sorted(pair))
        prop = {}
        for cn in conns:
            ps, pd = meta.port_of.get(cn.src), meta.port_of.get(cn.dst)
            if ps and pd and {ps.key, pd.key} == {a.key, b.key}:
                prop[(cn.src, cn.dst)] = meta.k_si(cn)[0]
        p1, p2 = (a.out, b.inp), (b.out, a.inp)
        kf = stated.get(pair)
        f = kf[1] if kf else None
        mods = [1.0]
        if f:
            mods = [f.get("across_ratio", f.get("through_per_across"))]
        best, bestd = None, math.inf
        for m in mods:
            for k1, k2 in itertools.product([m, -m, 1 / m, -1 / m], repeat=2):
                trial = [_raw(meta, *p1, k1), _raw(meta, *p2, k2)]
                fx = {kf[0]: f} if kf else {}
                if check_power(meta, trial)[0] or spec_moduli(meta, trial, fx):
                    continue
                d = sum(abs(math.log(abs(prop[p]) / abs(k))) + (0 if np.sign(prop[p]) == np.sign(k) else 5)
                        if p in prop and prop[p] != 0 else 3.0 for p, k in ((p1, k1), (p2, k2)))
                if d < bestd:
                    best, bestd = trial, d
        if best is None:
            return None, [f"no certified gain pair for bond {a.key}|{b.key}"]
        for cn in best:
            if cn.key() not in prop or abs(meta.k_si(cn)[0] - prop[cn.key()]) > 1e-9 * abs(prop[cn.key()]):
                edits.append(f"{cn.src} -> {cn.dst}: SI gain {prop.get(cn.key(), 'missing')} -> {meta.k_si(cn)[0]:.6g}")
        fixed += best
    rep = certify_static(meta, fixed, facts, Dmats)
    if not rep.ok:
        return None, [str(v) for v in rep.violations]
    return fixed, edits
