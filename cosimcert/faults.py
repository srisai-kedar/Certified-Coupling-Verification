"""Mutation operators producing wrong couplings (and correct controls)."""
from __future__ import annotations

import copy
import math

import numpy as np

from .certify import bonds

SCALES = [10.0, 0.1, 30 / math.pi, math.pi / 30, 1000.0, 1e-3, 1e5, 1e-5, 60000.0]


def candidates(system, meta, rng):
    C = []
    base = system.conns
    H = system.H_nom

    def add(cls, conns, h=H, note=""):
        C.append({"cls": cls, "conns": conns, "H": h, "note": note})

    add("correct", copy.deepcopy(base), H, "nominal step")
    add("correct", copy.deepcopy(base), 2 * H, "2x step")
    for f in (4, 8, 16):
        add("step_too_coarse", copy.deepcopy(base), f * H, f"{f}x step")
    for i, cn in enumerate(base):
        c = copy.deepcopy(base)
        c[i].gain *= -1
        add("sign_flip", c, H, f"{cn.src}->{cn.dst}")
        c = copy.deepcopy(base)
        s = SCALES[rng.integers(len(SCALES))]
        c[i].gain *= s
        add("scale_error", c, H, f"x{s:.4g} on {cn.src}->{cn.dst}")
        if abs(cn.offset) > 0:
            c = copy.deepcopy(base)
            c[i].offset = 0.0
            add("unit_offset", c, H, f"offset dropped on {cn.dst}")
    # missing return path: one per bond (drop the connection into the through/across input of a port)
    for bond in bonds(meta, base):
        idx = [i for i, cn in enumerate(base) if meta.port_of.get(cn.dst) in bond]
        if idx:
            i = idx[rng.integers(len(idx))]
            c = copy.deepcopy(base)
            dropped = c.pop(i)
            add("missing_path", c, H, f"dropped {dropped.src}->{dropped.dst}")
    # wrong target: retarget an across connection to the across input of another port with the same SI dim
    ins = [r for r, k in meta.causality.items() if k == "input"]
    for i, cn in enumerate(base):
        alts = [r for r in ins if r != cn.dst and r.split(".")[0] != cn.src.split(".")[0]
                and tuple(meta.si[r].exp[:7]) == tuple(meta.si[cn.dst].exp[:7])
                and meta.port_of.get(r) is not meta.port_of.get(cn.dst)]
        if alts and rng.random() < 0.5:
            c = copy.deepcopy(base)
            c[i].dst = alts[rng.integers(len(alts))]
            # the original target now undriven -> realistic: LLM wired output to wrong input but also kept
            # the original target driven by the other neighbour's output? keep single edit.
            add("wrong_target", c, H, f"{cn.src}->{c[i].dst} instead of {cn.dst}")
    # energy-neutral: consistent modulus errors on both paths of a bond
    for bond in bonds(meta, base):
        idx = [i for i, cn in enumerate(base) if meta.port_of.get(cn.dst) in bond and meta.port_of.get(cn.src) in bond]
        if len(idx) != 2:
            continue
        key = None
        for k in system.facts:
            if frozenset(k[5:].split("|")) == frozenset(p.key for p in bond):
                key = k
        lams = []
        if key is not None:
            f = system.facts[key]
            mod = f.get("across_ratio", f.get("through_per_across"))
            lams = [(1 / mod ** 2, "modulus inverted") if f["kind"] == "transformer" and abs(mod - 1) > 1e-9 and mod < 1 and mod > 1e-2 else None,
                    (1 / mod, "modulus ignored (set to 1)") if f["kind"] == "transformer" and mod > 1e-2 else None,
                    (2 * math.pi, "per-rev vs per-rad confusion (both paths)") if f["kind"] == "gyrator" else None,
                    (1e4, "cm^2 used as m^2 (both paths)") if f["kind"] == "transformer" and mod < 1e-2 else None]
            lams = [l for l in lams if l]
        else:
            lams = [(30 / math.pi, "rpm/rad-s factor applied on both paths")] if rng.random() < 0.6 else []
        for lam, note in lams:
            c = copy.deepcopy(base)
            for i in idx:
                c[i].gain *= lam  # across path x lam and through path x lam  -> Psi stays 0
            add("energy_neutral", c, H, note)
    return C
