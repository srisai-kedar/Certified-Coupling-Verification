"""Pilot benchmark: every candidate coupling is run on real FMUs, labelled against the monolithic
reference, and scored by our cascade and by the baselines (raw signals are stored; thresholds of
tuned baselines are fitted later on a calibration split)."""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback

import numpy as np

from . import systems as S
from .certify import Meta, bonds, certify_static
from .faults import candidates
from .linearize import feedthrough_jacobians, linearize_system
from .master import fmu_for, load_system
from .model import Monolithic
from .runtime import bond_residuals, richardson, step_doubling_error


def nrmse(tr, ref_t, ref, observables):
    if tr.diverged:
        return math.inf
    # compare on the common window: a run whose last communication point falls a fraction of a step
    # short of T (T/H not an integer) is compared up to its last point
    if tr.t[-1] < ref_t[-1] - tr.H - 1e-12:
        return math.inf
    m = ref_t <= tr.t[-1] + 1e-12
    e = 0.0
    for o in observables:
        y = np.interp(ref_t[m], tr.t, tr.y[o])
        if not np.all(np.isfinite(y)):
            return math.inf
        e = max(e, float(np.sqrt(np.mean((y - ref[o][m]) ** 2)) / (np.ptp(ref[o]) + 1e-12)))
    return e


def power_ratio_flags(meta, conns, tr, tol=0.01):
    """Baseline B4 (Frochte & Schmidt style): median output/input power ratio at each bond."""
    worst = 0.0
    for bond in bonds(meta, conns):
        if len(bond) != 2 or any(p.heat for p in bond):
            continue
        P = []
        for p in bond:
            if p.inp not in tr.u or p.out not in tr.y:
                return 1.0
            P.append(meta.si[p.inp].to_si(tr.u[p.inp]) * meta.si[p.out].to_si(tr.y[p.out]))
        Pa, Pb = P
        m = np.abs(Pa) > 0.01 * (np.max(np.abs(Pa)) + 1e-30)
        if m.sum() < 5:
            continue
        ratio = np.median(-Pb[m] / Pa[m])
        if not np.isfinite(ratio):
            return 1.0
        worst = max(worst, abs(ratio - 1.0))
    return worst


def tool_check(meta, conns):
    """Baseline B1: what an FMI/SSP importer checks: causality, single driver, identical SI dimension."""
    drv = {}
    for cn in conns:
        if meta.causality.get(cn.src) != "output" or meta.causality.get(cn.dst) != "input":
            return True
        if cn.dst in drv:
            return True
        drv[cn.dst] = 1
        if tuple(meta.si[cn.src].exp) != tuple(meta.si[cn.dst].exp):
            return True
    return False


def phase1_static(meta, conns, rep):
    """Baseline B8 static part (Phase-1 cascade): equal SI dimension on every connection, drivenness,
    effort+flow paths; every algebraic loop is a failure; scalar power check (identical to Psi on
    same-type bonds; gyrator-type bonds are unsupported and fail the dimension rule)."""
    for cn in conns:
        if tuple(meta.si[cn.src].exp[:7]) != tuple(meta.si[cn.dst].exp[:7]):
            return "units"
    codes = {v.code for v in rep.violations}
    if codes & {"UNDRIVEN_INPUT", "MULTI_DRIVEN", "MISSING_PATH", "SPLIT_PORT", "BAD_SOURCE", "BAD_TARGET", "DIM_MISMATCH"}:
        return "units"
    if rep.info["loops"]:
        return "loops"
    if any(v.stage == "power" for v in rep.violations):
        return "power"
    return None


def run_instance(fn_name, seed, out_dir):
    fn = getattr(S, fn_name)
    rng = np.random.default_rng(1000 + seed)
    sysm = fn(np.random.default_rng(seed))
    cs = load_system(sysm)
    meta = Meta(cs.units)
    Dm = feedthrough_jacobians(cs.units, meta)
    mono = Monolithic(sysm.comps, sysm.conns)
    ref_t = np.linspace(0, sysm.stop_time, 241)
    _, ref = mono.simulate(sysm.stop_time, ref_t)
    recs = []
    hstar_cache = {}
    for ci, cand in enumerate(candidates(sysm, meta, rng)):
        conns, H = cand["conns"], cand["H"]
        r = {"system": sysm.name, "family": sysm.family, "seed": seed, "cls": cand["cls"], "note": cand["note"], "H": H,
             "H_nom": sysm.H_nom}
        try:
            rep = certify_static(meta, conns, sysm.facts, Dm)
            r["static"] = rep.stage_flags()
            r["codes"] = sorted({v.code for v in rep.violations})
            r["msgs"] = [str(v) for v in rep.violations][:6]
            r["B1"] = tool_check(meta, conns)
            r["B8_static"] = phase1_static(meta, conns, rep)
            cs.set_conns(conns)
            t0 = time.time()
            trH = cs.run(H, sysm.stop_time)
            trH2 = cs.run(H / 2, sysm.stop_time)
            r["t_runs"] = time.time() - t0
            r["nrmse"] = nrmse(trH, ref_t, ref, sysm.observables)
            r["exec_fail"] = bool(trH.diverged or trH.loop_failed)
            rr = richardson(meta, conns, trH, trH2) if not trH.diverged else []
            r["R_H"] = max([abs(x["R_H"]) for x in rr], default=math.inf) if rr else math.inf
            r["R_struct"] = max([abs(x["R_struct"]) for x in rr], default=math.inf) if rr else math.inf
            r["R_disc"] = max([abs(x["R_disc"]) for x in rr], default=math.inf) if rr else math.inf
            if not np.isfinite(r["R_H"]):
                r["R_H"] = math.inf
            r["sd_err"] = step_doubling_error(trH, trH2, sysm.observables) if not trH.diverged else math.inf
            r["B4"] = power_ratio_flags(meta, conns, trH) if not trH.diverged else 1.0
            # a-priori step certificate (only meaningful if the coupling passes the power certificate)
            if not r["static"]["power"] and not r["static"]["units"]:
                key = json.dumps([(c.src, c.dst, round(c.gain, 12)) for c in conns])
                if key not in hstar_cache:
                    t1 = time.time()
                    try:
                        comps = linearize_system(cs, meta, conns, H_probe=min(1e-4, sysm.H_nom),
                                                 checkpoints=(0.0, sysm.stop_time / 2, sysm.stop_time))
                        hs = min(c.H_star() for c in comps)
                    except (np.linalg.LinAlgError, ValueError):
                        hs = 0.0  # linearisation failed (non-finite pilot): no certificate
                    hstar_cache[key] = (hs, time.time() - t1)
                r["H_star"], r["t_cert"] = hstar_cache[key]
            else:
                r["H_star"] = None
        except Exception as e:  # noqa
            r["error"] = repr(e)
            r["trace"] = traceback.format_exc()[-800:]
        r["wrong"] = (not np.isfinite(r.get("nrmse", math.inf))) or r.get("nrmse", 1) > 0.05 or r.get("exec_fail", True)
        recs.append(r)
    cs.set_conns(sysm.conns)
    with open(os.path.join(out_dir, f"{fn_name}_{seed}.json"), "w") as fh:
        json.dump(recs, fh, default=lambda o: None if o is None else (float(o) if isinstance(o, (np.floating,)) else str(o)))
    return len(recs)


def prebuild(fns, seeds):
    for fn in fns:
        for sd in seeds:
            s = getattr(S, fn)(np.random.default_rng(sd))
            for c in s.comps.values():
                fmu_for(c)


if __name__ == "__main__":
    out = sys.argv[1]
    seeds = [int(x) for x in sys.argv[2].split(",")]
    fns = sys.argv[3].split(",") if len(sys.argv) > 3 else [f.__name__ for f in S.ALL]
    os.makedirs(out, exist_ok=True)
    prebuild(fns, seeds)
    from multiprocessing import Pool
    jobs = [(f, sd, out) for f in fns for sd in seeds if not os.path.exists(os.path.join(out, f"{f}_{sd}.json"))]
    t0 = time.time()
    with Pool(int(os.environ.get("NPROC", "2"))) as pool:
        for n in pool.starmap(run_instance, jobs):
            print(f"done ({n} candidates) t={time.time() - t0:.0f}s", flush=True)
