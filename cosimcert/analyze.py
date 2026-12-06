"""Score the pilot: our cascade, ablations and baselines; Wilson CIs and exact McNemar tests."""
from __future__ import annotations

import glob
import json
import math
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

TAU_STRUCT = 0.01   # floor; R_struct of a power-conserving coupling is O(H^2)
GAMMA = 0.75        # frozen after the dev pilot (seeds 0-3): structural part must dominate the O(H) part
TAU_ACC = 0.05      # accuracy target (same 5% as the ground-truth label)
CALIB_SEEDS = {0, 1}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0, c - h), min(1, c + h)


def fnum(x):
    return math.inf if x is None or (isinstance(x, str)) else float(x)


def load(path):
    """path may join several result folders with '+'."""
    return [r for r in load_all_raw(path) if "error" not in r]


def load_all_raw(path):
    R = []
    for p in path.split("+"):
        for f in sorted(g for g in glob.glob(f"{p}/*.json") if not g.endswith("summary.json")):
            R += json.load(open(f))
    return R


def methods(theta, theta_p1):
    def static_any(r, stages=("units", "loops", "power", "spec")):
        return any(r["static"][s] for s in stages)

    def hstar(r):
        hs = r.get("H_star")
        return hs is not None and r["H"] > float(hs)

    def rt_struct(r):
        return fnum(r.get("R_struct")) > max(TAU_STRUCT, GAMMA * abs(fnum(r.get("R_disc"))))

    def rt_acc(r):
        return fnum(r.get("sd_err")) > TAU_ACC

    ex = lambda r: bool(r.get("exec_fail"))
    M = {
        # v2 (decided on W2 dev data): H* is advisory -- it predicts divergence before any run and drives the
        # LLM feedback, but acceptance is decided by the runtime stage (H* is linear and over-conservative for
        # saturating couplings such as clutches).
        "Ours (full cascade)": lambda r: static_any(r) or ex(r) or rt_struct(r) or rt_acc(r),
        "  v1: H* as hard rejection": lambda r: static_any(r) or hstar(r) or ex(r) or rt_struct(r) or rt_acc(r),
        "  - spec layer (energy-only)": lambda r: static_any(r, ("units", "loops", "power")) or ex(r)
        or rt_struct(r) or rt_acc(r),
        "  - runtime stage (static + H*)": lambda r: static_any(r) or hstar(r),
        "  static certificates only": lambda r: static_any(r),
        "  runtime only (Richardson)": lambda r: ex(r) or rt_struct(r) or rt_acc(r),
        "B1 FMI/SSP importer check": lambda r: bool(r["B1"]),
        "B2 execution-only": ex,
        "B4 power-ratio invariant (1%)": lambda r: fnum(r.get("B4")) > 0.01,
        "B5 energy residual, tuned theta": lambda r: fnum(r.get("R_H")) > theta,
        "B8 Phase-1 cascade": lambda r: (r.get("B8_static") is not None) or fnum(r.get("R_H")) > theta_p1,
        "B9 step-doubling error only": lambda r: ex(r) or rt_acc(r),
    }
    return M


def tune_theta(R, max_fa=0.02):
    ok = sorted(fnum(r.get("R_H")) for r in R if r["seed"] in CALIB_SEEDS and r["cls"] == "correct" and not r["bwrong"])
    if not ok:
        return 0.05
    k = int(math.floor((1 - max_fa) * len(ok)))
    return ok[min(k, len(ok) - 1)] * 1.0000001


STRUCTURAL = {"sign_flip", "scale_error", "missing_path", "wrong_target", "unit_offset", "energy_neutral"}


def main(path, calib_path=None):
    R = load(path)
    for r in R:
        r["bwrong"] = bool(r["wrong"])           # behavioural truth (NRMSE > 5% or failed run)
        r["wrong"] = r["cls"] in STRUCTURAL or r["bwrong"]   # structural OR behavioural truth
    Rc = R
    if calib_path:
        Rc = load(calib_path)
        for r in Rc:
            r["bwrong"] = bool(r["wrong"])
        global CALIB_SEEDS
        CALIB_SEEDS = {r["seed"] for r in Rc}
    theta = tune_theta(Rc)
    M = methods(theta, theta)
    test = [r for r in R if r["seed"] not in CALIB_SEEDS] if not calib_path else R
    out = {"n_all": len(R), "n_test": len(test), "theta_B5": theta}
    print(f"records {len(R)} (test split {len(test)}), tuned theta (B5/B8) = {theta:.4g}")
    classes = sorted({r["cls"] for r in R})
    wrong_t = [r for r in test if r["wrong"]]
    right_t = [r for r in test if not r["wrong"]]
    benign = [r for r in test if r["cls"] in STRUCTURAL and not r["bwrong"]]
    print(f"test: {len(wrong_t)} wrong (structural or behavioural), {len(right_t)} correct couplings with acceptable "
          f"accuracy; {len(benign)} structural faults are behaviourally benign (<5% NRMSE)")
    hdr = f"{'method':34s} {'recall':>16s} {'false alarms':>16s} " + " ".join(f"{c[:9]:>9s}" for c in classes)
    print(hdr)
    rows = {}
    flags = {}
    for name, f in M.items():
        fw = [f(r) for r in wrong_t]
        fr = [f(r) for r in right_t]
        flags[name] = fw
        rec = wilson(sum(fw), len(fw))
        fa = wilson(sum(fr), len(fr))
        per = {}
        for c in classes:
            cw = [f(r) for r in wrong_t if r["cls"] == c]
            per[c] = (sum(cw), len(cw))
        rows[name] = {"recall": rec, "fa": fa, "per": per, "k": sum(fw), "n": len(fw), "kfa": sum(fr), "nfa": len(fr)}
        cells = " ".join(f"{(str(k) + '/' + str(n)) if n else '-':>9s}" for (k, n) in per.values())
        print(f"{name:34s} {rec[0] * 100:5.1f}% [{rec[1] * 100:4.1f},{rec[2] * 100:5.1f}] "
              f"{fa[0] * 100:5.1f}% [{fa[1] * 100:4.1f},{fa[2] * 100:5.1f}] {cells}")
    ours = flags["Ours (full cascade)"]
    print("\nExact McNemar (paired, wrong couplings, test split): ours vs baseline")
    mc = {}
    for name in M:
        if name.startswith("Ours") or name.startswith("  "):
            continue
        b = flags[name]
        n10 = sum(1 for x, y in zip(ours, b) if x and not y)
        n01 = sum(1 for x, y in zip(ours, b) if y and not x)
        p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
        mc[name] = (n10, n01, p)
        print(f"  {name:34s} ours-only {n10:4d}  baseline-only {n01:4d}  p = {p:.2e}")
    # residual separation diagnostics (all seeds)
    cp = [fnum(r["R_struct"]) for r in R if r["cls"] in ("correct", "step_too_coarse") and not r["wrong"]]
    en = [fnum(r["R_struct"]) for r in R if r["cls"] == "energy_neutral"]
    st = [fnum(r["R_struct"]) for r in R if r["cls"] in ("sign_flip", "scale_error", "missing_path")
          and np.isfinite(fnum(r["R_struct"]))]
    print(f"\nR_struct: accurate correct couplings max {max(cp):.2e} (n={len(cp)}); energy-neutral faults median "
          f"{np.median(en):.2e} max {max(en):.2e}; finite structural faults median {np.median(st):.2f} "
          f"min {min(st):.2e}")
    # step certificate vs reality
    hs = [r for r in R if r.get("H_star") is not None and r["cls"] in ("correct", "step_too_coarse")]
    div = [(r["H"] > float(r["H_star"]), r["exec_fail"] or not np.isfinite(fnum(r["nrmse"]))) for r in hs]
    tp = sum(a and b for a, b in div); fp = sum(a and not b for a, b in div)
    fn_ = sum(b and not a for a, b in div); tn = sum((not a) and (not b) for a, b in div)
    print(f"H* certificate vs divergence/blow-up: TP {tp} FP {fp} FN {fn_} TN {tn}")
    # cost
    tc = [fnum(r.get("t_cert")) for r in R if r.get("t_cert") is not None]
    trn = [fnum(r.get("t_runs")) for r in R if r.get("t_runs") is not None]
    print(f"cost: certificate (pilot + linearisation + H*) median {np.median(tc):.2f}s; runs at H and H/2 median "
          f"{np.median(trn):.2f}s")
    errs = sum(1 for r in load_all_raw(path) if "error" in r)
    print(f"records excluded because the pipeline raised an error: {errs}")
    out.update({"rows": rows, "mcnemar": mc, "hstar_confusion": [tp, fp, fn_, tn], "errors": errs})
    json.dump(out, open(f"{path.split('+')[0]}/summary{'_combined' if '+' in path else ''}.json", "w"),
              default=str, indent=1)
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
