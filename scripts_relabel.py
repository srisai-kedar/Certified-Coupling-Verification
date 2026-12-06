"""Recompute the ground-truth label of records hit by the T/H rounding bug (run ended < 1 step before T)."""
import glob, json, math, sys
import numpy as np
from cosimcert import systems as S
from cosimcert.bench import nrmse
from cosimcert.master import load_system
from cosimcert.model import Monolithic
F = lambda x: math.inf if x in (None, "inf") else float(x)
fixed = 0
for d in sys.argv[1:]:
    for f in sorted(glob.glob(f"{d}/*_*.json")):
        R = json.load(open(f)); todo = [r for r in R if "error" not in r and not math.isfinite(F(r.get("nrmse"))) and not r.get("exec_fail")]
        if not todo: continue
        r0 = todo[0]; fn = next(g for g in S.ALL if g().name == r0["system"])
        s = fn(np.random.default_rng(r0["seed"])); cs = load_system(s)
        t, ref = Monolithic(s.comps, s.conns).simulate(s.stop_time, np.linspace(0, s.stop_time, 241))
        for r in todo:
            assert r["cls"] in ("step_too_coarse", "correct"), r["cls"]
            tr = cs.run(r["H"], s.stop_time)
            r["nrmse"] = nrmse(tr, t, ref, s.observables); r["relabelled"] = True
            r["wrong"] = (not math.isfinite(r["nrmse"])) or r["nrmse"] > 0.05 or r["exec_fail"]
            fixed += 1; print(f, r["note"], "nrmse ->", round(r["nrmse"], 4), "wrong", r["wrong"])
        json.dump(R, open(f, "w"))
print("relabelled", fixed)
