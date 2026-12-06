import json, sys, math, numpy as np
from collections import Counter, defaultdict
from cosimcert import systems as S
from cosimcert.master import load_system
from cosimcert.certify import Meta, certify_static
from cosimcert.linearize import feedthrough_jacobians
from cosimcert.faults import candidates
from cosimcert.model import Monolithic
from cosimcert.repair import repair
from cosimcert.bench import nrmse
seeds=[int(x) for x in sys.argv[1].split(",")]
stats=defaultdict(Counter)
import os
for fn in (S.ALL_W2 if os.environ.get("W2") else S.ALL):
    for sd in seeds:
        s=fn(np.random.default_rng(sd)); cs=load_system(s); meta=Meta(cs.units); D=feedthrough_jacobians(cs.units,meta)
        t,ref=Monolithic(s.comps,s.conns).simulate(s.stop_time,np.linspace(0,s.stop_time,241))
        for c in candidates(s,meta,np.random.default_rng(1000+sd)):
            if c["cls"] in ("correct","step_too_coarse"): continue
            rep=certify_static(meta,c["conns"],s.facts,D)
            if rep.ok: stats[c["cls"]]["not_flagged"]+=1; continue
            fixed,edits=repair(meta,c["conns"],s.facts,D)
            if fixed is None: stats[c["cls"]]["abstain"]+=1; continue
            cs.set_conns(fixed); tr=cs.run(s.H_nom,s.stop_time)
            e=nrmse(tr,t,ref,s.observables)
            same=sorted((x.src,x.dst,round(x.gain,9),round(x.offset,6)) for x in fixed)==sorted((x.src,x.dst,round(x.gain,9),round(x.offset,6)) for x in s.conns)
            stats[c["cls"]]["repaired_ok" if e<=0.05 else "repaired_bad"]+=1
            stats[c["cls"]]["identical_to_truth"]+=int(same)
        cs.set_conns(s.conns)
tot=Counter()
for k,v in stats.items(): print(f"{k:16s}",dict(v)); tot.update(v)
print("TOTAL",dict(tot))
json.dump({k:dict(v) for k,v in stats.items()},open(f"results/repair_{sys.argv[1].replace(',','_')}.json","w"),indent=1)
