# cosimcert — certified verification of LLM-proposed FMU couplings

Week-1 build of the HMDS 2027 full paper ("Certify, Don't Just Check"). Everything below was produced
by the code in this folder; numbers are from `results/heldout_report.txt`.

## What is built

| Module | Stage | What it does |
|---|---|---|
| `fmugen.py` | FMU factory | Symbolic component spec → C → **real FMI 2.0 ME+CS FMU** (UnitDefinitions with factor/offset, ModelStructure dependencies, analytic directional derivatives, get/set FMU state). All FMUs pass `fmpy.validation`. |
| `library.py`, `systems.py` | Benchmark | 21 components in 6 domains (incl. electromagnetic) (rotational, translational, electrical, hydraulic, thermal) with MSL across/through conventions and mixed declared units (rpm, bar, l/min, degC, mA, N.mm, kN, mm/s). 17 coupled topologies incl. a gyrator (motor→pump), a cross-domain transformer (piston), an electro-thermal loop with T-dependent resistance, and a natural algebraic loop. |
| `model.py` | Ground truth | Independent monolithic ODE (Radau, rtol 1e-9) per system. |
| `master.py` | Co-simulation | Jacobi / Gauss–Seidel master over the FMUs (FMPy), ZOH, fixed-point loop iteration. |
| `certify.py` | C0, C1, C3 | Black-box port inference from metadata; drivenness/port completeness/dimensions/affine-offset checks; loop SCCs with contractivity; **multiport Dirac certificate Ψ = sym(M G) = 0** (lossless / passive / active, with localisation); thermal rule; **spec layer** (stated moduli + default identity contract). |
| `linearize.py` | C2 a priori | FMU linearisation via `fmi2GetDirectionalDerivative`; Jacobi step matrix A_cs(H) = Φ + Γ(I−GD)⁻¹GC; **step certificate H\*** (no spurious unstable mode). |
| `runtime.py` | C2 a posteriori | Black-box bond energy residual from communication points; **R(H) = κH + O(H²)** for power-conserving couplings; **Richardson split** R_struct = 2R(H/2) − R(H). |
| `repair.py` | C4 | Minimal certified repair (projection onto Ψ = 0 ∩ spec); abstains when port pairing is ambiguous. |
| `modelica.py` | OM path | Spec → Modelica → OMC-built FMUs (one per component type), params set at instantiation. |
| `faults.py`, `bench.py`, `analyze.py` | Evaluation | Mutation faults, 6 baselines, Wilson CIs, exact McNemar. |
| `llm_harness.py` | LLM study | Propose→certify→feedback loop for any OpenAI-compatible endpoint; 5 feedback regimes; full JSONL logs. |

## Held-out results — 17 topologies (seeds 4–7, 68 system instances, 1,760 candidate couplings)

Rules frozen on the dev split (seeds 0–3). "Wrong" = structurally faulty coupling or > 5 % NRMSE vs. the
monolithic reference. Full table: `results/heldout17_report.txt`.

| Method | Recall on 1,522 wrong | False alarms on 238 correct |
|---|---|---|
| **Ours, full cascade (v2)** | **99.9 %** [99.5, 100.0] | 5.9 % [3.5, 9.6] |
| Ours, static certificates only | 93.3 % (misses only too-coarse steps) | **0.0 %** [0, 1.6] |
| Ours without spec layer (energy-only) | 94.3 % (energy-neutral 46/131) | 5.9 % |
| B1 FMI/SSP importer check | 39.5 % | 29.4 % |
| B2 execution-only | 21.2 % | 0.0 % |
| B4 power-ratio invariant (Frochte & Schmidt style) | 65.1 % | 0.0 % |
| B5 energy residual, tuned θ | 86.5 % | 2.9 % |
| B8 Phase-1 cascade (our abstract) | 96.0 % | 37.0 % |
| B9 step-doubling only | 28.8 % | 5.9 % |

* Ours vs every baseline: exact McNemar p ≤ 3.5e-18; no fault caught by a baseline was missed by ours.
* Remaining false alarms all sit at the 5 % accuracy boundary (true error 3–5 %, step-doubling estimate > 5 %).
* **Energy-neutral faults**: R_struct median 6.9e-5 (invisible to any energy test); the spec layer catches 131/131.
* **Step certificate H\***: 0 false negatives for divergence (57/57 divergent runs predicted before running);
  over-conservative for saturating couplings (clutch, hydrostatic), hence advisory in v2 (see below).
* **Certified repair** (held-out, all 17 topologies): 1,228/1,228 repairs identical to the ground-truth coupling,
  0 wrong, 193 abstentions (all wrong-target cases).
* Cost per proposal: certificate 0.42 s median, two runs (H, H/2) 0.97 s median.

### Rule history (transparent)
* v1 (week 1): H* > H rejected a proposal outright. On the week-2 *dev* split this produced false alarms on
  accurate runs of saturating systems, so v2 (decided on dev data only) makes H* advisory: it is reported to the
  proposer and predicts divergence, while acceptance is decided by the runtime stage. Both versions are reported.
* Label fix: a run whose last communication point fell < 1 step short of T (T/H not an integer) was scored as
  infinite error; 45 records were relabelled by `scripts_relabel.py` (13 week-1 records stayed "wrong").

### Week-1 held-out (7 topologies) for reference
Full cascade (v1) 99.7 % recall / 8.5 % FA; certified repair 542/542 exact, 0 wrong, 90 abstentions.

## Reproduce

```bash
pip install fmpy numpy scipy sympy networkx pytest
python -m pytest -q tests                                  # 54 tests
python -m cosimcert.bench results/pilot 0,1,2,3            # dev split   (~10 min, 2 cores)
python -m cosimcert.bench results/heldout 4,5,6,7          # held-out
python -m cosimcert.analyze results/heldout results/pilot  # tables above
python scripts_repair_eval.py 4,5,6,7                      # repair study
# LLM study (needs an API key; run where the endpoint is reachable)
export LLM_BASE_URL=https://openrouter.ai/api/v1 LLM_API_KEY=... LLM_MODEL=openai/gpt-oss-120b
python -m cosimcert.llm_harness results/llm --feedback full --rounds 5
```

## Honest limitations (to fix before submission)

1. FMUs come from our own exporter (real FMI 2.0 binaries), not OpenModelica/Dymola: OpenModelica was not
   reachable from the build environment. Next: export the same models with OpenModelica on a local machine.
2. 17 topologies × 8 parameter draws; OpenModelica-exported versions pending (see CLAUDE.md).
3. Faults are mutations; the natural LLM fault distribution (≥ 6 models) is not yet measured.
4. γ = 0.75 and the H* rule change were set on dev splits only; held-out splits confirm them.
5. Detectability result is implemented and verified empirically; the written proof is still to do.
