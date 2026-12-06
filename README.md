# cosimcert — certified verification of LLM-proposed FMU couplings

Week-1 build of the HMDS 2027 full paper ("Certify, Don't Just Check"). Everything below was produced
by the code in this folder; numbers are from `results/heldout_report.txt`.

## What is built

| Module | Stage | What it does |
|---|---|---|
| `fmugen.py` | FMU factory | Symbolic component spec → C → **real FMI 2.0 ME+CS FMU** (UnitDefinitions with factor/offset, ModelStructure dependencies, analytic directional derivatives, get/set FMU state). All FMUs pass `fmpy.validation`. |
| `library.py`, `systems.py` | Benchmark | 12 components in 5 domains (rotational, translational, electrical, hydraulic, thermal) with MSL across/through conventions and mixed declared units (rpm, bar, l/min, degC, mA, N.mm, kN, mm/s). 7 coupled systems incl. a gyrator (motor→pump), a cross-domain transformer (piston), an electro-thermal loop with T-dependent resistance, and a natural algebraic loop. |
| `model.py` | Ground truth | Independent monolithic ODE (Radau, rtol 1e-9) per system. |
| `master.py` | Co-simulation | Jacobi / Gauss–Seidel master over the FMUs (FMPy), ZOH, fixed-point loop iteration. |
| `certify.py` | C0, C1, C3 | Black-box port inference from metadata; drivenness/port completeness/dimensions/affine-offset checks; loop SCCs with contractivity; **multiport Dirac certificate Ψ = sym(M G) = 0** (lossless / passive / active, with localisation); thermal rule; **spec layer** (stated moduli + default identity contract). |
| `linearize.py` | C2 a priori | FMU linearisation via `fmi2GetDirectionalDerivative`; Jacobi step matrix A_cs(H) = Φ + Γ(I−GD)⁻¹GC; **step certificate H\*** (no spurious unstable mode). |
| `runtime.py` | C2 a posteriori | Black-box bond energy residual from communication points; **R(H) = κH + O(H²)** for power-conserving couplings; **Richardson split** R_struct = 2R(H/2) − R(H). |
| `repair.py` | C4 | Minimal certified repair (projection onto Ψ = 0 ∩ spec); abstains when port pairing is ambiguous. |
| `faults.py`, `bench.py`, `analyze.py` | Evaluation | Mutation faults, 6 baselines, Wilson CIs, exact McNemar. |
| `llm_harness.py` | LLM study | Propose→certify→feedback loop for any OpenAI-compatible endpoint; 5 feedback regimes; full JSONL logs. |

## Held-out results (seeds 4–7, 28 system instances, 772 candidate couplings)

Rules frozen on the dev split (seeds 0–3, 776 candidates) before the held-out run. "Wrong" = structurally faulty
coupling or > 5 % NRMSE vs. the monolithic reference.

| Method | Recall on 690 wrong | False alarms on 82 correct |
|---|---|---|
| **Ours, full cascade** | **99.7 %** [98.9, 99.9] | 8.5 % [4.2, 16.6] (all at the 5 % accuracy boundary) |
| Ours, static certificates only | 91.6 % (misses only too-coarse steps) | **0.0 %** [0, 4.5] |
| B1 FMI/SSP importer check | 41.3 % | 29.3 % |
| B2 execution-only | 25.4 % | 0.0 % |
| B4 power-ratio invariant (Frochte & Schmidt style) | 68.7 % | 0.0 % |
| B5 energy residual, tuned θ | 91.4 % | 15.9 % |
| B8 Phase-1 cascade (our abstract) | 96.4 % | 45.1 % |
| B9 step-doubling only | 35.9 % | 8.5 % |

* Ours vs every baseline: exact McNemar p ≤ 2.4e-7; no fault was caught by a baseline and missed by ours.
* **Energy-neutral faults** (inverted/ignored gear ratio, per-rev vs per-rad, cm² as m², consistent rpm factor):
  energy-only methods catch 25/58 (only when the wrong dynamics also hurt accuracy); R_struct median 2.3e-4,
  i.e. invisible. The spec layer catches 58/58.
* **Residual law:** log-log slope of R vs H = 1.00–1.07 (1.20 for one system near its stability limit; 2 systems not measurable because 4×H_nom exceeds H\*); R_struct ≤ 0.021 on correct couplings
  vs median 2.0 on structural faults.
* **Step certificate H\*:** never certified a step that diverged (FN 0/38); conservative on 18 runs.
* **Certified repair:** 542/542 repairs identical to the ground-truth coupling, 0 wrong, 90 abstentions
  (all wrong-target cases).
* Cost per proposal: certificate 0.6 s median; two runs (H, H/2) 1.2 s median.
* Phase-1 cascade's false alarms come from rules this work generalises: it rejects every correct gyrator
  or piston coupling (unequal SI dimensions) and every algebraic loop.

## Reproduce

```bash
pip install fmpy numpy scipy sympy networkx pytest
python -m pytest -q tests                                  # 24 tests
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
2. 7 system topologies × parameter draws. Reviewers will count topologies, so expand toward ≥ 15–20.
3. Faults are mutations; the natural LLM fault distribution (≥ 6 models) is not yet measured.
4. The Richardson factor γ = 0.75 was set on the dev split; the held-out split confirms it.
5. Detectability result is implemented and verified empirically; the written proof is still to do.
