# CLAUDE.md — Certified Coupling Verification (HMDS 2027 paper)

Goal: full paper for HMDS 2027 (Tokyo, Springer *Mechanisms and Machine Science*, 6–10 pages, due 31 Jan 2027),
"Certify, Don't Just Check": certified verification of LLM-proposed couplings between black-box FMUs.
Target reviewer score 9/10. Every number in the paper must come from an artifact in `results/`.

## Layout
- `cosimcert/` — library (see README table). `tests/` — pytest (must stay green).
- `results/pilot`, `results/w2_dev` — dev split (seeds 0–3). `results/heldout`, `results/w2_heldout` — held-out (seeds 4–7).
  Decision rules (`analyze.py`: TAU_STRUCT, GAMMA, TAU_ACC) are FROZEN. Never tune on held-out seeds.

## Tasks that must run on the laptop (not possible in the cloud workspace)
1. **OpenModelica FMUs** (closes the "self-made FMUs" reviewer objection)
   ```powershell
   python -m cosimcert.modelica om_build
   cd om_build; omc build.mos; cd ..
   $env:COSIMCERT_BACKEND="om"; $env:COSIMCERT_OM_DIR="om_build"
   python -m pytest -q tests
   python -m cosimcert.bench results/om_heldout 4,5,6,7
   python -m cosimcert.analyze results/om_heldout results/pilot
   ```
   Check: every OM FMU passes `fmpy.validation.validate_fmu`; note which units OM exported without a
   BaseUnit (`Meta.unit_fallbacks`) — report this in the paper. If OM rejects a non-SI unit string, keep the
   string and record it; do not silently convert.
2. **LLM study** (needs an API key in `.env` or env vars; never commit keys)
   ```powershell
   $env:LLM_BASE_URL="https://openrouter.ai/api/v1"; $env:LLM_API_KEY="..."; $env:LLM_MODEL="openai/gpt-oss-120b"
   foreach ($fb in "none","compile","units","full","full+repair") { python -m cosimcert.llm_harness results/llm --feedback $fb --seeds 0,1,2,3,4 --rounds 5 }
   ```
   Repeat for ≥ 6 models; freeze exact model IDs in `results/llm/MODELS.md` before running.

## Conventions
- Through variables positive INTO components (MSL). Connections are raw-unit `in = gain*out + offset`.
- Commit results JSON with the code that produced them. Commit messages end with the Co-Authored-By line.
