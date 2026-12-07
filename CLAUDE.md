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
2. **LLM study — free tiers only (no card, $0)**. Put keys in `.env` (git-ignored), one per provider:
   `GROQ_API_KEY=...`, `GEMINI_API_KEY=...`, `CEREBRAS_API_KEY=...`, `MISTRAL_API_KEY=...`, `OPENROUTER_API_KEY=...`
   ```powershell
   python -m cosimcert.llm_harness x --provider groq --list-models      # pick and freeze IDs in results/llm/MODELS.md
   foreach ($fb in "none","full","full+repair") {
     python -m cosimcert.llm_harness results/llm --provider groq --model openai/gpt-oss-120b --feedback $fb --seeds 0,1,2 --rounds 4 }
   ```
   Runs resume automatically and back off on rate limits, so re-run the same command the next day when a daily
   quota is used up. Target: 6 models from >= 3 providers x 17 systems x 3 seeds x 3 regimes.

## Conventions
- Through variables positive INTO components (MSL). Connections are raw-unit `in = gain*out + offset`.
- Commit results JSON with the code that produced them. Commit messages end with the Co-Authored-By line.
