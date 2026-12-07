"""LLM study harness: propose -> certify -> feedback loop on the benchmark systems.

Any OpenAI-compatible chat endpoint works (OpenAI, OpenRouter, Together, vLLM, Ollama...):
    export LLM_BASE_URL=https://openrouter.ai/api/v1   LLM_API_KEY=...   LLM_MODEL=openai/gpt-oss-120b
    python -m cosimcert.llm_harness out_dir --seeds 0,1,2,3,4 --rounds 5 --feedback full
Feedback regimes: none | compile (B1) | units | full (our cascade) | full+repair (C4 suggestions).
Every request/response is logged verbatim (JSONL) for the paper's artifact.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
import urllib.error
import urllib.request

import numpy as np

from . import systems as S
from .bench import nrmse, tool_check
from .certify import Meta, certify_static, check_units
from .linearize import feedthrough_jacobians, linearize_system
from .master import load_system
from .model import Conn, Monolithic
from .repair import repair
from .runtime import richardson, step_doubling_error

SYSTEM_PROMPT = (
    "You couple black-box FMUs (FMI 2.0 co-simulation) into a working multi-domain simulation. "
    "Each connection sets one FMU input from one FMU output as  input = gain * output + offset, in the DECLARED "
    "units of the two variables (no automatic unit conversion). Port variables follow Modelica conventions: "
    "through variables (torque, force, current, volume flow, heat flow) are positive INTO the component. "
    "Reply with JSON only: {\"connections\": [{\"src\": \"inst.var\", \"dst\": \"inst.var\", \"gain\": number, "
    "\"offset\": number}], \"step\": number (communication step in seconds)}.")


def metadata_table(meta: Meta):
    lines = []
    for ref in sorted(meta.causality):
        u = meta.si[ref]
        lines.append(f"  {ref:32s} {meta.causality[ref]:6s} unit={u.name}")
    ft = [f"  {o} depends directly on {', '.join(i)}" for o, i in sorted(meta.ft.items()) if i]
    return "Variables:\n" + "\n".join(lines) + ("\nDirect feedthrough:\n" + "\n".join(ft) if ft else "")


def build_prompt(system, meta):
    return (f"Task: {system.description}\nSimulate {system.stop_time} s. Choose the communication step so the "
            f"coupled result is within 5% of a monolithic reference.\n\n{metadata_table(meta)}")


# Free, no-card tiers (all OpenAI-compatible). Keys come from .env / environment, never from the code.
PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "cerebras": ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}


def load_env(path=".env"):
    if os.path.exists(path):
        for line in open(path):
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.strip().split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def call_llm(messages, model, base, key, temperature=0.7, seed=None, timeout=300, retries=8):
    """Chat completion with exponential back-off on rate limits (HTTP 429/503) -- free tiers are rate-limited."""
    body = {"model": model, "messages": messages, "temperature": temperature}
    if seed is not None and "gemini" not in base:
        body["seed"] = seed
    delay = 10.0
    for attempt in range(retries):
        req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read())
            return out["choices"][0]["message"]["content"], out.get("usage", {})
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < retries - 1:
                ra = e.headers.get("retry-after")
                time.sleep(float(ra) if ra and ra.replace(".", "").isdigit() else delay)
                delay = min(delay * 2, 600)
                continue
            raise


def list_models(provider):
    base, env = PROVIDERS[provider]
    req = urllib.request.Request(base.rstrip("/") + "/models", headers={"Authorization": f"Bearer {os.environ[env]}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return sorted(m["id"] for m in json.loads(r.read())["data"])


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in reply")
    d = json.loads(m.group(0))
    conns = [Conn(c["src"], c["dst"], float(c.get("gain", 1.0)), float(c.get("offset", 0.0))) for c in d["connections"]]
    return conns, float(d["step"])


def verify(regime, system, meta, D, cs, conns, H):
    """Returns (accepted, feedback_text)."""
    if regime == "none":
        return True, ""
    if regime == "compile":
        return (not tool_check(meta, conns)), "Connection check failed: causality, multiple drivers or unit dimension mismatch."
    if regime == "units":
        v = check_units(meta, conns)
        return (not v), "\n".join(str(x) for x in v)
    rep = certify_static(meta, conns, system.facts, D)
    msgs = [str(v) for v in rep.violations]
    if not msgs:
        comps = linearize_system(cs, meta, conns, H_probe=min(1e-4, H / 4), checkpoints=(0.0, system.stop_time / 2, system.stop_time))
        hs = min(c.H_star() for c in comps)
        if H > hs:
            msgs.append(f"[step:UNSTABLE] the linearised co-simulation is unstable for step {H:g} s; certified stable "
                        f"up to {hs:.3g} s")
        else:
            cs.set_conns(conns)
            a, b = cs.run(H, system.stop_time), cs.run(H / 2, system.stop_time)
            rr = richardson(meta, conns, a, b) if not a.diverged else []
            for x in rr:
                if abs(x["R_struct"]) > max(0.01, 0.75 * abs(x["R_disc"])):
                    msgs.append(f"[runtime:ENERGY] bond {x['ports']} creates/destroys energy (structural residual "
                                f"{x['R_struct']:.3g})")
            e = step_doubling_error(a, b, system.observables)
            if not np.isfinite(e) or e > 0.05:
                msgs.append(f"[runtime:ACCURACY] estimated error {e:.3g} > 5% at step {H:g} s; reduce the step")
    if msgs and regime == "full+repair":
        fixed, edits = repair(meta, conns, system.facts, D)
        if fixed is not None and edits:
            msgs.append("Suggested certified repair: " + "; ".join(edits))
    return (not msgs), "\n".join(msgs)


def run(out_dir, seeds, rounds, regime, model, base, key, systems=None, temperature=0.7):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"log_{regime}_{re.sub('[^0-9a-zA-Z]', '_', model)}.jsonl")
    done = set()
    if os.path.exists(path):  # resume: free tiers run out mid-study; skip finished (system, seed)
        for line in open(path):
            try:
                d = json.loads(line)
                done.add((d["system"], d["seed"]))
            except Exception:  # noqa
                pass
    log = open(path, "a")
    for fn in (systems or S.ALL):
        for sd in seeds:
            if (fn().name, sd) in done:
                continue
            system = fn(np.random.default_rng(sd))
            cs = load_system(system)
            meta = Meta(cs.units)
            D = feedthrough_jacobians(cs.units, meta)
            t_ref, ref = Monolithic(system.comps, system.conns).simulate(system.stop_time,
                                                                          np.linspace(0, system.stop_time, 241))
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": build_prompt(system, meta)}]
            rec = {"system": system.name, "seed": sd, "model": model, "regime": regime, "rounds": []}
            for k in range(rounds + 1):
                t0 = time.time()
                try:
                    text, usage = call_llm(msgs, model, base, key, temperature, seed=sd)
                    conns, H = parse(text)
                    ok, fb = verify(regime, system, meta, D, cs, conns, H)
                except Exception as e:  # noqa
                    text, usage, conns, H, ok, fb = locals().get("text", ""), {}, None, None, False, f"Invalid reply: {e}"
                truth = math.inf
                if conns is not None:
                    try:
                        cs.set_conns(conns)
                        truth = nrmse(cs.run(H, system.stop_time), t_ref, ref, system.observables)
                    except Exception:  # noqa
                        truth = math.inf
                rec["rounds"].append({"k": k, "reply": text, "usage": usage, "accepted": ok, "feedback": fb,
                                      "nrmse": truth, "correct": bool(truth <= 0.05), "secs": time.time() - t0})
                if ok or regime == "none":
                    break
                msgs += [{"role": "assistant", "content": text},
                         {"role": "user", "content": "The verifier rejected this coupling:\n" + fb + "\nReturn a corrected JSON."}]
            log.write(json.dumps(rec, default=str) + "\n")
            log.flush()


if __name__ == "__main__":
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--provider", choices=sorted(PROVIDERS), default=None,
                    help="free provider; key read from its env var (e.g. GROQ_API_KEY in .env)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--feedback", default="full", choices=["none", "compile", "units", "full", "full+repair"])
    ap.add_argument("--temperature", type=float, default=0.7)
    a = ap.parse_args()
    if a.provider:
        base, env = PROVIDERS[a.provider]
        key = os.environ[env]
        if a.list_models:
            print("\n".join(list_models(a.provider)))
            raise SystemExit
        model = a.model
    else:
        base, key, model = (os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1"), os.environ["LLM_API_KEY"],
                            a.model or os.environ["LLM_MODEL"])
    run(a.out, [int(x) for x in a.seeds.split(",")], a.rounds, a.feedback, model, base, key,
        temperature=a.temperature)
