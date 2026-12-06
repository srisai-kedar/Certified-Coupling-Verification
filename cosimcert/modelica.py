"""OpenModelica export path: Component spec -> Modelica model -> FMU built by OMC.

    python -m cosimcert.modelica om_build            # writes CosimcertModels.mo, build.mos, manifest.json
    cd om_build && omc build.mos                     # OpenModelica >= 1.22 (Windows/Linux)
    set COSIMCERT_BACKEND=om & set COSIMCERT_OM_DIR=om_build
    python -m cosimcert.bench results/om_heldout 4,5,6,7

One FMU per component *type* (equations + declared units); parameter values are set at instantiation,
so every benchmark draw reuses the same tool-exported FMUs. Interface variables are top-level connector
members (``flange.w``), exactly the names our own exporter uses, so the verifier code is unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys

import numpy as np
import sympy as sp

from .spec import Component
from .units import unit


def _mo_expr(e) -> str:
    s = sp.sstr(sp.sympify(e), full_prec=False)
    s = s.replace("**", "^")
    s = re.sub(r"\bAbs\(", "abs(", s)
    s = re.sub(r"\bsign\(", "sign(", s)
    return s


def _ren(c: Component):
    ren = {}
    for u in c.inputs:
        ren[u.s] = sp.Symbol("u_" + u.s.name, real=True)
    return ren


def model_text(c: Component, model_name: str) -> str:
    ren = _ren(c)
    ports = {}
    for u in c.inputs:
        if "." in u.name:
            ports.setdefault(u.name.split(".")[0], []).append(("input", u.name.split(".", 1)[1], u.unit))
    for (v, _) in c.outputs:
        if "." in v.name:
            ports.setdefault(v.name.split(".")[0], []).append(("output", v.name.split(".", 1)[1], v.unit))
    L = [f'model {model_name} "{c.description}"']
    for pn, members in ports.items():
        L.append(f"  connector Port_{pn}")
        for (cz, nm, un) in members:
            L.append(f'    {cz} Real {nm}(unit="{un}");')
        L.append(f"  end Port_{pn};")
        L.append(f"  Port_{pn} {pn};")
    for p in c.params:
        L.append(f'  parameter Real {p.s.name}(unit="{p.unit}") = {p.value!r} "{p.desc}";')
    for x in c.states:
        L.append(f'  parameter Real {x.s.name}_start = {x.start!r};')
        L.append(f'  Real {x.s.name}(start = {x.s.name}_start, fixed = true);')
    for u in c.inputs:
        L.append(f"  Real u_{u.s.name} \"{u.name} in SI\";")
    L.append("equation")
    for u in c.inputs:
        U = unit(u.unit)
        L.append(f"  u_{u.s.name} = {U.factor!r} * {u.name} + {U.offset!r};")
    for x in c.states:
        L.append(f"  der({x.s.name}) = {_mo_expr(sp.sympify(c.der[x.name]).xreplace(ren))};")
    for (v, e) in c.outputs:
        U = unit(v.unit)
        L.append(f"  {v.name} = (({_mo_expr(sp.sympify(e).xreplace(ren))}) - {U.offset!r}) / {U.factor!r};")
    L.append(f"end {model_name};")
    return "\n".join(L)


def structure_key(c: Component) -> str:
    txt = model_text(c, "M")
    txt = re.sub(r"(parameter Real \w+\(unit=\"[^\"]*\"\)) = [^ ]+", r"\1 = P", txt)
    txt = re.sub(r"(parameter Real \w+_start) = [^;]+;", r"\1 = S;", txt)
    return hashlib.md5(txt.encode()).hexdigest()[:12]


def export_all(out_dir, system_fns=None, seeds=range(8)):
    from . import systems as S
    os.makedirs(out_dir, exist_ok=True)
    models, manifest = {}, {}
    for fn in (system_fns or S.ALL):
        for sd in seeds:
            s = fn(np.random.default_rng(sd))
            for inst, c in s.comps.items():
                k = structure_key(c)
                if k not in models:
                    name = f"{c.ident}_{k}"
                    models[k] = model_text(c, name)
                    manifest[k] = {"model": name, "fmu": f"{name}.fmu", "component": c.name}
    pkg = "package CosimcertModels\n" + "\n".join(models.values()) + "\nend CosimcertModels;\n"
    with open(os.path.join(out_dir, "CosimcertModels.mo"), "w") as fh:
        fh.write(pkg)
    mos = ['loadFile("CosimcertModels.mo"); getErrorString();']
    for k, m in manifest.items():
        mos.append(f'buildModelFMU(CosimcertModels.{m["model"]}, version="2.0", fmuType="me_cs", '
                   f'fileNamePrefix="{m["model"]}", platforms={{"static"}}); getErrorString();')
    with open(os.path.join(out_dir, "build.mos"), "w") as fh:
        fh.write("\n".join(mos) + "\n")
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    return manifest


def om_params(c: Component) -> dict:
    """Parameter values (and state starts) of one benchmark draw, set on the OM FMU at instantiation."""
    d = {p.s.name: p.value for p in c.params}
    d.update({f"{x.s.name}_start": x.start for x in c.states})
    return d


def om_fmu(c: Component):
    """Backend hook used by master.fmu_for when COSIMCERT_BACKEND=om."""
    d = os.environ["COSIMCERT_OM_DIR"]
    man = json.load(open(os.path.join(d, "manifest.json")))
    k = structure_key(c)
    if k not in man:
        raise KeyError(f"no OpenModelica FMU for component type of {c.name} (key {k}); re-run export_all + omc")
    return os.path.join(d, man[k]["fmu"])


if __name__ == "__main__":
    m = export_all(sys.argv[1] if len(sys.argv) > 1 else "om_build")
    print(f"{len(m)} component types written")
