"""Generate and compile FMI 2.0 FMUs (Model Exchange + Co-Simulation) from a Component.

The FMU is a real shared library implementing the full FMI 2.0 C API,
with UnitDefinitions, ModelStructure dependencies (direct feedthrough),
analytic directional derivatives, and get/set FMU state.
Co-simulation doStep integrates with fixed-step RK4 (inputs held, ZOH).
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import uuid
import zipfile
from xml.sax.saxutils import escape

import sympy as sp

from .spec import Component
from .units import BASE, unit

HDR = os.path.join(os.path.dirname(__import__("fmpy").__file__), "c-code")


def _cexpr(e):
    return sp.ccode(sp.sympify(e))


def _arr(vals):
    vals = list(vals) or [0.0]
    return "{" + ", ".join(repr(float(v)) for v in vals) + "}"


def generate_c(c: Component, h_int: float = 1e-4) -> str:
    # rename every symbol to a collision-free C identifier "s_<name>"
    ren = {}
    for o in list(c.states) + list(c.inputs) + list(c.params):
        ren[o.s] = sp.Symbol("s_" + o.s.name, real=True)
    xs = [ren[x.s] for x in c.states]
    us = [ren[u.s] for u in c.inputs]
    ps = [ren[p.s] for p in c.params]
    f = [sp.sympify(c.der[x.name]).xreplace(ren) for x in c.states]
    g = [sp.sympify(e).xreplace(ren) for (_, e) in c.outputs]

    def subst_block(prefix_lines):
        lines = list(prefix_lines)
        for i, s in enumerate(xs):
            lines.append(f"  const double {s} = x[{i}];")
        for i, s in enumerate(us):
            lines.append(f"  const double {s} = u[{i}];")
        for i, s in enumerate(ps):
            lines.append(f"  const double {s} = p[{i}];")
        lines.append("  (void)t;")
        for s in xs + us + ps:
            lines.append(f"  (void){s};")
        return lines

    body_der = subst_block([]) + [f"  dx[{i}] = {_cexpr(e)};" for i, e in enumerate(f)]
    body_out = subst_block([]) + [f"  y[{i}] = {_cexpr(e)};" for i, e in enumerate(g)]
    rows = f + g
    cols = xs + us
    ncol = max(1, len(cols))
    body_jac = subst_block([])
    for i, r in enumerate(rows):
        for j, cj in enumerate(cols):
            d = sp.diff(r, cj)
            if d != 0:
                body_jac.append(f"  J[{i * ncol + j}] = {_cexpr(d)};")

    nx, nu, ny, np_ = len(xs), len(us), len(g), len(ps)
    ufac = [unit(u.unit).factor for u in c.inputs]
    uoff = [unit(u.unit).offset for u in c.inputs]
    yfac = [unit(v.unit).factor for (v, _) in c.outputs]
    yoff = [unit(v.unit).offset for (v, _) in c.outputs]
    pval = [p.value for p in c.params]
    x0 = [x.start for x in c.states]
    u0 = [u.start for u in c.inputs]

    src = TEMPLATE
    rep = {
        "@NX@": str(nx), "@NU@": str(nu), "@NY@": str(ny), "@NP@": str(np_),
        "@UFAC@": _arr(ufac), "@UOFF@": _arr(uoff), "@YFAC@": _arr(yfac), "@YOFF@": _arr(yoff),
        "@PVAL@": _arr(pval), "@X0@": _arr(x0), "@U0@": _arr(u0),
        "@HINT@": repr(float(h_int)), "@NCOL@": str(ncol),
        "@DER@": "\n".join(body_der), "@OUT@": "\n".join(body_out), "@JAC@": "\n".join(body_jac),
    }
    for k, v in rep.items():
        src = src.replace(k, v)
    return src


def _sv(index_name, attrs, real_attrs):
    a = " ".join(f'{k}="{escape(str(v))}"' for k, v in attrs.items())
    r = " ".join(f'{k}="{escape(str(v))}"' for k, v in real_attrs.items())
    return f"    <ScalarVariable {a}>\n      <Real {r}/>\n    </ScalarVariable>"


def generate_md(c: Component, guid: str) -> str:
    ident = c.ident
    used_units = sorted({p.unit for p in c.params} | {u.unit for u in c.inputs}
                        | {v.unit for (v, _) in c.outputs} | {x.unit for x in c.states})
    ud = []
    for un in used_units:
        U = unit(un)
        be = " ".join(f'{b}="{e}"' for b, e in zip(BASE, U.exp) if e != 0)
        extra = ""
        if U.factor != 1.0:
            extra += f' factor="{U.factor!r}"'
        if U.offset != 0.0:
            extra += f' offset="{U.offset!r}"'
        ud.append(f'    <Unit name="{escape(un)}">\n      <BaseUnit {be}{extra}/>\n    </Unit>')

    svs = []
    vr = 0
    idx = {}
    for p in c.params:
        svs.append(_sv(None, {"name": p.name, "valueReference": vr, "causality": "parameter",
                              "variability": "fixed", "initial": "exact", "description": p.desc},
                       {"start": repr(p.value), "unit": p.unit}))
        idx[("p", p.name)] = len(svs)
        vr += 1
    for u in c.inputs:
        svs.append(_sv(None, {"name": u.name, "valueReference": vr, "causality": "input",
                              "variability": "continuous", "description": u.desc},
                       {"start": repr(u.start), "unit": u.unit}))
        idx[("u", u.name)] = len(svs)
        vr += 1
    for (v, _) in c.outputs:
        svs.append(_sv(None, {"name": v.name, "valueReference": vr, "causality": "output",
                              "variability": "continuous", "initial": "calculated", "description": v.desc},
                       {"unit": v.unit}))
        idx[("y", v.name)] = len(svs)
        vr += 1
    for x in c.states:
        svs.append(_sv(None, {"name": x.name, "valueReference": vr, "causality": "local",
                              "variability": "continuous", "initial": "exact"},
                       {"start": repr(x.start), "unit": x.unit}))
        idx[("x", x.name)] = len(svs)
        vr += 1
    for x in c.states:
        svs.append(_sv(None, {"name": f"der({x.name})", "valueReference": vr, "causality": "local",
                              "variability": "continuous", "initial": "calculated"},
                       {"derivative": idx[("x", x.name)]}))
        idx[("dx", x.name)] = len(svs)
        vr += 1

    def deps(expr):
        d = []
        for x in c.states:
            if sp.diff(expr, x.s) != 0:
                d.append(idx[("x", x.name)])
        for u in c.inputs:
            if sp.diff(expr, u.s) != 0:
                d.append(idx[("u", u.name)])
        return " ".join(str(i) for i in sorted(d))

    outs = "\n".join(f'      <Unknown index="{idx[("y", v.name)]}" dependencies="{deps(e)}"/>'
                     for (v, e) in c.outputs)
    ders = "\n".join(f'      <Unknown index="{idx[("dx", x.name)]}" dependencies="{deps(c.der[x.name])}"/>'
                     for x in c.states)
    inits = "\n".join([f'      <Unknown index="{idx[("y", v.name)]}"/>' for (v, _) in c.outputs]
                      + [f'      <Unknown index="{idx[("dx", x.name)]}"/>' for x in c.states])
    ms = "  <ModelStructure>\n"
    if c.outputs:
        ms += f"    <Outputs>\n{outs}\n    </Outputs>\n"
    if c.states:
        ms += f"    <Derivatives>\n{ders}\n    </Derivatives>\n"
    ms += f"    <InitialUnknowns>\n{inits}\n    </InitialUnknowns>\n  </ModelStructure>"

    caps = ('canHandleVariableCommunicationStepSize="true" canGetAndSetFMUstate="true" '
            'providesDirectionalDerivative="true"')
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<fmiModelDescription fmiVersion="2.0" modelName="{escape(c.name)}" guid="{guid}"
  description="{escape(c.description)}" generationTool="cosimcert.fmugen" numberOfEventIndicators="0"
  variableNamingConvention="structured">
  <ModelExchange modelIdentifier="{ident}" {caps.replace('canHandleVariableCommunicationStepSize="true" ', '')}/>
  <CoSimulation modelIdentifier="{ident}" {caps}/>
  <UnitDefinitions>
{chr(10).join(ud)}
  </UnitDefinitions>
  <DefaultExperiment startTime="0" stopTime="1" stepSize="0.001"/>
  <ModelVariables>
{chr(10).join(svs)}
  </ModelVariables>
{ms}
</fmiModelDescription>
"""


def build_fmu(c: Component, outdir: str, h_int: float = 1e-4, keep_build=False) -> str:
    os.makedirs(outdir, exist_ok=True)
    ident = c.ident
    src = generate_c(c, h_int)
    guid = "{" + str(uuid.UUID(hashlib.md5((src + c.name).encode()).hexdigest())) + "}"
    md = generate_md(c, guid)
    bdir = os.path.join(outdir, f"_build_{ident}")
    shutil.rmtree(bdir, ignore_errors=True)
    os.makedirs(os.path.join(bdir, "binaries", "linux64"))
    os.makedirs(os.path.join(bdir, "sources"))
    with open(os.path.join(bdir, "sources", "model.c"), "w") as fh:
        fh.write(src)
    with open(os.path.join(bdir, "modelDescription.xml"), "w") as fh:
        fh.write(md)
    so = os.path.join(bdir, "binaries", "linux64", ident + ".so")
    cmd = ["gcc", "-O2", "-shared", "-fPIC", "-fvisibility=hidden", f"-I{HDR}",
           os.path.join(bdir, "sources", "model.c"), "-o", so, "-lm"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"gcc failed for {ident}:\n{r.stderr}")
    fmu = os.path.join(outdir, ident + ".fmu")
    with zipfile.ZipFile(fmu, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(bdir):
            for fn in files:
                full = os.path.join(root, fn)
                z.write(full, os.path.relpath(full, bdir))
    if not keep_build:
        shutil.rmtree(bdir, ignore_errors=True)
    return fmu


TEMPLATE = r"""/* Generated by cosimcert.fmugen -- FMI 2.0 ME+CS */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "fmi2Functions.h"

#define NX @NX@
#define NU @NU@
#define NY @NY@
#define NP @NP@
#define NCOL @NCOL@
#define HINT @HINT@
#define AX(n) ((n) > 0 ? (n) : 1)
#define VR_U0 (NP)
#define VR_Y0 (NP + NU)
#define VR_X0 (NP + NU + NY)
#define VR_D0 (NP + NU + NY + NX)
#define VR_END (NP + NU + NY + 2 * NX)

static const double UFAC[AX(NU)] = @UFAC@;
static const double UOFF[AX(NU)] = @UOFF@;
static const double YFAC[AX(NY)] = @YFAC@;
static const double YOFF[AX(NY)] = @YOFF@;
static const double PVAL[AX(NP)] = @PVAL@;
static const double X0[AX(NX)] = @X0@;
static const double U0[AX(NU)] = @U0@;

typedef struct {
  double t;
  double p[AX(NP)];
  double x[AX(NX)];
  double uraw[AX(NU)];
  int type;
  fmi2CallbackFunctions cb;
} Comp;

static void model_der(double t, const double *x, const double *u, const double *p, double *dx) {
@DER@
  (void)dx;
}
static void model_out(double t, const double *x, const double *u, const double *p, double *y) {
@OUT@
  (void)y;
}
static void model_jac(double t, const double *x, const double *u, const double *p, double *J) {
@JAC@
  (void)J;
}

static void u_si(const Comp *c, double *u) { for (int i = 0; i < NU; i++) u[i] = UFAC[i] * c->uraw[i] + UOFF[i]; }

static void rk4(Comp *c, double H) {
  int n = (int)ceil(H / HINT - 1e-9); if (n < 1) n = 1;
  double h = H / n, u[AX(NU)], k1[AX(NX)], k2[AX(NX)], k3[AX(NX)], k4[AX(NX)], xt[AX(NX)];
  u_si(c, u);
  for (int s = 0; s < n; s++) {
    double t = c->t;
    model_der(t, c->x, u, c->p, k1);
    for (int i = 0; i < NX; i++) xt[i] = c->x[i] + 0.5 * h * k1[i];
    model_der(t + 0.5 * h, xt, u, c->p, k2);
    for (int i = 0; i < NX; i++) xt[i] = c->x[i] + 0.5 * h * k2[i];
    model_der(t + 0.5 * h, xt, u, c->p, k3);
    for (int i = 0; i < NX; i++) xt[i] = c->x[i] + h * k3[i];
    model_der(t + h, xt, u, c->p, k4);
    for (int i = 0; i < NX; i++) c->x[i] += h / 6.0 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
    c->t += h;
  }
}

FMI2_Export const char *fmi2GetTypesPlatform(void) { return fmi2TypesPlatform; }
FMI2_Export const char *fmi2GetVersion(void) { return fmi2Version; }
FMI2_Export fmi2Status fmi2SetDebugLogging(fmi2Component c, fmi2Boolean l, size_t n, const fmi2String cat[]) { (void)c; (void)l; (void)n; (void)cat; return fmi2OK; }

FMI2_Export fmi2Component fmi2Instantiate(fmi2String name, fmi2Type type, fmi2String guid, fmi2String loc,
                                          const fmi2CallbackFunctions *f, fmi2Boolean vis, fmi2Boolean log) {
  (void)name; (void)guid; (void)loc; (void)vis; (void)log;
  Comp *c = (Comp *)calloc(1, sizeof(Comp));
  if (!c) return NULL;
  c->type = (int)type;
  if (f) c->cb = *f;
  c->t = 0;
  for (int i = 0; i < NP; i++) c->p[i] = PVAL[i];
  for (int i = 0; i < NX; i++) c->x[i] = X0[i];
  for (int i = 0; i < NU; i++) c->uraw[i] = U0[i];
  return (fmi2Component)c;
}
FMI2_Export void fmi2FreeInstance(fmi2Component c) { free(c); }
FMI2_Export fmi2Status fmi2SetupExperiment(fmi2Component c, fmi2Boolean td, fmi2Real tol, fmi2Real t0, fmi2Boolean sd, fmi2Real t1) {
  (void)td; (void)tol; (void)sd; (void)t1; ((Comp *)c)->t = t0; return fmi2OK; }
FMI2_Export fmi2Status fmi2EnterInitializationMode(fmi2Component c) { (void)c; return fmi2OK; }
FMI2_Export fmi2Status fmi2ExitInitializationMode(fmi2Component c) { (void)c; return fmi2OK; }
FMI2_Export fmi2Status fmi2Terminate(fmi2Component c) { (void)c; return fmi2OK; }
FMI2_Export fmi2Status fmi2Reset(fmi2Component cc) {
  Comp *c = (Comp *)cc; c->t = 0;
  for (int i = 0; i < NP; i++) c->p[i] = PVAL[i];
  for (int i = 0; i < NX; i++) c->x[i] = X0[i];
  for (int i = 0; i < NU; i++) c->uraw[i] = U0[i];
  return fmi2OK; }

FMI2_Export fmi2Status fmi2GetReal(fmi2Component cc, const fmi2ValueReference vr[], size_t n, fmi2Real v[]) {
  Comp *c = (Comp *)cc; double u[AX(NU)], y[AX(NY)], dx[AX(NX)];
  u_si(c, u); model_out(c->t, c->x, u, c->p, y); model_der(c->t, c->x, u, c->p, dx);
  for (size_t k = 0; k < n; k++) {
    unsigned r = vr[k];
    if (r < VR_U0) v[k] = c->p[r];
    else if (r < VR_Y0) v[k] = c->uraw[r - VR_U0];
    else if (r < VR_X0) { int i = r - VR_Y0; v[k] = (y[i] - YOFF[i]) / YFAC[i]; }
    else if (r < VR_D0) v[k] = c->x[r - VR_X0];
    else if (r < VR_END) v[k] = dx[r - VR_D0];
    else return fmi2Error;
  }
  return fmi2OK; }
FMI2_Export fmi2Status fmi2SetReal(fmi2Component cc, const fmi2ValueReference vr[], size_t n, const fmi2Real v[]) {
  Comp *c = (Comp *)cc;
  for (size_t k = 0; k < n; k++) {
    unsigned r = vr[k];
    if (r < VR_U0) c->p[r] = v[k];
    else if (r < VR_Y0) c->uraw[r - VR_U0] = v[k];
    else if (r >= VR_X0 && r < VR_D0) c->x[r - VR_X0] = v[k];
    else return fmi2Error;
  }
  return fmi2OK; }
FMI2_Export fmi2Status fmi2GetInteger(fmi2Component c, const fmi2ValueReference vr[], size_t n, fmi2Integer v[]) { (void)c; (void)vr; (void)v; return n ? fmi2Error : fmi2OK; }
FMI2_Export fmi2Status fmi2GetBoolean(fmi2Component c, const fmi2ValueReference vr[], size_t n, fmi2Boolean v[]) { (void)c; (void)vr; (void)v; return n ? fmi2Error : fmi2OK; }
FMI2_Export fmi2Status fmi2GetString(fmi2Component c, const fmi2ValueReference vr[], size_t n, fmi2String v[]) { (void)c; (void)vr; (void)v; return n ? fmi2Error : fmi2OK; }
FMI2_Export fmi2Status fmi2SetInteger(fmi2Component c, const fmi2ValueReference vr[], size_t n, const fmi2Integer v[]) { (void)c; (void)vr; (void)v; return n ? fmi2Error : fmi2OK; }
FMI2_Export fmi2Status fmi2SetBoolean(fmi2Component c, const fmi2ValueReference vr[], size_t n, const fmi2Boolean v[]) { (void)c; (void)vr; (void)v; return n ? fmi2Error : fmi2OK; }
FMI2_Export fmi2Status fmi2SetString(fmi2Component c, const fmi2ValueReference vr[], size_t n, const fmi2String v[]) { (void)c; (void)vr; (void)v; return n ? fmi2Error : fmi2OK; }

FMI2_Export fmi2Status fmi2GetFMUstate(fmi2Component cc, fmi2FMUstate *s) {
  Comp *c = (Comp *)cc; Comp *k = (Comp *)(*s ? *s : malloc(sizeof(Comp))); if (!k) return fmi2Error;
  memcpy(k, c, sizeof(Comp)); *s = (fmi2FMUstate)k; return fmi2OK; }
FMI2_Export fmi2Status fmi2SetFMUstate(fmi2Component cc, fmi2FMUstate s) { memcpy(cc, s, sizeof(Comp)); return fmi2OK; }
FMI2_Export fmi2Status fmi2FreeFMUstate(fmi2Component c, fmi2FMUstate *s) { (void)c; free(*s); *s = NULL; return fmi2OK; }
FMI2_Export fmi2Status fmi2SerializedFMUstateSize(fmi2Component c, fmi2FMUstate s, size_t *n) { (void)c; (void)s; *n = sizeof(Comp); return fmi2OK; }
FMI2_Export fmi2Status fmi2SerializeFMUstate(fmi2Component c, fmi2FMUstate s, fmi2Byte b[], size_t n) { (void)c; if (n < sizeof(Comp)) return fmi2Error; memcpy(b, s, sizeof(Comp)); return fmi2OK; }
FMI2_Export fmi2Status fmi2DeSerializeFMUstate(fmi2Component c, const fmi2Byte b[], size_t n, fmi2FMUstate *s) {
  (void)c; if (n < sizeof(Comp)) return fmi2Error; Comp *k = (Comp *)malloc(sizeof(Comp)); memcpy(k, b, sizeof(Comp)); *s = k; return fmi2OK; }

FMI2_Export fmi2Status fmi2GetDirectionalDerivative(fmi2Component cc, const fmi2ValueReference vU[], size_t nU,
    const fmi2ValueReference vK[], size_t nK, const fmi2Real dvK[], fmi2Real dvU[]) {
  Comp *c = (Comp *)cc; double u[AX(NU)];
  static double J[AX((NX + NY) * NCOL)];
  memset(J, 0, sizeof(J)); u_si(c, u); model_jac(c->t, c->x, u, c->p, J);
  for (size_t a = 0; a < nU; a++) {
    unsigned r = vU[a]; int row; double sc = 1.0;
    if (r >= VR_Y0 && r < VR_X0) { row = NX + (r - VR_Y0); sc = 1.0 / YFAC[r - VR_Y0]; }
    else if (r >= VR_D0 && r < VR_END) row = r - VR_D0;
    else return fmi2Error;
    double acc = 0;
    for (size_t b = 0; b < nK; b++) {
      unsigned q = vK[b]; int col; double kc = 1.0;
      if (q >= VR_X0 && q < VR_D0) col = q - VR_X0;
      else if (q >= VR_U0 && q < VR_Y0) { col = NX + (q - VR_U0); kc = UFAC[q - VR_U0]; }
      else return fmi2Error;
      acc += J[row * NCOL + col] * kc * dvK[b];
    }
    dvU[a] = sc * acc;
  }
  return fmi2OK; }

/* Model Exchange */
FMI2_Export fmi2Status fmi2EnterEventMode(fmi2Component c) { (void)c; return fmi2OK; }
FMI2_Export fmi2Status fmi2NewDiscreteStates(fmi2Component c, fmi2EventInfo *e) {
  (void)c; e->newDiscreteStatesNeeded = fmi2False; e->terminateSimulation = fmi2False;
  e->nominalsOfContinuousStatesChanged = fmi2False; e->valuesOfContinuousStatesChanged = fmi2False;
  e->nextEventTimeDefined = fmi2False; e->nextEventTime = 0; return fmi2OK; }
FMI2_Export fmi2Status fmi2EnterContinuousTimeMode(fmi2Component c) { (void)c; return fmi2OK; }
FMI2_Export fmi2Status fmi2CompletedIntegratorStep(fmi2Component c, fmi2Boolean nse, fmi2Boolean *em, fmi2Boolean *ts) {
  (void)c; (void)nse; *em = fmi2False; *ts = fmi2False; return fmi2OK; }
FMI2_Export fmi2Status fmi2SetTime(fmi2Component c, fmi2Real t) { ((Comp *)c)->t = t; return fmi2OK; }
FMI2_Export fmi2Status fmi2SetContinuousStates(fmi2Component c, const fmi2Real x[], size_t n) {
  for (size_t i = 0; i < n && i < NX; i++) ((Comp *)c)->x[i] = x[i]; return fmi2OK; }
FMI2_Export fmi2Status fmi2GetDerivatives(fmi2Component cc, fmi2Real dx[], size_t n) {
  Comp *c = (Comp *)cc; double u[AX(NU)], d[AX(NX)]; u_si(c, u); model_der(c->t, c->x, u, c->p, d);
  for (size_t i = 0; i < n && i < NX; i++) dx[i] = d[i]; return fmi2OK; }
FMI2_Export fmi2Status fmi2GetEventIndicators(fmi2Component c, fmi2Real z[], size_t n) { (void)c; (void)z; (void)n; return fmi2OK; }
FMI2_Export fmi2Status fmi2GetContinuousStates(fmi2Component c, fmi2Real x[], size_t n) {
  for (size_t i = 0; i < n && i < NX; i++) x[i] = ((Comp *)c)->x[i]; return fmi2OK; }
FMI2_Export fmi2Status fmi2GetNominalsOfContinuousStates(fmi2Component c, fmi2Real x[], size_t n) {
  (void)c; for (size_t i = 0; i < n; i++) x[i] = 1.0; return fmi2OK; }

/* Co-Simulation */
FMI2_Export fmi2Status fmi2SetRealInputDerivatives(fmi2Component c, const fmi2ValueReference vr[], size_t n, const fmi2Integer o[], const fmi2Real v[]) {
  (void)c; (void)vr; (void)n; (void)o; (void)v; return fmi2Error; }
FMI2_Export fmi2Status fmi2GetRealOutputDerivatives(fmi2Component c, const fmi2ValueReference vr[], size_t n, const fmi2Integer o[], fmi2Real v[]) {
  (void)c; (void)vr; (void)n; (void)o; (void)v; return fmi2Error; }
FMI2_Export fmi2Status fmi2DoStep(fmi2Component cc, fmi2Real t, fmi2Real H, fmi2Boolean nsp) {
  (void)nsp; Comp *c = (Comp *)cc; c->t = t; rk4(c, H); c->t = t + H; return fmi2OK; }
FMI2_Export fmi2Status fmi2CancelStep(fmi2Component c) { (void)c; return fmi2Error; }
FMI2_Export fmi2Status fmi2GetStatus(fmi2Component c, const fmi2StatusKind s, fmi2Status *v) { (void)c; (void)s; *v = fmi2OK; return fmi2OK; }
FMI2_Export fmi2Status fmi2GetRealStatus(fmi2Component c, const fmi2StatusKind s, fmi2Real *v) { (void)s; *v = ((Comp *)c)->t; return fmi2OK; }
FMI2_Export fmi2Status fmi2GetIntegerStatus(fmi2Component c, const fmi2StatusKind s, fmi2Integer *v) { (void)c; (void)s; (void)v; return fmi2Discard; }
FMI2_Export fmi2Status fmi2GetBooleanStatus(fmi2Component c, const fmi2StatusKind s, fmi2Boolean *v) { (void)c; (void)s; (void)v; return fmi2Discard; }
FMI2_Export fmi2Status fmi2GetStringStatus(fmi2Component c, const fmi2StatusKind s, fmi2String *v) { (void)c; (void)s; (void)v; return fmi2Discard; }
"""
