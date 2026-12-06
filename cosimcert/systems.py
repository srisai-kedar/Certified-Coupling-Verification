"""Benchmark systems: multi-domain couplings with mixed declared units.

Each system lists its components (one FMU each), the correct coupling (raw-unit
connections derived from SI relations), a task description an LLM would
receive, and spec facts (transformer/gyrator moduli) stated in the text.
"""
from __future__ import annotations

import math

import numpy as np

from . import library as L
from .model import System, si_conn

TWO_PI = 2 * math.pi


def _bond(comps, a_out, b_in, b_out, a_in, k_across, k_through):
    """Identity/transformer bond A<->B.
    b_in  = k_across  * a_out      (across from A to B, or through for gyrators)
    a_in  = k_through * b_out
    """
    return [si_conn(comps, a_out, b_in, k_across), si_conn(comps, b_out, a_in, k_through)]


def servo_gear(rng=None, n=6.0):
    r = rng or np.random.default_rng(0)
    n = float(n)
    comps = {"motor": L.dc_motor("motor", w_unit="rpm", V0=r.uniform(20, 28)),
             "shaft": L.torsion_spring("shaft", c_s=r.uniform(25, 60), d_s=r.uniform(0.01, 0.04)),
             "load": L.inertia_load("load", J=r.uniform(1.5e-3, 3e-3), Tload=r.uniform(0.0, 0.3))}
    conns = (_bond(comps, "motor.flange.w", "shaft.flange_a.w", "shaft.flange_a.tau", "motor.flange.tau", 1 / n, -1 / n)
             + _bond(comps, "load.flange.w", "shaft.flange_b.w", "shaft.flange_b.tau", "load.flange.tau", 1.0, -1.0))
    desc = (f"A permanent-magnet DC motor drives a rotating load through an ideal reduction gearbox with ratio {n:g}:1 "
            f"(the shaft side turns {n:g} times slower than the motor) followed by a compliant shaft. "
            "Couple the motor FMU, the shaft FMU and the load FMU. The gearbox is not a separate FMU.")
    facts = {"bond:motor.flange|shaft.flange_a": {"kind": "transformer", "across_ratio": 1 / n,
                                                  "text": f"gear ratio {n:g}:1, shaft side slower"}}
    return System("servo_gear", "electro-mechanical", desc, comps, conns, H_nom=2e-4, stop_time=0.6,
                  observables=["load.flange.w", "motor.flange.w"], facts=facts)


def servo_thermal(rng=None):
    r = rng or np.random.default_rng(1)
    comps = {"motor": L.dc_motor("motor", w_unit="rad/s", thermal=True, T_unit="K", V0=r.uniform(20, 28)),
             "shaft": L.torsion_spring("shaft", c_s=r.uniform(4, 8), d_s=r.uniform(0.002, 0.006)),
             "load": L.inertia_load("load", J=r.uniform(2e-4, 4e-4), Tload=r.uniform(0.25, 0.4), w_unit="rpm"),
             "housing": L.thermal_mass("housing", Cth=r.uniform(2.0, 4.0), G=0.05, T_unit="degC", T0=293.15)}
    conns = (_bond(comps, "motor.flange.w", "shaft.flange_a.w", "shaft.flange_a.tau", "motor.flange.tau", 1.0, -1.0)
             + _bond(comps, "load.flange.w", "shaft.flange_b.w", "shaft.flange_b.tau", "load.flange.tau", 1.0, -1.0)
             + _bond(comps, "housing.heatPort.T", "motor.heatPort.T", "motor.heatPort.Q_flow", "housing.heatPort.Q_flow",
                     1.0, -1.0))
    desc = ("A DC motor whose winding resistance rises with temperature drives a load through a compliant shaft "
            "(direct drive, no gearbox). The winding is thermally connected to a small housing thermal mass "
            "that loses heat to ambient. Couple motor, shaft, load and housing FMUs.")
    return System("servo_thermal", "electro-thermo-mechanical", desc, comps, conns, H_nom=2e-4, stop_time=0.6,
                  observables=["load.flange.w", "housing.heatPort.T"])


def battery_buck_motor(rng=None, d=0.5):
    r = rng or np.random.default_rng(2)
    comps = {"battery": L.battery("battery", i_unit="mA", soc0=r.uniform(0.6, 0.95)),
             "buck": L.buck("buck", d=d),
             "motor": L.dc_motor_e("motor", w_unit="rpm", R=r.uniform(0.4, 0.8)),
             "shaft": L.torsion_spring("shaft", c_s=r.uniform(20, 40), d_s=0.01),
             "load": L.inertia_load("load", J=r.uniform(1e-3, 2e-3), Tload=r.uniform(0.0, 0.1))}
    conns = (_bond(comps, "battery.pin.v", "buck.p_in.v", "buck.p_in.i", "battery.pin.i", 1.0, -1.0)
             + _bond(comps, "buck.p_out.v", "motor.pin.v", "motor.pin.i", "buck.p_out.i", 1.0, -1.0)
             + _bond(comps, "motor.flange.w", "shaft.flange_a.w", "shaft.flange_a.tau", "motor.flange.tau", 1.0, -1.0)
             + _bond(comps, "load.flange.w", "shaft.flange_b.w", "shaft.flange_b.tau", "load.flange.tau", 1.0, -1.0))
    desc = ("A 6-cell Li-ion battery pack feeds an averaged buck converter (fixed duty cycle) that supplies a DC motor; "
            "the motor drives an inertia load through a compliant shaft. Couple battery, buck, motor, shaft and load FMUs.")
    return System("battery_buck_motor", "electrochemical-electro-mechanical", desc, comps, conns, H_nom=1e-4,
                  stop_time=0.4, observables=["load.flange.w", "battery.pin.v"])


def motor_pump(rng=None, D_cc=2.0):
    r = rng or np.random.default_rng(3)
    D = D_cc * 1e-6 / TWO_PI  # m3/rad
    comps = {"motor": L.dc_motor("motor", w_unit="rpm", V0=r.uniform(22, 26)),
             "vol1": L.volume("vol1", V=1e-4, p_unit="bar", q_unit="l/min", nports=2),
             "orifice": L.orifice("orifice", K=r.uniform(7e-8, 1e-7)),
             "vol2": L.volume("vol2", V=5e-4, p_unit="bar", q_unit="l/min", nports=2),
             "line": L.pipe("line"),
             "acc": L.volume("acc", V=1e-3, p_unit="bar", q_unit="l/min", nports=1, Gl=r.uniform(3e-11, 5e-11))}
    conns = (_bond(comps, "motor.flange.w", "vol1.port_a.q", "vol1.port_a.p", "motor.flange.tau", D, -D)
             + _bond(comps, "vol1.port_b.p", "orifice.port_a.p", "orifice.port_a.q", "vol1.port_b.q", 1.0, -1.0)
             + _bond(comps, "vol2.port_a.p", "orifice.port_b.p", "orifice.port_b.q", "vol2.port_a.q", 1.0, -1.0)
             + _bond(comps, "vol2.port_b.p", "line.port_a.p", "line.port_a.q", "vol2.port_b.q", 1.0, -1.0)
             + _bond(comps, "acc.port_a.p", "line.port_b.p", "line.port_b.q", "acc.port_a.q", 1.0, -1.0))
    desc = (f"A DC motor drives a fixed-displacement pump of {D_cc:g} cm^3/rev (ideal, lossless; the pump is not an FMU). "
            "The pump delivers into a small volume, then through an orifice into a second volume, then through a long "
            "line into a leaking accumulator. Couple motor, vol1, orifice, vol2, line and acc FMUs.")
    facts = {"bond:motor.flange|vol1.port_a": {"kind": "gyrator", "through_per_across": D,
                                               "text": f"displacement {D_cc:g} cm^3/rev"}}
    return System("motor_pump", "electro-mechanical-hydraulic", desc, comps, conns, H_nom=1e-4, stop_time=0.6,
                  observables=["motor.flange.w", "acc.port_a.p"], facts=facts)


def hydraulic_cylinder(rng=None, A_cm2=10.0):
    r = rng or np.random.default_rng(4)
    A = A_cm2 * 1e-4
    comps = {"supply": L.pressure_source("supply", p0=r.uniform(40e5, 60e5), Rs=2e8, p_unit="bar", q_unit="l/min"),
             "orifice": L.orifice("orifice", K=r.uniform(5e-8, 7e-8)),
             "chamber": L.volume("chamber", V=2e-4, p_unit="bar", q_unit="l/min", nports=2),
             "mass": L.mass_spring("mass", m=r.uniform(15, 25), k=4e4, d=r.uniform(400, 800), v_unit="mm/s", f_unit="kN")}
    conns = (_bond(comps, "supply.port.p", "orifice.port_a.p", "orifice.port_a.q", "supply.port.q", 1.0, -1.0)
             + _bond(comps, "chamber.port_a.p", "orifice.port_b.p", "orifice.port_b.q", "chamber.port_a.q", 1.0, -1.0)
             + _bond(comps, "chamber.port_b.p", "mass.flange.f", "mass.flange.v", "chamber.port_b.q", A, -A))
    desc = (f"A pressure supply feeds a single-acting cylinder through a turbulent orifice. The cylinder chamber is a "
            f"volume FMU; its piston (area {A_cm2:g} cm^2, ideal) pushes a spring-loaded mass. The piston is not an FMU. "
            "Couple supply, orifice, chamber and mass FMUs.")
    facts = {"bond:chamber.port_b|mass.flange": {"kind": "transformer", "across_ratio": A,
                                                 "text": f"piston area {A_cm2:g} cm^2"}}
    return System("hydraulic_cylinder", "hydraulic-translational", desc, comps, conns, H_nom=1e-4, stop_time=0.4,
                  observables=["mass.flange.v", "chamber.port_a.p"], facts=facts)


def battery_motor(rng=None):
    r = rng or np.random.default_rng(5)
    comps = {"battery": L.battery("battery", ncell=4, i_unit="A", soc0=r.uniform(0.5, 0.9)),
             "motor": L.dc_motor_e("motor", w_unit="rad/s", R=r.uniform(0.5, 0.9), k=0.06),
             "shaft": L.torsion_spring("shaft", c_s=r.uniform(15, 30), d_s=0.01, tau_unit="N.mm"),
             "load": L.inertia_load("load", J=r.uniform(1e-3, 2e-3), w_unit="rpm", tau_unit="N.mm")}
    conns = (_bond(comps, "battery.pin.v", "motor.pin.v", "motor.pin.i", "battery.pin.i", 1.0, -1.0)
             + _bond(comps, "motor.flange.w", "shaft.flange_a.w", "shaft.flange_a.tau", "motor.flange.tau", 1.0, -1.0)
             + _bond(comps, "load.flange.w", "shaft.flange_b.w", "shaft.flange_b.tau", "load.flange.tau", 1.0, -1.0))
    desc = ("A 4-cell battery pack is connected directly to a DC motor that drives an inertia load through a compliant "
            "shaft. Couple battery, motor, shaft and load FMUs.")
    return System("battery_motor", "electrochemical-electro-mechanical", desc, comps, conns, H_nom=1e-4, stop_time=0.4,
                  observables=["load.flange.w", "battery.pin.v"])


def hydraulic_line(rng=None):
    r = rng or np.random.default_rng(6)
    comps = {"supply": L.pressure_source("supply", p0=r.uniform(30e5, 50e5), Rs=5e8, p_unit="Pa", q_unit="m3/s"),
             "line": L.pipe("line", p_unit="bar", q_unit="l/min", Lp=r.uniform(3, 6)),
             "vol": L.volume("vol", V=4e-4, p_unit="Pa", q_unit="m3/s", nports=2),
             "orifice": L.orifice("orifice", K=r.uniform(6e-8, 9e-8), p_unit="bar", q_unit="l/min"),
             "acc": L.volume("acc", V=1e-3, p_unit="bar", q_unit="m3/s", nports=1, Gl=r.uniform(2e-11, 4e-11))}
    conns = (_bond(comps, "supply.port.p", "line.port_a.p", "line.port_a.q", "supply.port.q", 1.0, -1.0)
             + _bond(comps, "vol.port_a.p", "line.port_b.p", "line.port_b.q", "vol.port_a.q", 1.0, -1.0)
             + _bond(comps, "vol.port_b.p", "orifice.port_a.p", "orifice.port_a.q", "vol.port_b.q", 1.0, -1.0)
             + _bond(comps, "acc.port_a.p", "orifice.port_b.p", "orifice.port_b.q", "acc.port_a.q", 1.0, -1.0))
    desc = ("A pressure supply feeds a long hydraulic line ending in a volume, which drains through an orifice into a "
            "leaking accumulator. Couple supply, line, vol, orifice and acc FMUs.")
    return System("hydraulic_line", "hydraulic", desc, comps, conns, H_nom=1e-4, stop_time=0.5,
                  observables=["vol.port_a.p", "acc.port_a.p"])


ALL = [servo_gear, servo_thermal, battery_buck_motor, motor_pump, hydraulic_cylinder, battery_motor, hydraulic_line]
