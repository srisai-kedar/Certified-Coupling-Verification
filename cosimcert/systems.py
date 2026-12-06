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


# =========================================================================== week-2 topologies
def solenoid_actuator(rng=None):
    r = rng or np.random.default_rng(10)
    comps = {"capbank": L.cap_bank("capbank", C=r.uniform(0.02, 0.04), v0=r.uniform(20, 28), i_unit="mA"),
             "solenoid": L.solenoid("solenoid", R=r.uniform(5, 7), L1=0.01, xl=0.01),
             "plunger": L.mass_spring("plunger", m=0.02, k=r.uniform(1500, 2500), d=5.0, v_unit="mm/s")}
    conns = (_bond(comps, "capbank.pin.v", "solenoid.pin.v", "solenoid.pin.i", "capbank.pin.i", 1.0, -1.0)
             + _bond(comps, "plunger.flange.v", "solenoid.flange.v", "solenoid.flange.f", "plunger.flange.f", 1.0, -1.0))
    desc = ("A charged capacitor bank discharges into a solenoid whose magnetic force pulls a spring-loaded plunger. "
            "Couple capbank, solenoid and plunger FMUs (direct connections, no converters).")
    return System("solenoid_actuator", "electro-magneto-mechanical", desc, comps, conns, H_nom=5e-5, stop_time=0.15,
                  observables=["plunger.flange.v", "solenoid.pin.i"])


def hydraulic_motor_drive(rng=None, D_cc=5.0):
    r = rng or np.random.default_rng(11)
    D = D_cc * 1e-6 / TWO_PI
    comps = {"supply": L.pressure_source("supply", p0=r.uniform(35e5, 45e5), Rs=5e7, p_unit="bar", q_unit="l/min"),
             "line": L.pipe("line", Rl=5e7, Lp=r.uniform(2, 4)),
             "vol": L.volume("vol", V=2e-3, p_unit="bar", q_unit="l/min", nports=2),
             "load": L.inertia_load("load", J=r.uniform(5e-3, 1e-2), cv=1e-3, Tload=r.uniform(0.5, 1.5), w_unit="rpm")}
    conns = (_bond(comps, "supply.port.p", "line.port_a.p", "line.port_a.q", "supply.port.q", 1.0, -1.0)
             + _bond(comps, "vol.port_a.p", "line.port_b.p", "line.port_b.q", "vol.port_a.q", 1.0, -1.0)
             + _bond(comps, "vol.port_b.p", "load.flange.tau", "load.flange.w", "vol.port_b.q", D, -D))
    desc = (f"A pressure supply feeds a hydraulic line and a volume that drives a fixed-displacement hydraulic motor of "
            f"{D_cc:g} cm^3/rev (ideal, not an FMU) turning an inertia load. Couple supply, line, vol and load FMUs.")
    facts = {"bond:vol.port_b|load.flange": {"kind": "gyrator", "through_per_across": D, "text": f"motor displacement {D_cc:g} cm^3/rev"}}
    return System("hydraulic_motor_drive", "hydraulic-mechanical", desc, comps, conns, H_nom=1e-4, stop_time=0.5,
                  observables=["load.flange.w", "vol.port_a.p"], facts=facts)


def clutch_driveline(rng=None):
    r = rng or np.random.default_rng(12)
    comps = {"motor": L.dc_motor("motor", w_unit="rpm", V0=r.uniform(20, 26)),
             "clutch": L.clutch("clutch", Tmax=r.uniform(0.3, 0.6), t_on=r.uniform(0.06, 0.12)),
             "load": L.inertia_load("load", J=r.uniform(1e-4, 3e-4), Tload=r.uniform(0.02, 0.08))}
    conns = (_bond(comps, "motor.flange.w", "clutch.flange_a.w", "clutch.flange_a.tau", "motor.flange.tau", 1.0, -1.0)
             + _bond(comps, "load.flange.w", "clutch.flange_b.w", "clutch.flange_b.tau", "load.flange.tau", 1.0, -1.0))
    desc = ("A DC motor spins up and a friction clutch then engages a load inertia (direct drive). "
            "Couple motor, clutch and load FMUs.")
    return System("clutch_driveline", "electro-mechanical (engagement)", desc, comps, conns, H_nom=1e-4, stop_time=0.4,
                  observables=["load.flange.w", "motor.flange.w"])


def flywheel_generator(rng=None):
    r = rng or np.random.default_rng(13)
    comps = {"flywheel": L.inertia_free("flywheel", J=r.uniform(3e-3, 6e-3), w0=r.uniform(250, 350), w_unit="rpm"),
             "shaft": L.torsion_spring("shaft", c_s=r.uniform(20, 40), d_s=0.01),
             "gen": L.dc_motor_e("gen", k=0.05, R=0.5),
             "rload": L.resistor_load("rload", R=r.uniform(2, 6))}
    conns = (_bond(comps, "flywheel.flange.w", "shaft.flange_a.w", "shaft.flange_a.tau", "flywheel.flange.tau", 1.0, -1.0)
             + _bond(comps, "gen.flange.w", "shaft.flange_b.w", "shaft.flange_b.tau", "gen.flange.tau", 1.0, -1.0)
             + _bond(comps, "rload.pin.v", "gen.pin.v", "gen.pin.i", "rload.pin.i", 1.0, -1.0))
    desc = ("A spinning flywheel drives a DC machine working as a generator through a compliant shaft; the generator "
            "feeds a load resistor. Couple flywheel, shaft, gen and rload FMUs.")
    return System("flywheel_generator", "mechanical-electrical (generating)", desc, comps, conns, H_nom=1e-4,
                  stop_time=0.4, observables=["flywheel.flange.w", "rload.pin.v"])


def electro_thermal_chain(rng=None):
    r = rng or np.random.default_rng(14)
    comps = {"motor": L.dc_motor("motor", thermal=True, T_unit="K", V0=r.uniform(20, 26)),
             "shaft": L.torsion_spring("shaft", c_s=r.uniform(4, 8), d_s=0.004),
             "load": L.inertia_load("load", J=r.uniform(2e-4, 4e-4), Tload=r.uniform(0.25, 0.4)),
             "winding": L.thermal_node("winding", Cth=r.uniform(0.5, 1.0), T_unit="degC", nports=2),
             "conductor": L.heat_conductor("conductor", G=r.uniform(1.0, 3.0), T_unit="K"),
             "housing": L.thermal_node("housing", Cth=r.uniform(5, 10), G=0.1, T_unit="degC", nports=1)}
    conns = (_bond(comps, "motor.flange.w", "shaft.flange_a.w", "shaft.flange_a.tau", "motor.flange.tau", 1.0, -1.0)
             + _bond(comps, "load.flange.w", "shaft.flange_b.w", "shaft.flange_b.tau", "load.flange.tau", 1.0, -1.0)
             + _bond(comps, "winding.port_a.T", "motor.heatPort.T", "motor.heatPort.Q_flow", "winding.port_a.Q_flow", 1.0, -1.0)
             + _bond(comps, "winding.port_b.T", "conductor.port_a.T", "conductor.port_a.Q_flow", "winding.port_b.Q_flow", 1.0, -1.0)
             + _bond(comps, "housing.port_a.T", "conductor.port_b.T", "conductor.port_b.Q_flow", "housing.port_a.Q_flow", 1.0, -1.0))
    desc = ("A loaded DC motor heats its winding; heat flows from the winding through a thermal conductance into the "
            "housing, which loses heat to ambient. Winding resistance rises with temperature. Couple motor, shaft, load, "
            "winding, conductor and housing FMUs.")
    return System("electro_thermal_chain", "electro-thermo-mechanical", desc, comps, conns, H_nom=2e-4, stop_time=0.6,
                  observables=["load.flange.w", "winding.port_a.T"])


def dc_microgrid(rng=None):
    r = rng or np.random.default_rng(15)
    comps = {"battery": L.battery("battery", ncell=4, soc0=r.uniform(0.6, 0.9)),
             "cable": L.resistor2("cable", R=r.uniform(0.4, 0.8)),
             "capbank": L.cap_bank("capbank", C=r.uniform(0.01, 0.02), v0=0.0, Rl=1e3, nports=2),
             "motor": L.dc_motor_e("motor", w_unit="rpm", R=r.uniform(0.5, 0.9), k=0.06),
             "shaft": L.torsion_spring("shaft", c_s=r.uniform(15, 30), d_s=0.01, tau_unit="N.mm"),
             "load": L.inertia_free("load", J=r.uniform(1e-3, 2e-3), cv=1e-4, w0=0.0)}
    conns = (_bond(comps, "battery.pin.v", "cable.pin_a.v", "cable.pin_a.i", "battery.pin.i", 1.0, -1.0)
             + _bond(comps, "capbank.pin_a.v", "cable.pin_b.v", "cable.pin_b.i", "capbank.pin_a.i", 1.0, -1.0)
             + _bond(comps, "capbank.pin_b.v", "motor.pin.v", "motor.pin.i", "capbank.pin_b.i", 1.0, -1.0)
             + _bond(comps, "motor.flange.w", "shaft.flange_a.w", "shaft.flange_a.tau", "motor.flange.tau", 1.0, -1.0)
             + _bond(comps, "load.flange.w", "shaft.flange_b.w", "shaft.flange_b.tau", "load.flange.tau", 1.0, -1.0))
    return System("dc_microgrid", "electrochemical-electrical-mechanical", (
        "A battery charges a DC-link capacitor bank through a cable resistance; the DC link supplies a motor that "
        "accelerates a flywheel load through a compliant shaft. Couple battery, cable, capbank, motor, shaft and load FMUs."), comps, conns,
        H_nom=1e-4, stop_time=0.4, observables=["load.flange.w", "capbank.pin_a.v"])


def rack_pinion(rng=None, r_mm=10.0):
    r = rng or np.random.default_rng(16)
    rp = r_mm * 1e-3
    comps = {"motor": L.dc_motor("motor", w_unit="rpm", V0=r.uniform(20, 26)),
             "rack": L.trans_spring("rack", k=r.uniform(1e4, 3e4), d=40.0, v_unit="mm/s"),
             "slide": L.mass_spring("slide", m=r.uniform(1.0, 2.0), k=r.uniform(50, 150), d=r.uniform(20, 40), v_unit="mm/s")}
    conns = (_bond(comps, "motor.flange.w", "rack.flange_a.v", "rack.flange_a.f", "motor.flange.tau", rp, -rp)
             + _bond(comps, "slide.flange.v", "rack.flange_b.v", "rack.flange_b.f", "slide.flange.f", 1.0, -1.0))
    desc = (f"A DC motor drives a slide through a rack and pinion (pinion radius {r_mm:g} mm, ideal, not an FMU); the "
            "rack is compliant. Couple motor, rack and slide FMUs.")
    facts = {"bond:motor.flange|rack.flange_a": {"kind": "transformer", "across_ratio": rp, "text": f"pinion radius {r_mm:g} mm"}}
    return System("rack_pinion", "electro-rotational-translational", desc, comps, conns, H_nom=1e-4, stop_time=0.5,
                  observables=["slide.flange.v", "motor.flange.w"], facts=facts)


def hydrostatic_transmission(rng=None, D1_cc=2.0, D2_cc=4.0):
    r = rng or np.random.default_rng(17)
    D1, D2 = D1_cc * 1e-6 / TWO_PI, D2_cc * 1e-6 / TWO_PI
    comps = {"motor": L.dc_motor("motor", w_unit="rpm", V0=r.uniform(22, 26)),
             "vol1": L.volume("vol1", V=1.5e-3, p_unit="bar", q_unit="l/min", nports=2, Gl=1e-12),
             "line": L.pipe("line", Rl=1e8, Lp=r.uniform(1, 3)),
             "vol2": L.volume("vol2", V=1.5e-3, p_unit="bar", q_unit="l/min", nports=2, Gl=1e-12),
             "load": L.inertia_load("load", J=r.uniform(2e-3, 4e-3), cv=2e-3, Tload=r.uniform(0.1, 0.3), w_unit="rpm")}
    conns = (_bond(comps, "motor.flange.w", "vol1.port_a.q", "vol1.port_a.p", "motor.flange.tau", D1, -D1)
             + _bond(comps, "vol1.port_b.p", "line.port_a.p", "line.port_a.q", "vol1.port_b.q", 1.0, -1.0)
             + _bond(comps, "vol2.port_a.p", "line.port_b.p", "line.port_b.q", "vol2.port_a.q", 1.0, -1.0)
             + _bond(comps, "vol2.port_b.p", "load.flange.tau", "load.flange.w", "vol2.port_b.q", D2, -D2))
    desc = (f"Hydrostatic transmission: a DC motor drives a pump of {D1_cc:g} cm^3/rev; the oil passes a volume, a line "
            f"and a second volume to a hydraulic motor of {D2_cc:g} cm^3/rev that turns the load. Pump and motor are ideal "
            "and not FMUs. Couple motor, vol1, line, vol2 and load FMUs.")
    facts = {"bond:motor.flange|vol1.port_a": {"kind": "gyrator", "through_per_across": D1, "text": f"pump {D1_cc:g} cm^3/rev"},
             "bond:vol2.port_b|load.flange": {"kind": "gyrator", "through_per_across": D2, "text": f"motor {D2_cc:g} cm^3/rev"}}
    return System("hydrostatic_transmission", "electro-hydro-mechanical", desc, comps, conns, H_nom=5e-5, stop_time=0.5,
                  observables=["load.flange.w", "vol2.port_a.p"], facts=facts)


def two_stage_gear(rng=None, n1=4.0, n2=3.0):
    r = rng or np.random.default_rng(18)
    comps = {"motor": L.dc_motor("motor", w_unit="rpm", V0=r.uniform(20, 28)),
             "shaft": L.torsion_spring("shaft", c_s=r.uniform(5, 10), d_s=0.005),
             "load": L.inertia_load("load", J=r.uniform(1e-2, 2e-2), Tload=r.uniform(0.2, 0.6), tau_unit="N.mm")}
    conns = (_bond(comps, "motor.flange.w", "shaft.flange_a.w", "shaft.flange_a.tau", "motor.flange.tau", 1 / n1, -1 / n1)
             + _bond(comps, "load.flange.w", "shaft.flange_b.w", "shaft.flange_b.tau", "load.flange.tau", n2, -n2))
    desc = (f"A DC motor drives a load through a first gear stage {n1:g}:1 (the intermediate shaft is {n1:g} times slower "
            f"than the motor), a compliant intermediate shaft, and a second stage {n2:g}:1 (the load is {n2:g} times slower "
            "than the intermediate shaft). Gears are ideal and not FMUs. Couple motor, shaft and load FMUs.")
    facts = {"bond:motor.flange|shaft.flange_a": {"kind": "transformer", "across_ratio": 1 / n1, "text": f"first stage {n1:g}:1"},
             "bond:load.flange|shaft.flange_b": {"kind": "transformer", "across_ratio": n2, "text": f"second stage {n2:g}:1"}}
    return System("two_stage_gear", "electro-mechanical (two transformers)", desc, comps, conns, H_nom=2e-4, stop_time=0.6,
                  observables=["load.flange.w", "motor.flange.w"], facts=facts)


def flywheel_clutch(rng=None):
    r = rng or np.random.default_rng(19)
    comps = {"flywheel": L.inertia_free("flywheel", J=r.uniform(4e-3, 8e-3), w0=r.uniform(200, 300)),
             "clutch": L.clutch("clutch", Tmax=r.uniform(0.8, 1.5), t_on=r.uniform(0.03, 0.06), w_unit="rpm"),
             "load": L.inertia_load("load", J=r.uniform(2e-3, 4e-3), Tload=r.uniform(0.05, 0.15), w_unit="rpm")}
    conns = (_bond(comps, "flywheel.flange.w", "clutch.flange_a.w", "clutch.flange_a.tau", "flywheel.flange.tau", 1.0, -1.0)
             + _bond(comps, "load.flange.w", "clutch.flange_b.w", "clutch.flange_b.tau", "load.flange.tau", 1.0, -1.0))
    return System("flywheel_clutch", "mechanical (dissipative engagement)", (
        "A spinning flywheel is coupled to a load at rest by an engaging friction clutch. Couple flywheel, clutch and "
        "load FMUs (direct connections)."), comps, conns, H_nom=1e-4, stop_time=0.4,
        observables=["load.flange.w", "flywheel.flange.w"])


ALL_W1 = list(ALL)
ALL_W2 = [solenoid_actuator, hydraulic_motor_drive, clutch_driveline, flywheel_generator, electro_thermal_chain,
          dc_microgrid, rack_pinion, hydrostatic_transmission, two_stage_gear, flywheel_clutch]
ALL = ALL_W1 + ALL_W2
