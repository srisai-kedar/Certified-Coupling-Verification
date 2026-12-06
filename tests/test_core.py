import copy
import math

import numpy as np
import pytest
from fmpy.validation import validate_fmu

from cosimcert import systems as S
from cosimcert.certify import Meta, certify_static
from cosimcert.linearize import feedthrough_jacobians
from cosimcert.master import fmu_for, load_system
from cosimcert.repair import repair
from cosimcert.runtime import bond_residuals


@pytest.fixture(scope="module", params=[f.__name__ for f in S.ALL])
def sysdata(request):
    s = getattr(S, request.param)()
    cs = load_system(s)
    meta = Meta(cs.units)
    return s, cs, meta, feedthrough_jacobians(cs.units, meta)


def test_fmus_valid(sysdata):
    s, *_ = sysdata
    for c in s.comps.values():
        assert not validate_fmu(fmu_for(c))


def test_correct_coupling_certified(sysdata):
    s, cs, meta, D = sysdata
    assert certify_static(meta, s.conns, s.facts, D).ok


def test_sign_flip_and_scale_rejected_and_repaired(sysdata):
    s, cs, meta, D = sysdata
    for i in range(len(s.conns)):
        for f in (-1.0, 30 / math.pi):
            c = copy.deepcopy(s.conns)
            c[i].gain *= f
            assert not certify_static(meta, c, s.facts, D).ok
            fixed, _ = repair(meta, c, s.facts, D)
            assert fixed is not None and certify_static(meta, fixed, s.facts, D).ok


def test_energy_neutral_invisible_to_power_but_caught_by_spec():
    s = S.servo_gear()
    cs = load_system(s)
    meta = Meta(cs.units)
    c = copy.deepcopy(s.conns)
    c[0].gain *= 36.0  # ratio n -> 1/n on both paths
    c[1].gain *= 36.0
    rep = certify_static(meta, c, s.facts)
    assert not rep.stage_flags()["power"] and rep.stage_flags()["spec"]


def test_thermal_offset_rule():
    s = S.servo_thermal()
    meta = Meta(load_system(s).units)
    c = copy.deepcopy(s.conns)
    for cn in c:
        if cn.dst == "motor.heatPort.T":
            cn.offset = 0.0
    assert any(v.code == "AFFINE_OFFSET" for v in certify_static(meta, c, s.facts).violations)


def test_residual_first_order_in_H():
    s = S.motor_pump()
    cs = load_system(s)
    meta = Meta(cs.units)
    Hs = s.H_nom * np.array([1, 2, 4])
    R = [max(abs(b["R"]) for b in bond_residuals(meta, s.conns, cs.run(H, s.stop_time))) for H in Hs]
    slope = np.polyfit(np.log(Hs), np.log(R), 1)[0]
    assert 0.9 < slope < 1.1
