"""Unit tests for characterize.py (all inputs here are SYNTHETIC)."""
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import characterize as ch


def ref_track(t, v=np.array([0.1, 0.0, 0.0]), w=np.array([0.0, 0.0, 0.2])):
    return np.c_[t, np.outer(t, v), np.outer(t, w)]


def est_rows(cap, arr, valid, c, r):
    return np.c_[cap, arr, valid, c, r]


CFG = dict(tick_s=0.02, t_start_s=0.0, duration_s=1.0, max_age_s=0.1, max_ref_gap_s=0.02)


def test_perfect_estimator_zero_error():
    t = np.arange(0, 1.2, 0.005)
    ref = ref_track(t)
    tc = np.arange(0, 1.0001, 0.02)
    e = est_rows(tc, tc, np.ones_like(tc), np.outer(tc, [0.1, 0, 0]), np.outer(tc, [0, 0, 0.2]))
    s = ch.characterize(ref, e, CFG)["summary"]
    assert s["capture_time_residual"]["translation_m"]["max"] < 1e-12
    assert s["effective_residual_ok_ticks"]["rotation_rad"]["max"] < 1e-9
    assert s["primary_replay_completes"]
    assert s["tick_state_counts"]["ok"] == 51


def test_constant_offset_recovered():
    t = np.arange(0, 1.2, 0.005)
    ref = ref_track(t)
    tc = np.arange(0, 1.0001, 0.02)
    off = np.array([0.003, -0.004, 0.0])        # 5 mm
    rot_off = Rotation.from_rotvec([0, np.radians(1.0), 0])
    r = (rot_off * Rotation.from_rotvec(np.outer(tc, [0, 0, 0.2]))).as_rotvec()
    e = est_rows(tc, tc, np.ones_like(tc), np.outer(tc, [0.1, 0, 0]) + off, r)
    s = ch.characterize(ref, e, dict(CFG, residual_convention="group"))["summary"]
    assert s["capture_time_residual"]["translation_m"]["median"] == pytest.approx(0.005, abs=1e-9)
    assert s["capture_time_residual"]["rotation_rad"]["median"] == pytest.approx(math.radians(1), abs=1e-9)


def test_latency_shows_only_in_effective_residual():
    t = np.arange(0, 1.2, 0.005)
    ref = ref_track(t)
    tc = np.arange(-0.04, 1.0001, 0.02)
    e = est_rows(tc, tc + 0.04, np.ones_like(tc), np.outer(tc, [0.1, 0, 0]),
                 np.outer(tc, [0, 0, 0.2]))
    s = ch.characterize(ref, e, dict(CFG, accept_pre_start_estimates=True))["summary"]
    assert s["capture_time_residual"]["translation_m"]["max"] < 1e-12
    # age = 40 ms at every tick -> 0.1 m/s * 0.04 s = 4 mm
    assert s["effective_residual_ok_ticks"]["translation_m"]["median"] == pytest.approx(0.004, abs=1e-9)
    assert s["delivery_latency_s"]["median"] == pytest.approx(0.04)


def test_states_missing_invalid_stale_and_first_stop():
    t = np.arange(-0.1, 1.2, 0.005)
    ref = ref_track(t)
    # first estimate arrives at 0.05 -> ticks 0,0.02,0.04 missing
    tc = np.array([0.04, 0.10, 0.12, 0.30])
    ta = tc + 0.01
    valid = np.array([1, 1, 0, 1])
    e = est_rows(tc, ta, valid, np.outer(tc, [0.1, 0, 0]), np.outer(tc, [0, 0, 0.2]))
    res = ch.characterize(ref, e, CFG)
    st = res["ticks"]["state"]
    tt = res["ticks"]["time_s"]
    assert list(st[:3]) == ["missing"] * 3
    assert st[3] == "ok"                                   # 0.06: est@0.04, age .02
    assert st[np.argmin(abs(tt - 0.12))] == "ok"           # 0.12: est@0.10 (arr .11)
    assert st[np.argmin(abs(tt - 0.14))] == "invalid"      # 0.14: est@0.12 invalid
    assert st[np.argmin(abs(tt - 0.32))] == "ok"           # 0.32: est@0.30 (arr .31)
    assert st[np.argmin(abs(tt - 0.42))] == "stale"        # age 0.12 > 0.1
    s = res["summary"]
    assert s["primary_replay_first_stop"] == {"tick": 0, "time_s": 0.0, "cause": "missing"}
    assert not s["primary_replay_completes"]


def test_reference_gap_flagged():
    t = np.r_[np.arange(0, 0.5, 0.005), np.arange(0.6, 1.2, 0.005)]   # 100 ms hole
    ref = ref_track(t)
    tc = np.arange(0, 1.0001, 0.02)
    e = est_rows(tc, tc, np.ones_like(tc), np.outer(tc, [0.1, 0, 0]), np.outer(tc, [0, 0, 0.2]))
    s = ch.characterize(ref, e, CFG)["summary"]
    assert s["tick_state_counts"]["ref_unavailable"] > 0
    assert s["primary_replay_first_stop"]["cause"] == "ref_unavailable"
    assert s["capture_time_residual"]["n_unavailable_reference"] > 0


def test_validation_rejects_bad_order(tmp_path):
    p = tmp_path / "reference.csv"
    p.write_text("time_s,cx_m,cy_m,cz_m,rx_rad,ry_rad,rz_rad\n0.1,0,0,0,0,0,0\n0.1,0,0,0,0,0,0\n")
    with pytest.raises(ch.DataError):
        ch.load_reference(p)
    q = tmp_path / "estimator.csv"
    q.write_text("capture_s,arrival_s,valid,cx_m,cy_m,cz_m,rx_rad,ry_rad,rz_rad\n"
                 "0.2,0.19,1,0,0,0,0,0,0\n")
    with pytest.raises(ch.DataError):
        ch.load_estimator(q)


def test_longest_run():
    assert ch.longest_run(np.array([0, 1, 1, 0, 1, 1, 1, 0], bool)) == (3, 4)


def test_chart_convention_is_rotvec_difference():
    t = np.arange(0, 1.2, 0.005)
    ref = ref_track(t)
    tc = np.arange(0, 1.0001, 0.02)
    r = np.outer(tc, [0, 0, 0.2]) + [0.0, 0.01, 0.0]
    e = est_rows(tc, tc, np.ones_like(tc), np.outer(tc, [0.1, 0, 0]), r)
    s = ch.characterize(ref, e, CFG)["summary"]
    assert s["capture_time_residual"]["rotation_rad"]["max"] == pytest.approx(0.01, abs=1e-12)
