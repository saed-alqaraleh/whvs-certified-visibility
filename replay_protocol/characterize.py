#!/usr/bin/env python3
"""
WHVS pose-estimator characterization (pre-replay stage).

Takes one synchronized trial pair
    reference.csv : time_s,cx_m,cy_m,cz_m,rx_rad,ry_rad,rz_rad
    estimator.csv : capture_s,arrival_s,valid,cx_m,cy_m,cz_m,rx_rad,ry_rad,rz_rad
plus a per-trial config JSON, and produces:

    characterization.json   per-trial statistics (capture-time and effective
                            residuals, latency, age, state counts, streaks,
                            near-edge and stationary summaries)
    ticks.csv               one row per 20 ms controller tick
    capture_residuals.csv   one row per delivered estimate
    replay_stream.csv       effective residual stream, in tick order, with the
                            state of each tick, for injection into replay.py
    plots.png               residual streams, estimate age, latency; invalid /
                            missing / stale ticks marked

Conventions (must match the route model / replay.py; check before use):
  * Poses are the camera centre c (m) and principal rotation vector r (rad,
    |r| <= pi), both in the goal-camera frame.
  * Translation residual     dc = c_est - c_ref
  * Rotation residual, config "residual_convention":
      "chart" (default; matches the supplied replay.py, which adds the
               effective error to the simulated pose in the rotation-vector
               chart): dr = r_est - r_ref, reference interpolated linearly
               in the chart.  |dr| is a chart distance, not a geodesic angle.
      "group": dr = log(R_est * R_ref^T), reference slerped; |dr| is the
               geodesic angle.  The raw estimated pose is exported too.

Tick rules (primary comparison):
  * Ticks at t_k = t_start + k * tick_s, k = 0..floor(duration_s / tick_s).
  * At each tick the controller uses the newest estimate DELIVERED by the tick
    (arrival_s <= t_k), i.e. the last such row in delivery order.
  * Tick state:
      missing  no estimate has been delivered since t_start
      invalid  the newest delivered estimate has valid = 0
      stale    newest estimate is valid but its age t_k - capture_s > max_age_s
      ok       otherwise
    An explicit failed estimate (valid = 0) is NOT skipped over in favour of
    an older valid one: the controller sees the failure.
  * Reference is interpolated (linear for c; chart-linear or slerp for R).  If the bracketing
    reference samples are further apart than max_ref_gap_s, or the time is
    outside the reference record, the residual is unavailable and the tick is
    flagged ref_unavailable (a data-quality problem, not an estimator state).
  * The primary replay stops at the first tick that is not ok, or whose
    effective residual is unavailable.  first_stop records the tick and cause.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

__version__ = "0.2.1"

REF_COLS = ["time_s", "cx_m", "cy_m", "cz_m", "rx_rad", "ry_rad", "rz_rad"]
EST_COLS = ["capture_s", "arrival_s", "valid",
            "cx_m", "cy_m", "cz_m", "rx_rad", "ry_rad", "rz_rad"]
EPS_T = 1e-9


class DataError(ValueError):
    pass


# ----------------------------------------------------------------------------
# Loading and validation
# ----------------------------------------------------------------------------
def _read_csv(path: Path, cols: list[str]) -> np.ndarray:
    with open(path, newline="") as f:
        reader = csv.reader(row for row in f if not row.lstrip().startswith("#"))
        header = [h.strip() for h in next(reader)]
        if header != cols:
            raise DataError(f"{path}: header {header} != expected {cols}")
        rows = []
        for i, row in enumerate(reader, start=2):
            if not row or all(not c.strip() for c in row):
                continue
            if len(row) != len(cols):
                raise DataError(f"{path}:{i}: expected {len(cols)} fields, got {len(row)}")
            rows.append([float(c) if c.strip() not in ("", "nan", "NaN") else math.nan
                         for c in row])
    if not rows:
        raise DataError(f"{path}: no data rows")
    return np.asarray(rows, dtype=float)


def load_reference(path: Path) -> np.ndarray:
    ref = _read_csv(path, REF_COLS)
    if not np.all(np.isfinite(ref)):
        raise DataError(f"{path}: non-finite values in reference")
    if np.any(np.diff(ref[:, 0]) <= 0):
        raise DataError(f"{path}: reference time_s must be strictly increasing")
    _check_principal(ref[:, 4:7], path)
    return ref


def load_estimator(path: Path) -> tuple[np.ndarray, list[str]]:
    est = _read_csv(path, EST_COLS)
    warnings = []
    if np.any(np.diff(est[:, 1]) < 0):
        raise DataError(f"{path}: estimator rows must be ordered by arrival_s")
    if not np.all(np.isfinite(est[:, :3])):
        raise DataError(f"{path}: capture_s, arrival_s and valid must be finite")
    if not np.all(np.isin(est[:, 2], (0.0, 1.0))):
        raise DataError(f"{path}: valid must be 0 or 1")
    if np.any(est[:, 1] < est[:, 0] - EPS_T):
        raise DataError(f"{path}: arrival_s earlier than capture_s (clock error?)")
    v = est[:, 2] == 1
    if not np.all(np.isfinite(est[v, 3:9])):
        raise DataError(f"{path}: valid rows must have finite pose values")
    _check_principal(est[v, 6:9], path)
    if np.any(np.diff(est[:, 0]) < 0):
        warnings.append("capture_s is not monotone in delivery order "
                        "(out-of-order delivery present)")
    return est, warnings


def _check_principal(rv: np.ndarray, path: Path) -> None:
    if rv.size and np.max(np.linalg.norm(rv, axis=1)) > math.pi + 1e-6:
        raise DataError(f"{path}: rotation vector norm exceeds pi; "
                        "export principal rotation vectors")


# ----------------------------------------------------------------------------
# Reference interpolation
# ----------------------------------------------------------------------------
class Reference:
    def __init__(self, ref: np.ndarray, max_gap_s: float, convention: str = "chart"):
        self.convention = convention
        self.t = ref[:, 0]
        self.c = ref[:, 1:4]
        self.rv = ref[:, 4:7]
        self.R = Rotation.from_rotvec(self.rv)
        self.max_gap_s = max_gap_s
        self._slerp = Slerp(self.t, self.R) if len(self.t) > 1 else None

    def at(self, tq: np.ndarray):
        """Return (c, R, available, gap) at query times."""
        tq = np.atleast_1d(np.asarray(tq, dtype=float))
        n = len(tq)
        c = np.full((n, 3), np.nan)
        rv = np.full((n, 3), np.nan)
        gap = np.full(n, np.inf)
        inside = (tq >= self.t[0] - EPS_T) & (tq <= self.t[-1] + EPS_T)
        j = np.clip(np.searchsorted(self.t, tq, side="right") - 1, 0, len(self.t) - 2)
        exact = np.isclose(tq, self.t[np.clip(j, 0, len(self.t) - 1)], atol=EPS_T) | \
            np.isclose(tq, self.t[np.clip(j + 1, 0, len(self.t) - 1)], atol=EPS_T)
        gap[inside] = self.t[j[inside] + 1] - self.t[j[inside]]
        gap[inside & exact] = 0.0
        avail = inside & (gap <= self.max_gap_s + EPS_T)
        if np.any(avail):
            tqa = np.clip(tq[avail], self.t[0], self.t[-1])
            for k in range(3):
                c[avail, k] = np.interp(tqa, self.t, self.c[:, k])
            if self.convention == "chart":
                for k in range(3):
                    rv[avail, k] = np.interp(tqa, self.t, self.rv[:, k])
            else:
                rv[avail] = self._slerp(tqa).as_rotvec()
        return c, rv, avail, gap


def residual(c_est, rv_est, c_ref, rv_ref, convention="chart"):
    """dc = c_est - c_ref; dr per convention; returns dc, dr, |dc|, |dr|."""
    dc = c_est - c_ref
    if convention == "chart":
        dr = rv_est - rv_ref
        return dc, dr, np.linalg.norm(dc, axis=1), np.linalg.norm(dr, axis=1)
    ok = np.all(np.isfinite(rv_ref), axis=1) & np.all(np.isfinite(rv_est), axis=1)
    dr = np.full_like(dc, np.nan)
    if np.any(ok):
        dR = Rotation.from_rotvec(rv_est[ok]) * Rotation.from_rotvec(rv_ref[ok]).inv()
        dr[ok] = dR.as_rotvec()
    return dc, dr, np.linalg.norm(dc, axis=1), np.linalg.norm(dr, axis=1)


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0, "median": None, "rms": None, "p95": None, "max": None}
    return {"n": int(x.size),
            "median": float(np.median(x)),
            "rms": float(np.sqrt(np.mean(x ** 2))),
            "p95": float(np.percentile(x, 95, method="linear")),
            "max": float(np.max(x))}


def longest_run(mask: np.ndarray) -> tuple[int, int | None]:
    """Length and start index of the longest run of True."""
    best, best_start, cur, start = 0, None, 0, 0
    for i, m in enumerate(mask):
        if m:
            if cur == 0:
                start = i
            cur += 1
            if cur > best:
                best, best_start = cur, start
        else:
            cur = 0
    return best, best_start


def in_intervals(t: np.ndarray, intervals) -> np.ndarray:
    m = np.zeros(len(t), dtype=bool)
    for a, b in intervals or []:
        m |= (t >= a - EPS_T) & (t <= b + EPS_T)
    return m


# ----------------------------------------------------------------------------
# Core
# ----------------------------------------------------------------------------
def characterize(ref_arr: np.ndarray, est: np.ndarray, cfg: dict) -> dict:
    tick_s = float(cfg.get("tick_s", 0.02))
    t0 = float(cfg["t_start_s"])
    dur = float(cfg["duration_s"])
    max_age = float(cfg["max_age_s"])
    conv = cfg.get("residual_convention", "chart")
    if conv not in ("chart", "group"):
        raise ValueError("residual_convention must be 'chart' or 'group'")
    ref = Reference(ref_arr, float(cfg["max_ref_gap_s"]), conv)

    nt = int(math.floor(dur / tick_s + 1e-9)) + 1
    ticks = t0 + tick_s * np.arange(nt)

    # --- per-estimate (capture-time) residuals -----------------------------
    cap, arr, val = est[:, 0], est[:, 1], est[:, 2] == 1
    in_trial = (arr >= t0 - EPS_T) | (cap >= t0 - EPS_T)
    c_ref_cap, rv_ref_cap, av_cap, gap_cap = ref.at(cap)
    dc_cap, dr_cap, et_cap, er_cap = residual(est[:, 3:6], est[:, 6:9], c_ref_cap, rv_ref_cap, conv)
    use_cap = val & av_cap & in_trial & (cap <= ticks[-1] + EPS_T)
    latency = arr - cap

    # --- tick selection ----------------------------------------------------
    idx = np.searchsorted(arr, ticks + EPS_T, side="right") - 1   # newest delivered
    # Estimates delivered before t_start still count if delivered by the tick:
    # the controller is assumed to be running and listening from t_start; an
    # estimate delivered before t_start is "available" only if
    # cfg["accept_pre_start_estimates"] is true (default false).
    if not cfg.get("accept_pre_start_estimates", False):
        first_in = np.searchsorted(arr, t0 - EPS_T, side="left")
        idx = np.where(idx >= first_in, idx, -1)

    have = idx >= 0
    j = np.where(have, idx, 0)
    age = np.where(have, ticks - cap[j], np.nan)
    state = np.empty(nt, dtype=object)
    state[~have] = "missing"
    state[have & ~val[j]] = "invalid"
    state[have & val[j] & (age > max_age + EPS_T)] = "stale"
    state[have & val[j] & (age <= max_age + EPS_T)] = "ok"

    c_ref_t, rv_ref_t, av_t, gap_t = ref.at(ticks)
    c_e = np.where(have[:, None] & val[j][:, None], est[j, 3:6], np.nan)
    rv_e = np.where(have[:, None] & val[j][:, None], est[j, 6:9], np.nan)
    dc_eff, dr_eff, et_eff, er_eff = residual(c_e, rv_e, c_ref_t, rv_ref_t, conv)
    usable = (state == "ok") & av_t

    # first stop for the primary replay
    stop = None
    for k in range(nt):
        if state[k] != "ok":
            stop = {"tick": int(k), "time_s": float(ticks[k]), "cause": str(state[k])}
            break
        if not av_t[k]:
            stop = {"tick": int(k), "time_s": float(ticks[k]), "cause": "ref_unavailable"}
            break

    interrupted = state != "ok"
    streak, streak_start = longest_run(interrupted)
    new_est = np.r_[True, idx[1:] != idx[:-1]] & have

    near = in_intervals(ticks, cfg.get("near_edge_intervals"))
    near_cap = in_intervals(cap, cfg.get("near_edge_intervals")) & use_cap
    stat_m = in_intervals(ticks, cfg.get("stationary_intervals"))
    # stationary pre-roll is usually before t_start: use every valid estimate
    # with reference coverage, not just those inside the trial window
    stat_cap = in_intervals(cap, cfg.get("stationary_intervals")) & val & av_cap

    counts = {s: int(np.sum(state == s)) for s in ("ok", "missing", "invalid", "stale")}
    counts["ref_unavailable"] = int(np.sum(~av_t))
    est_in = (arr >= t0 - EPS_T) & (arr <= ticks[-1] + EPS_T)

    summary = {
        "tool": f"characterize.py {__version__}",
        "synthetic": bool(cfg.get("synthetic", False)),
        "trial_id": cfg.get("trial_id"),
        "route": cfg.get("route"),
        "speed": cfg.get("speed"),
        "settings": {**{k: cfg.get(k) for k in
                        ("t_start_s", "duration_s", "max_age_s", "max_ref_gap_s")},
                     "tick_s": tick_s,
                     "accept_pre_start_estimates": bool(cfg.get("accept_pre_start_estimates", False)),
                     "residual_convention": conv},
        "n_ticks": nt,
        "n_estimates_delivered_in_trial": int(np.sum(est_in)),
        "n_valid_estimates_in_trial": int(np.sum(est_in & val)),
        "n_invalid_estimates_in_trial": int(np.sum(est_in & ~val)),
        "capture_time_residual": {
            "translation_m": stats(et_cap[use_cap]),
            "rotation_rad": stats(er_cap[use_cap]),
            "n_unavailable_reference": int(np.sum(val & in_trial & ~av_cap)),
        },
        "effective_residual_ok_ticks": {
            "translation_m": stats(et_eff[usable]),
            "rotation_rad": stats(er_eff[usable]),
        },
        "effective_residual_all_valid_ticks_incl_stale": {
            "translation_m": stats(et_eff[np.isin(state, ("ok", "stale")) & av_t]),
            "rotation_rad": stats(er_eff[np.isin(state, ("ok", "stale")) & av_t]),
        },
        "delivery_latency_s": stats(latency[est_in]),
        "estimate_age_at_tick_s": stats(age[have & val[j]]),
        "tick_state_counts": counts,
        "ticks_with_new_estimate": int(np.sum(new_est)),
        "longest_interruption": {
            "ticks": int(streak),
            "seconds": float(streak * tick_s),
            "start_tick": None if streak_start is None else int(streak_start),
            "start_time_s": None if streak_start is None else float(ticks[streak_start]),
        },
        "primary_replay_first_stop": stop,
        "primary_replay_completes": stop is None,
        "near_edge": None if not cfg.get("near_edge_intervals") else {
            "intervals_s": cfg["near_edge_intervals"],
            "n_ticks": int(np.sum(near)),
            "n_ok_ticks": int(np.sum(near & usable)),
            "n_capture_samples": int(np.sum(near_cap)),
            "capture_time": {"translation_m": stats(et_cap[near_cap]),
                             "rotation_rad": stats(er_cap[near_cap])},
            "effective_ok_ticks": {"translation_m": stats(et_eff[near & usable]),
                                   "rotation_rad": stats(er_eff[near & usable])},
            "tick_state_counts": {s: int(np.sum(near & (state == s)))
                                  for s in ("ok", "missing", "invalid", "stale")},
        },
        "stationary": None if not cfg.get("stationary_intervals") else {
            "intervals_s": cfg["stationary_intervals"],
            "n_capture_samples": int(np.sum(stat_cap)),
            "capture_time_translation_m": stats(et_cap[stat_cap]),
            "capture_time_rotation_rad": stats(er_cap[stat_cap]),
            "mean_capture_translation_residual_m":
                None if not np.any(stat_cap) else np.mean(dc_cap[stat_cap], axis=0).tolist(),
        },
        "conventions": {
            "translation_residual": "c_est - c_ref (goal-camera frame, m)",
            "rotation_residual": ("r_est - r_ref in the rotation-vector chart (rad), as replay.py"
                                  if conv == "chart" else "log(R_est * R_ref^T) (rad), geodesic"),
            "tick_selection": "newest estimate with arrival_s <= tick",
        },
        "note": "Empirical sampled statistics only; not a worst-case bound.",
    }

    tick_rows = {
        "tick": np.arange(nt), "time_s": ticks, "state": state,
        "ref_available": av_t.astype(int), "est_row": idx,
        "new_estimate": new_est.astype(int),
        "capture_s": np.where(have, cap[j], np.nan),
        "arrival_s": np.where(have, arr[j], np.nan),
        "age_s": age,
        "eff_dcx_m": dc_eff[:, 0], "eff_dcy_m": dc_eff[:, 1], "eff_dcz_m": dc_eff[:, 2],
        "eff_drx_rad": dr_eff[:, 0], "eff_dry_rad": dr_eff[:, 1], "eff_drz_rad": dr_eff[:, 2],
        "eff_trans_err_m": et_eff, "eff_rot_err_rad": er_eff,
        "est_cx_m": c_e[:, 0], "est_cy_m": c_e[:, 1], "est_cz_m": c_e[:, 2],
        "est_rx_rad": rv_e[:, 0], "est_ry_rad": rv_e[:, 1], "est_rz_rad": rv_e[:, 2],
        "near_edge": near.astype(int),
    }
    cap_rows = {
        "est_row": np.arange(len(est)), "capture_s": cap, "arrival_s": arr,
        "valid": est[:, 2].astype(int), "latency_s": latency,
        "ref_available": av_cap.astype(int), "ref_gap_s": gap_cap,
        "cap_dcx_m": dc_cap[:, 0], "cap_dcy_m": dc_cap[:, 1], "cap_dcz_m": dc_cap[:, 2],
        "cap_drx_rad": dr_cap[:, 0], "cap_dry_rad": dr_cap[:, 1], "cap_drz_rad": dr_cap[:, 2],
        "cap_trans_err_m": np.where(val, et_cap, np.nan),
        "cap_rot_err_rad": np.where(val, er_cap, np.nan),
        "used_in_stats": use_cap.astype(int),
    }
    return {"summary": summary, "ticks": tick_rows, "captures": cap_rows}


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------
def _write_table(path: Path, cols: dict, header_comment: str | None = None) -> None:
    keys = list(cols)
    n = len(next(iter(cols.values())))
    with open(path, "w", newline="") as f:
        if header_comment:
            f.write(f"# {header_comment}\n")
        w = csv.writer(f)
        w.writerow(keys)
        for i in range(n):
            row = []
            for k in keys:
                v = cols[k][i]
                if isinstance(v, (float, np.floating)):
                    row.append("" if not np.isfinite(v) else f"{v:.9g}")
                else:
                    row.append(str(v))
            w.writerow(row)


def write_outputs(res: dict, out: Path, make_plots: bool = True) -> None:
    out.mkdir(parents=True, exist_ok=True)
    synth = res["summary"]["synthetic"]
    tag = "SYNTHETIC DATA - not a measurement" if synth else None
    with open(out / "characterization.json", "w") as f:
        json.dump(res["summary"], f, indent=2)
    _write_table(out / "ticks.csv", res["ticks"], tag)
    _write_table(out / "capture_residuals.csv", res["captures"], tag)
    t = res["ticks"]
    stream = {k: t[k] for k in ("tick", "time_s", "state", "ref_available", "age_s",
                                "eff_dcx_m", "eff_dcy_m", "eff_dcz_m",
                                "eff_drx_rad", "eff_dry_rad", "eff_drz_rad")}
    _write_table(out / "replay_stream.csv", stream, tag)
    if make_plots:
        plot(res, out / "plots.png")


def plot(res: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s, t, c = res["summary"], res["ticks"], res["captures"]
    tt = t["time_s"]
    state = t["state"]
    fig, ax = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    title = f"{s.get('trial_id')}  route={s.get('route')}  speed={s.get('speed')}"
    if s["synthetic"]:
        title = "SYNTHETIC - " + title
    fig.suptitle(title)

    used = c["used_in_stats"] == 1
    ax[0].plot(c["capture_s"][used], 1e3 * c["cap_trans_err_m"][used], ".", ms=3,
               color="#1f77b4", label="capture-time (at capture_s)")
    ax[0].plot(tt, 1e3 * t["eff_trans_err_m"], "-", lw=1, color="#d62728",
               label="effective (at tick)")
    ax[0].set_ylabel("translation err [mm]")
    ax[1].plot(c["capture_s"][used], np.degrees(c["cap_rot_err_rad"][used]), ".", ms=3,
               color="#1f77b4")
    ax[1].plot(tt, np.degrees(t["eff_rot_err_rad"]), "-", lw=1, color="#d62728")
    ax[1].set_ylabel("rotation err [deg]")
    ax[2].plot(tt, 1e3 * t["age_s"], "-", lw=1, color="#444")
    ax[2].axhline(1e3 * s["settings"]["max_age_s"], ls="--", color="#999",
                  label="max accepted age")
    ax[2].set_ylabel("estimate age at tick [ms]")
    ax[3].plot(c["arrival_s"], 1e3 * c["latency_s"], ".", ms=3, color="#444")
    ax[3].set_ylabel("delivery latency [ms]")
    ax[3].set_xlabel("time [s] (common time base)")

    colors = {"missing": "#bbbbbb", "invalid": "#ff7f0e", "stale": "#9467bd"}
    dt = s["settings"]["tick_s"]
    for a in ax:
        for st, col in colors.items():
            m = state == st
            for k in np.flatnonzero(m):
                a.axvspan(tt[k] - dt / 2, tt[k] + dt / 2, color=col, alpha=0.35, lw=0)
        if s.get("near_edge"):
            for lo, hi in s["near_edge"]["intervals_s"]:
                a.axvspan(lo, hi, color="#2ca02c", alpha=0.08, lw=0)
        stop = s["primary_replay_first_stop"]
        if stop:
            a.axvline(stop["time_s"], color="k", lw=1.2)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Patch(color=col, alpha=0.35, label=st) for st, col in colors.items()]
    handles += [Patch(color="#2ca02c", alpha=0.15, label="near-edge window"),
                Line2D([], [], color="k", label="primary replay stop")]
    ax[0].legend(loc="upper right", fontsize=8)
    ax[2].legend(loc="upper right", fontsize=8)
    ax[3].legend(handles=handles, loc="upper right", fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--estimator", required=True, type=Path)
    p.add_argument("--config", required=True, type=Path,
                   help="trial config JSON (t_start_s, duration_s, max_age_s, "
                        "max_ref_gap_s, tick_s, near_edge_intervals, ...)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args(argv)

    cfg = json.loads(a.config.read_text())
    for k in ("t_start_s", "duration_s", "max_age_s", "max_ref_gap_s"):
        if k not in cfg:
            print(f"config missing required key {k!r}", file=sys.stderr)
            return 2
    ref = load_reference(a.reference)
    est, warns = load_estimator(a.estimator)
    res = characterize(ref, est, cfg)
    res["summary"]["warnings"] = warns
    res["summary"]["inputs"] = {"reference": str(a.reference),
                                "estimator": str(a.estimator),
                                "config": str(a.config)}
    write_outputs(res, a.out, make_plots=not a.no_plots)
    s = res["summary"]
    print(json.dumps({"trial_id": s["trial_id"], "synthetic": s["synthetic"],
                      "completes": s["primary_replay_completes"],
                      "first_stop": s["primary_replay_first_stop"],
                      "states": s["tick_state_counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
