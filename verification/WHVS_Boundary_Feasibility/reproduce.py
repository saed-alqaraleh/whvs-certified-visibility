"""Generate the per-event weight feasibility results from the saved sweep."""
import csv
import json
from pathlib import Path

import numpy as np
from model import FOV, error_jac, features

HERE = Path(__file__).resolve().parent
WEIGHTS = np.r_[0.0, np.geomspace(1e-6, 1e8, 301)]
TOL = 1e-8


def diagnose(event):
    pose = np.array(event["final_state"])
    error, jacobian = error_jac(pose)
    image, points = features(pose)
    margins = np.tile(FOV, len(image) // 2) - abs(image)
    active = margins < 1e-6
    assert abs(margins.min()) < 1e-8 and points[:, 2].min() > 0
    velocities = np.linalg.solve(
        np.eye(6) + WEIGHTS[:, None, None] * (jacobian.T @ jacobian),
        -(pose + WEIGHTS[:, None] * (jacobian.T @ error))[..., None],
    )[..., 0]
    inward = (-np.sign(image[active]) * (velocities @ jacobian[active].T)).min(axis=1)
    descent = -(velocities @ pose)
    feasible = (inward > TOL) & (descent > TOL)
    indices = np.flatnonzero(feasible)
    first = int(indices[0]) if indices.size else None
    return dict(
        start=event["start"], **event["settings"], event_time=event["end_time"],
        pose=pose.tolist(), active_indices=np.flatnonzero(active).tolist(),
        smallest_feasible_grid_ratio=None if first is None else WEIGHTS[first],
        min_inward_rate_at_that_ratio=None if first is None else inward[first],
        pose_descent_at_that_ratio=None if first is None else descent[first],
        feasible_grid_count=int(feasible.sum()),
        feasible_at_or_below_25=bool((feasible & (WEIGHTS <= 25)).any()),
    )


def main():
    events = json.loads((HERE / "stress.json").read_text())
    rows = [diagnose(event) for event in events
            if event["outcome"] == "boundary_event" and "rho" not in event["settings"]]
    assert (len(rows), sum(r["feasible_grid_count"] > 0 for r in rows),
            sum(r["feasible_at_or_below_25"] for r in rows)) == (56, 56, 42)
    with (HERE / "boundary_feasibility.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    misses = [r for r in rows if not r["feasible_at_or_below_25"]]
    print("56 events, 56 feasible witnesses, 42 at or below 25")
    print("Minimum witness range among bounded-grid misses:",
          min(r["smallest_feasible_grid_ratio"] for r in misses),
          max(r["smallest_feasible_grid_ratio"] for r in misses))


if __name__ == "__main__":
    main()
