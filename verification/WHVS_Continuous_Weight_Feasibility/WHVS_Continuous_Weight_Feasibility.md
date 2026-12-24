# Continuous weight selection and held-out simulation

## Continuous feasibility check

The controller family is v(rho) = -(I + rho JᵀJ)⁻¹(x + rho Jᵀe). The inequalities A v ≥ b encode both signed field-of-view margins with hdot ≥ −5h and the pose descent requirement xᵀv ≤ −0.2||x||². Because JᵀJ is positive semidefinite, det(I + rho JᵀJ) is positive for nonnegative rho. Multiplying each slack by the determinant produces a polynomial of degree at most six, with no change in its sign. The solver uses a spectral decomposition and rescales the ratio over subintervals to improve conditioning. It partitions each subinterval at the numerical real roots and checks each open segment and endpoint. Returned intervals are numerical. There is no interval-arithmetic proof of root completeness, particularly for nearly multiple roots.

At the original two failed starts the solver returned:

| Start | Feasible set over [0,25] | Feasible set over [0,10,000] |
|---|---|---|
| 8 | Empty | [25.410812, 715.974960] |
| 9 | Empty | [34.114868, 569.767915] |

Direct Brent solves on the minimum constraint slack independently reproduced both lower endpoints to within 1e-8. An independent dense sweep of 1,001 ratios agreed with the polynomial classifications on 26 initial poses wherever the absolute slack was above 1e-8.

## Matched trials

The primary holdout contains 24 new poses, 12 sampled by rays around the goal and 12 around the verified wrong equilibrium. Four poses per family use each starting image margin 0.0005, 0.005 and 0.025. The additional neighborhood stress set contains four seeded ray perturbations around each of the original two failure starts, with starting image margin 0.002. They are new poses, deliberately targeted to probe persistence of the previous failure. Neither set is intended to estimate population-wide success rates.

All controllers share the same ideal kinematics, target geometry, 20 ms update, hold in pose-coordinate velocity, ten equally spaced visibility checks per update, 18 s horizon, and pose tolerance 1e-4. The adaptive comparator uses the reconstructed common-sum normalization with widths 0.025 and 0.05. The new selector first tests the capped adaptive preference and computes the weight intervals if that preference fails. It chooses a weight nearest the preference in log(1+rho) from interval endpoints and tested interior points, then directly checks the original inequalities. The fallback solves the same six-velocity QP as the prior milestone if no checked scalar weight is found. The cap of 50 is a prespecified comparison for this run, suggested by the two original failed poses. The test demonstrates sampled visibility, rather than a continuous-time safety guarantee.

| Controller | Held-out joint successes | Near known failures |
|---|---:|---:|
| Scalar selector, cap 25 | 24/24 | 0/8 |
| Scalar selector, cap 50 | 24/24 | 8/8 |
| Scalar plus QP, cap 25 | 24/24 | 8/8 |
| Fixed ratio 25 | 24/24 | 4/8 |
| Fixed ratio 10,000 | 12/24 | 0/8 |
| Adaptive reconstruction | 15/24 | 0/8 |
| Scalar selector, cap 10,000 | 24/24 | Not run |

The eight bounded-scalar neighborhood runs stop at their first updates. The cap-25 QP recovers all eight with 33 total fallback updates. Both successful neighborhood methods retain positive sampled margins. Their worst margins are 0.001348 for the cap-50 scalar selector and 0.000674 for cap-25 scalar plus QP. Fixed ratio 10,000 leaves all 12 trap-side holdout runs and all eight neighborhood runs within 2.5e-7 of the known undesired equilibrium after 18 s. The unfiltered adaptive baseline has seven visibility events and two timeouts in the primary set, and eight visibility events in the targeted set.

## Implication

On these benchmarks the cap of 25 creates a repeatable local feasibility restriction. Raising it to 50 resolves every observed restriction, while the QP provides a demonstrated option when the cap of 25 is required. The data support leading with scalar weight selection and treating QP as a bounded-weight fallback. They do not establish that a cap of 50 is sufficient for other geometries, that the cap-25 certificate extends to cap 50, or that poses infeasible for every scalar weight exist. The next theoretical task is to certify a domain of recursive scalar feasibility and visibility.

## Reproduce

Run `python heldout.py`, `python neighborhoods.py`, and `python check.py` with Python, NumPy and SciPy. The two JSONL files contain all 216 simulations with per-update traces and the saved initial poses. Trace columns are time, six pose coordinates, and the scalar ratio (null for QP). Outcome and minimum sampled margin are recorded per run. The original stress records are included for starts 8 and 9.
