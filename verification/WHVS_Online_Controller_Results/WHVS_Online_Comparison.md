# Visibility-aware hybrid visual servoing

The experiment reuses all 16 initial states from the Case 1a boundary stress test. Eight were constructed near the goal-side boundary and eight near the trap-side boundary. Each begins with a smallest normalized image margin of 0.002. Every run uses the same point geometry and pose coordinates as the earlier study. The archived adaptive and fixed-weight controls were integrated with adaptive-step continuous-time solvers. The new controls update at fixed intervals, so the comparison matches initial states, model and tolerances for goal attainment, while the integration schemes differ.

## Controller definitions

Use both signed field-of-view margins h_j = beta_j ± s_j. At each update require their directional derivatives to satisfy hdot_j >= -5 h_j. Also require x^T v <= -0.2 ||x||², where x is the pose-chart error and v its coordinate velocity. The selected scalar velocity comes from the original weighted least-squares family. The selector minimizes distance in log(1+rho) to the reconstructed common-sum adaptive ratio, with image and path Gaussian widths 0.025 and 0.05, respectively. It considers the capped nominal ratio, zero, and the positive grid defined in run.py. It requires an extra 1e-9 slack on the image inequalities during the scalar search.

When no scalar candidate passes, the fallback projects the capped nominal velocity onto the linear constraints in Euclidean norm using a six-variable convex QP. The QP solver must report success and satisfy all constraints within 1e-8. The scalar-only implementation stops at a failed selection. There is no fallback to an unconstrained velocity.

The simulation holds the selected coordinate velocity for one sample interval. Visibility, depth, and chart validity are checked at ten substeps per interval. The goal tolerance is pose norm below 1e-4 and the timeout is 18 seconds. The result is numerical visibility at monitored times. It supplies no formal intersample or global feasibility guarantee.

## Results

| Update interval | Controller | Goal and visibility | Minimum sampled margin | Highest selected ratio | QP steps |
|---|---|---:|---:|---:|---:|
| 20 ms | Scalar, cap 25 | 14/16 | 0.000826173 | 25 | 0 |
| 20 ms | Scalar + QP, cap 25 | 16/16 | 0.000690059 | 25 | 8 |
| 20 ms | Scalar, cap 10,000 | 16/16 | 0.000826173 | 10000 | 0 |
| 10 ms | Scalar, cap 25 | 14/16 | 0.00106395 | 25 | 0 |
| 10 ms | Scalar + QP, cap 25 | 16/16 | 0.00091889 | 25 | 13 |
| 10 ms | Scalar, cap 10,000 | 16/16 | 0.00106395 | 10000 | 0 |

The scalar-only failures at cap 25 are starts 8 and 9, both at the initial update. The QP recovered them with 1 and 7 steps at 20 ms and 1 and 12 steps at 10 ms. At these two initial poses the same upper image-coordinate constraint excludes the whole interval [0,25] according to a dense-grid intersample slack bound. The estimated upper slacks are -0.0004124 and -0.0225907. This calculation uses the analytical ratio-derivative norm bound and floating-point evaluations without interval rounding. It is not an interval-arithmetic certificate.

Archived baselines on the same initial states:

| Controller | Goal-side starts | Trap-side starts |
|---|---:|---:|
| Reconstructed adaptive, 8 settings per start | 64/64 joint successes | 8/64 joint successes, 56 boundary events |
| Fixed ratio 25 | 8/8 joint successes | 7/8 joint successes, 1 boundary event |
| Fixed ratio 10,000 | 8/8 joint successes | 0/8 joint successes, 8 undesired equilibria |

The higher-cap selector succeeded throughout this finite test using temporary changes in ratio. In these controlled runs the QP adds a way to retain the cap of 25 on the scalar portion while permitting a velocity outside the scalar family on the two problematic starts. The value 25 bounds the earlier local certificate. The 16 boundary starts lie outside that local certificate, and the study does not extend that proof.

## Reproduction

Install Python 3, NumPy and SciPy. Run `python run.py` and then `python audit.py`. Results and sampled pose traces are in results.json, and the bounded-scalar failure check is in audit.json. Trace columns are time, six pose coordinates, minimum image margin, selected scalar ratio (null for QP or final record), and QP flag. The contained stress.json is the archived baseline record. A fixed weight of 10,000 and a selector with a maximum weight of 10,000 are different controllers.
