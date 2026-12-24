# Scalar weight feasibility at the image boundary

Companion to the WHVS boundary stress test. The analysis uses its saved terminal poses for all 56 runs in which the reconstructed adaptive law reached an image boundary. These are trial events from eight distinct initial poses, with seven adaptive settings per pose.

| Diagnostic | Events |
|---|---:|
| Tested | 56 |
| At least one sampled ratio gives inward motion and pose descent | 56 |
| At least one sampled ratio at or below 25 gives both | 42 |
| No sampled witness at or below 25 | 14 |

The 14 bounded-grid misses belong to starts 8 and 9 (zero-based indices in the stress test). Their smallest successful sampled ratios ranged from 29.29 to 40.43. These values are grid witnesses. The minimum feasible ratio and continuous feasibility below 25 were not determined.

## Calculation

The ratio is the squared image-to-pose residual weight ratio. For each saved pose x, evaluate the same controller used in the benchmark, v(ρ) = −(I + ρJᵀJ)⁻¹(x + ρJᵀe), with unit gain. Here e is the normalized projection error and J is its pose-coordinate Jacobian.

Sample ρ = 0 and 301 logarithmically spaced values from 10⁻⁶ to 10⁸. An image coordinate sⱼ is treated as active when its margin βⱼ − |sⱼ| is below 10⁻⁶, where β is the field-of-view half-width. A grid point passes when every active margin increases at a rate exceeding 10⁻⁸ and the descent rate −xᵀv for the energy ‖x‖²/2 exceeds 10⁻⁸. The CSV records the pose, active coordinates, smallest successful grid ratio, corresponding rates, and bounded-grid result for each trial.

## Interpretation and reproduction

The result establishes numerical pointwise witnesses at the recorded boundary poses. It leaves trajectory-wide feasibility and closed-loop convergence open. The online weight selector and velocity correction discussed as next experiments have yet to be evaluated.

Run `python reproduce.py` with Python 3, NumPy and SciPy. The script reads the included stress-test records, regenerates `boundary_feasibility.csv`, and checks the reported counts.
