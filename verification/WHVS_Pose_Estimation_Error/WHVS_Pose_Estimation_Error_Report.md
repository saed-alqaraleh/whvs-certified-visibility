# Bounded pose-estimation error on two verified routes

This experiment reuses Case 1a start 9 with its ratio-36 branch, and planar start 0 with its ratio-35 branch. Both use the original 20 ms holds, original sequence of admissible squared weight intervals, and original numbers of radial updates. The initial true pose belongs to the original coordinate box of half-width 1e-6. At each update the command is evaluated at the estimated pose x + d. The true pose x is propagated under that held coordinate velocity. The components of d may vary arbitrarily and independently at every update within the specified bounds. Rotational errors are additive in the principal rotation-vector chart, not separately composed rigid-rotation errors. Translation is scaled by 1 m.

## Interval verification results

| Route | Largest tested simultaneous bound per translation coordinate | Largest tested simultaneous bound per rotation coordinate | Preterminal duration | Ultimate normalized pose norm upper bound |
|---|---:|---:|---:|---:|
| Case 1a, start 9 | 4e-7 m | 4e-7 rad (2.29e-5 degrees) | 4.04 s | 1.227e-5 |
| Planar, start 0 | 2e-6 m | 2e-6 rad (1.146e-4 degrees) | 4.02 s | 6.131e-5 |

Translation and rotation attain the given bounds simultaneously. These numbers are per coordinate. The corresponding bound on either three-component norm is sqrt(3) times the tabulated component bound, in its own units. The upper bounds shown are the largest verified among the attempted simultaneous test values. At the next attempted higher values (6e-7 on Case 1a and 4e-6 on the planar target), the current preconditioned interval solve became inconclusive. The certified entry-norm upper bounds were 0.059803 and 0.059762. The radius of the true terminal region is 0.06 minus the combined error-norm bound.

## Proof outline

During the initial phase, the state and weight derivatives of the velocity are enclosed on the product of the estimated-pose box and the certified weight interval. For a center c and the weight midpoint, the held true pose uses its own initial deviation and includes the term t Dv d. This extends the earlier mean-value propagation without replacing the true pose by the estimate in the visibility calculation. Subdividing each hold encloses true image projections, positive depth and principal-chart validity throughout. The existing sample-inequality checks are applied on the estimated-pose enclosure and are additional sufficient checks.

During the ratio-zero phase, the exact held dynamics are x_next = 0.98 x - 0.02 d. Relative to the ideal radial trajectory from the uncertain initial pose of this phase, the disturbance component remains inside the original symmetric error box, including between updates. The radial segment is first enclosed without disturbances. The effect of the error on each camera-frame point is bounded using the rotation exponential Lipschitz estimate, then applied to the signed image-plane inequalities and depth. The verified normalized radial margins are greater than 6.20e-6 and 1.19e-4, respectively.

In the terminal region at ratio 25, the earlier proof gives v(y) = -y + w(y), with ||w(y)|| <= 0.852||y|| for estimates y in the radius-0.06 ball. For true x and ||d|| <= E, a 20 ms hold therefore gives
    ||x_next|| <= 0.99704||x|| + 0.03704 E.
The inequality also holds with time-scaled coefficients for all intermediate times. After entry, the smaller true ball of radius 0.06-E is invariant, the estimate remains inside the radius-0.06 ball, and the perturbation bound is E times 0.03704/0.00296 in the limit superior. This establishes practical convergence and true intersample visibility under persistent error.

## Numerical stress comparison

For each route and level, 12 simulations used the interval midpoint weights and the original starting center. Six have constant randomly signed errors and six redraw the signs at every update, at equal translation and rotation component levels. The seeded tests use four monitored points per hold. Across 120 total runs, neither geometry showed a sampled boundary violation at levels 1e-6, 1e-5, 1e-4 or 1e-3. At 1e-2, two of the 12 Case 1a runs violated visibility, while all 12 planar runs retained positive sampled margins. These finite runs have no worst-case guarantee. The gap between the tested certificates and sampled behavior is consistent with conservatism in the current enclosure and does not quantify a worst-case margin.

## Decision

This establishes mathematically nonzero robustness of the two restricted routes under the tested error model. The verified magnitudes are small and no intended estimator has been characterized here. Keep the ideal-model controller claim as the main result. Report the robustness calculation as a limited extension, without treating it as a hardware tolerance. It does not cover occlusion, heterogeneous sensor noise, physical actuation error, or a different pose-error model.

## Reproduce

Use NumPy, SciPy, and mpmath. Run python robust.py case1, python robust.py planar, python robust.py case1 refine, python robust.py planar refine, and python simulate.py. The two route JSON files are supplied with all interval records and simulation outputs. Run different geometry checks in separate processes.
