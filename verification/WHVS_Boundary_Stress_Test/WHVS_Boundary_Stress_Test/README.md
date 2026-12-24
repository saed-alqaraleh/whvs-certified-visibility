# Weighted hybrid visual servoing: boundary stress test

## Matched simulations

The benchmark is Colotti et al. (2024), Table IV Case 1a, with the Milestone 2 ideal continuous-time six-DOF camera dynamics and normalized rectangular field of view. All ratios are squared image-to-pose residual weight ratios. Sixteen deterministic starts have a minimum normalized image margin of 0.002. Eight are constructed along rays from the desired pose and eight along rays from the reference undesired equilibrium. Ray selection is targeted and does not estimate a failure probability. All points start at positive depth. Each reconstruction defines the straight line using its own initial camera center and the goal.

At each start, the experiment compares eight reconstructed 2014 adaptive schedules (both common-sum and unit-peak Gaussian normalizations, image bandwidths 0.025 and 0.10, and path bandwidths 0.05 and 0.20) with fixed ratios 25 and 10,000. There are 160 runs in this comparison, with gain 1 and an 18-second horizon. A goal run ends below pose norm 0.0001. A run near the reference equilibrium ends within pose-coordinate distance 0.001. Boundary events terminate integration when a projection reaches the image edge, a depth reaches zero, or the pose leaves the principal rotation-vector chart. The output records the terminal margins and the sampled time within the certified fixed-weight range.

| Controller | Starts near goal-side boundary | Starts near trap-side boundary |
|---|---|---|
| Adaptive reconstruction | 64/64 reached goal | 8/64 reached goal, 56/64 hit an image boundary |
| Fixed ratio 25 | 8/8 reached goal | 7/8 reached goal, 1/8 hit an image boundary |
| Fixed ratio 10,000 | 8/8 reached goal | 8/8 converged to the undesired equilibrium |

The largest sampled adaptive ratio in this sweep was approximately 1,232, below the interval-validated fixed-ratio branch at approximately 9,615–10,000. No adaptive run in this sweep converged to the reference trap.

## Targeted high initial weight

An additional 16 matched adaptive runs use common-sum normalization. Here the image bandwidth is set to 0.002 and the path bandwidth is chosen explicitly so the ratio at each initial pose is 10,000. The path error is zero initially by definition of the reference line. The chosen path bandwidth is approximately 0.330. This bandwidth choice is an intervention to probe high weights. It is not a claim about the original publication's tuning.

All 16 runs reach the goal, with maximum final pose norm 5.29×10⁻⁸. Dense-solution samples at 0.1 ms resolution near the start estimate only 0.25–0.45 ms inside the verified ratio interval. The minimum sampled field-of-view margin across this set is approximately 0.002. These observations distinguish a brief high weight from the sustained fixed ratio in the matched controls. They do not rule out a different adaptive schedule sustaining a high ratio or having its own undesired equilibria.

## Reproduction

Use Python 3 with NumPy and SciPy. Run in this directory:

    python stress.py
    python activation.py

The first script generates stress.json with the 160 trial records. The second generates activation.json with the 16 intervention trials. The results are numerical evidence for the chosen start families and parameter values. Visibility events and residence times are obtained from numerical trajectories. No hardware, occlusion, or sensing error model is included.
