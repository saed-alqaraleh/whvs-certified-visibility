# Start 9: verified weight intervals and guarded trial

This experiment extends the frozen sampled certificate on the Case 1a point model, using the original hard start 9, exact pose-coordinate feedback, and a 20 ms coordinate-velocity hold. The frozen baseline is preserved separately. This is a verification of a restricted interval guard along one route.

| Initial coordinate half-width | Certified squared ratios | Updates with freedom |
|---:|---|---:|
| 1e-7 | [49.99999, 50] | All 27 initial updates |
| 1.25e-7 | [49.999999, 50] | All 26 initial updates |
| 1.5e-7 | [49.999999, 50] | First 3 of 26 initial updates |

After the initial phase the verified controller switches to ratio zero for the recorded radial updates, then ratio 25 in the terminal ball. Remaining initial-phase steps in the third row use the singleton ratio 50. The verifier covers all states in the corresponding starting box and permits arbitrary choices in each certified ratio interval. In particular the scheduled ratio is always admissible and the clamp of any real preferred ratio into the interval is admissible. The guarantee concerns the exact mathematical policy and ideal model.

## Method

Denote the weighted scalar velocity by v(x,rho). Differentiate its normal equation with respect to state and rho. For M = I + rho J^T J and b = J^T e, the weight derivative satisfies M v_rho = -(b + J^T J v). The state derivatives satisfy M v_i = -g_i - M_i v as before. All linear equations use interval residual bounds. Over the product of a state box and a weight interval, bound the held pose at time t by expanding it about the midpoint of both arguments and using interval enclosures of both derivatives. Subdivide the 20 ms hold to verify visibility and depth. At its endpoint propagate the entire image into the next box. This gives an induction over arbitrary admitted choices. The verifier also checks both sampled image-rate inequalities and pose descent over each product box in the first phase. The radial and terminal phases use the frozen proof mechanisms.

The center illustration for the second row clamps the reconstructed adaptive preference into the verified interval. It selects a value distinct from ratio 50 on five of the 26 first-phase updates, or five of 203 preterminal updates. The worst certified normalized image margin prior to terminal entry exceeds 1.75e-5. Terminal entry is guaranteed in 4.06 s. The floating-point center trace illustrates action selection. The interval product boxes support the mathematical guarantee.

## Decision

Positive-width choices are verified at multiple steps, but the accepted intervals are extremely narrow. The largest initial coordinate half-width was 1.5e-7, only 1.5 times the frozen size. Attempts at the proposed 1e-6 half-width were inconclusive because interval propagation became too wide. These attempts do not establish infeasibility. Keep the practical online guarantee open. An improved description of successor sets or a tighter reachability calculation is the next central task. This experiment does not verify the unrestricted online selector.

## Reproduce

Use Python, NumPy, SciPy and mpmath. Run python guard.py, then python refine.py, then python simulate_guard.py. JSON files record successful interval certificates, inconclusive attempts, and the nominal center trace. The three table rows correspond to certificate_4.json, refined_5.json, and refined_4.json.
