# Sampled visibility and convergence certificate

Case 1a geometry, ideal point projection, exact full-pose feedback and pose-coordinate velocity hold. Update interval 0.02 s. Rotations use their principal rotation vector and translations use 1 m normalization. The certificate is for the exact mathematical model. Robot twist tracking, finite precision on a deployed controller, calibration error, occlusion and joint limits are outside its scope.

## Result

For each of ten starting poses the certificate covers the entire coordinate box x₀ ± 10⁻⁷ componentwise. The ten poses include both original cap-25 failure centers and eight new perturbations around them. The minimum guaranteed normalized image margin over the first two phases is greater than 10⁻⁵. The third-phase margin is greater than 0.0012. Both bounds apply throughout the held intervals. Terminal entry takes at most 4.08 s and is followed by exponential convergence. The initial boxes are small. The result supplies ten explicit neighborhoods and does not estimate a basin volume.

The three-phase scalar policy recomputes the full weighted least-squares velocity at each sample. Its weight schedule is prescribed by the box containing the initial pose.

| Phase | Squared weight ratio | Certificate |
|---|---:|---|
| 1 | 50 | 22 or 27 updates, depending on start family. Positive depth and field-of-view margin throughout the hold. The sampled image-barrier and pose-descent inequalities hold for every state in the propagated boxes. |
| 2 | 0 | 176–180 updates, according to the individual certificate. The entire radial segment from the first-phase endpoint box to the goal is certified visible and of positive depth. Exact radial contraction brings the state into the radius-0.06 terminal ball. |
| 3 | 25 | The terminal ball is invariant throughout every update and the sampled pose norm contracts by a factor no larger than 0.99704 per 20 ms. |

The cap-25 selector failed at the first updates of these center poses in the earlier numerical experiments. This route certificate demonstrates a feasible scheduled scalar policy under cap 50 for geometric visibility and convergence. It does not certify the online nearest-weight selector, nor does it prove that no cap-25 policy with different inequalities or a different schedule can reach the same goal. The Phase 2 verification uses geometric visibility directly and does not require the earlier rate inequality at every state.

## Verification argument

For Phase 1 set F_t(x)=x+t v_50(x), where t ranges from zero to 0.02 and the velocity is evaluated at the start of the update. Given a box X with midpoint c, interval automatic differentiation encloses the projection Jacobian and Hessian throughout X. For M=I+50JᵀJ and g=x+50Jᵀe, use Mv=−g. Each derivative v_i solves Mv_i=−g_i−M_i v. The verifier uses an approximate inverse Y and validates the residual enclosure using q=||I−YM||_∞<1 and the Neumann bound. It evaluates the centered enclosure c+t v(c)+(I+t Dv(X))(X−c). Setting t=0.02 propagates the box. Subdividing the full time interval bounds projection, depth and chart validity at all intermediate times. The code separately checks strict positive slack in both signed image inequalities and in the pose-descent inequality at every Phase 1 sample.

For Phase 2, ratio zero gives v=−x. A held update has x(t)=(1−t)x for 0≤t≤0.02. The verifier bounds image margins for every radial scale in [0,1] and every Phase 1 endpoint in its closed box. With exact factor 0.98 each update, it counts how many updates suffice to enter the terminal ball.

For Phase 3, the prior feature-Jacobian curvature argument gives v=−x+d(x), with ||d(x)||≤0.852||x|| on the radius-0.06 ball at ratio 25. The interval arithmetic calculation rechecks the curvature and field-of-view bounds. For a held velocity and 0≤t≤0.02, ||x(t)||≤(1−0.148t)||x||. This proves invariance at all times and exponential decay at the sample times. All terminal signed projection-plane margins exceed 0.0036 and depths are less than 3 m, yielding the normalized margin bound 0.0012. Positive depth is also verified.

## Reproduction

Install NumPy and mpmath. Run `OPENBLAS_NUM_THREADS=1 python certify.py 8` for original failed start 8, or use index 9 for original failed start 9. Indices 0–7 are the eight nearby test poses. Each run writes the exact decimal starting pose enclosure, the propagated boxes and checked lower margins to its certificate JSON. The rounded starting pose constants define the verified centers. Python's floating-point linear solves only propose centers and preconditioners. The residual, contraction and image tests use outward-rounded 40-decimal interval arithmetic.

The theoretical extension still open is a practical neighborhood size and a certificate that constrains the online selector to keep every new sample in a certified successor set. The current scheduled route can serve as an admissible backup in that construction.
