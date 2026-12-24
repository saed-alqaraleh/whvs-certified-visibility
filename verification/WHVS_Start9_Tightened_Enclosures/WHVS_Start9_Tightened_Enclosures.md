# Tightened successor enclosures for start 9

This experiment uses the same Case 1a point geometry, original start 9, 20 ms coordinate-velocity hold, and ratio cap of 50. It extends the restricted interval guard. All weight ratios are squared image-to-pose ratios. The starting boxes are in normalized pose coordinates and use the same exact decimal center as the previous experiment.

| Result | Initial box half-width | Admissible ratio interval | Updates permitting that interval |
|---|---:|---|---:|
| Earlier guard with freedom at every initial update | 1.25e-7 | [49.999999, 50] | 26 |
| Earlier largest verified box | 1.5e-7 | [49.999999, 50] | 3 |
| Tightened guard | 1e-6 | [49.999, 50] | 26 |

The new box is ten times the frozen 1e-7 half-width and eight times the earlier half-width for freedom at every initial update. The new interval is 1,000 times wider than the matched 26-update result. It remains close to the scheduled ratio 50.

## Method

Write M(x,rho)v = -g(x,rho), with M = I + rho J^T J and g = x + rho J^T e. Enclose v over a state box and weight interval through the interval residual bound. Differentiate the normal equation to obtain the state and weight derivatives. A midpoint mean-value bound based on these derivative enclosures gives a second, narrower enclosure for v. Use that narrower enclosure in the derivative equations once more before propagating the next state. The factored right-hand side combines terms with the same feature Jacobian factors before interval evaluation. Each refinement starts from an enclosing interval, so the refined velocity and derivatives enclose the same exact solutions.

For an oriented box x = c + Pz, evaluate the derivative enclosures over its axis-aligned hull. Use the floating-point midpoint of (I + T D_x v)P as the successor basis, where T is the hold duration. The calculation represents that basis by its decimal entry intervals and uses an interval inverse. The midpoint supplies coordinates only. The propagated coordinate set contains the centered mean-value image and weight variation, and is symmetrized componentwise. Over the full hold, subdivide time and verify positive image and depth margins and chart validity. Endpoint propagation into the next verified box supports induction for arbitrary sequences of weights in the stated interval. The sampled rate inequalities are also checked over each product enclosure.

The one-pass derivative calculation and a QR basis trial were inconclusive for the principal 1e-6, width-0.001 configuration. The refined calculation with a transported basis passed. The same refined calculation with the identity basis also passed. These checks demonstrate that a moving basis is unnecessary for the principal result. The comparisons do not establish which representation is best on a wider domain.

## Outcome and limits

After the 26 initial updates, the held controller uses ratio zero for 177 radial updates and then ratio 25 in the terminal ball. The transported-basis proof guarantees positive visibility throughout the whole route and terminal entry by 4.06 s. The certified normalized image margin before entry exceeds 2.14e-5. In the floating-point center illustration, clamping the reconstructed preference into the certified interval produced five choices distinct from ratio 50. The proof covers all allowed sequences, independently of this illustration.

Additional trials at half-width 1e-6 with ratio bands of width 0.002 and 0.003 were inconclusive. Trials at half-widths 2e-6, 3e-6 and 5e-6 with ratio band width 0.001 were also inconclusive. No controller failure is implied by an inconclusive enclosure. The tenfold neighborhood milestone is achieved for start 9 under the ideal model. A materially broader freedom for the selector, other starting domains and real-world tracking remain open. The evidence supports a certified restricted online guard with a scheduled continuation, and does not extend the guarantee to the unrestricted selector.

## Reproduce

Use Python, NumPy, SciPy and mpmath. Run python oriented.py, python compare.py, and python frontier.py in that order. certificate_6.json is the principal transported-basis certificate. axis_certificate.json records the matched axis-aligned check. comparison.json includes the nominal trace. trials.json and frontier.json record the current outcomes. The QR, unrefined transported-basis and factored one-pass trial logs are retained as comparison records.
