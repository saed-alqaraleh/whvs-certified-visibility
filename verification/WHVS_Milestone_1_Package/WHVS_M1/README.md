# Weighted hybrid visual servoing — Milestone 1

Prepared 15 November 2026 for Dr. A. H. Abdul Hafez.

Read **WHVS_Milestone_1.pdf** first. Editable LaTeX source is included.

## Main results

1. A common-velocity, full-image/full-pose least-squares reconstruction of the 2014 controller architecture.
2. A numerically stable wrong equilibrium on the 2024 T-RO Case 1a geometry at fixed squared-weight ratio rho=10000. Translation error: 2.7647 m; rotation error: 61.7473 degrees. All four points are inside the chosen normalized FOV. This is not a failure claim about the original 2014 adaptive weighting schedule.
3. A proven sufficient convergence-ball condition using an unweighted common pose Lyapunov function, permitting bounded rapidly varying weights. Explicit analytic geometry bounds are checked with interval arithmetic. For rho <=25 a radius-0.03 normalized pose ball is certified; for rho <=10000 radius 0.001 is certified.

The certificate assumes exact features, depth and pose; continuous-time six-DOF camera actuation; a static point target; and no joint limits, saturation, collision or self-occlusion. It is a small local region, not the full basin. The numerical equilibrium has not been interval-certified; no exhaustive equilibrium enumeration or novelty clearance is claimed.

## Reproduce

Use Python 3.11+ with packages in requirements.txt:

```bash
python -m pip install -r requirements.txt
python run_milestone.py
python verify_interval_bounds.py
```

The scripts resolve output locations relative to their own directory. The first run generates all root checks, 24 failure trajectories, 48 certified-ball trajectories, a limited continuation, plots and JSON/CSV/NPZ records. Assertions fail if the principal numerical checks fail. It uses a documented root seed, not an exhaustive root search. Runtime depends on hardware (typically minutes).

To compile the report on a normal TeX installation, from this folder:

```bash
pdflatex WHVS_Milestone_1.tex
pdflatex WHVS_Milestone_1.tex
```

## Files

- `model.py`: pinhole camera, analytic feature Jacobian, physical twist map, weighted controller.
- `certificate.py`: analytic conservative bounds, without sampling.
- `verify_interval_bounds.py`: interval evaluation of those bounds, not of the equilibrium.
- `run_milestone.py`: executable numerical reproduction and independent checks.
- `results/summary.json`: exact parameters, seed, software versions, numerical equilibrium, eigenvalues, all trial initial states and summaries.
- `results/interval_bounds.json`: interval enclosures and rounded numerical bounds.
- `results/trajectories.npz`: arrays of trajectory samples.
- `results/branch.csv`: only successfully refined equilibrium points. Failure of continuation is not proof of bifurcation or absence of roots.
- `results/trajectories.pdf` and `.png`, `results/equilibrium_image.pdf`: figures.
- `WHVS_Milestone_1.tex` and `.pdf`: derivation, proof, experiment and next research decisions.
- `SHA256SUMS.txt`: checksums for the package's other files.

## Coordinate and weight conventions

Goal-camera-frame landmarks are reconstructed from Table IV Case 1a of Colotti et al., IEEE T-RO 2024, DOI 10.1109/TRO.2024.3422050. The world goal center is (-0.66,-0.43,2.49), with rotation diag(1,-1,-1). Camera pose x=[C/ell,r] uses ell=1 metre and the principal rotation-vector chart. Projection is p=Exp(r)^T(Q-C), followed by p_xy/p_z. The norm couples translation and rotation; radius 0.03 is not a box permitting 3 cm and 0.03 rad simultaneously.

rho is the ratio of **squared** residual multipliers: rho=lambda_image^2/lambda_pose^2. Ratios and certificates depend on the declared unit normalization. Controller gain k=1 in simulations.

## Next decision

The result supports continued investigation, not a T-RO submission yet. Prioritize independent proof review, reproduction of the original adaptive schedule, validated root continuation, and a substantially enlarged anisotropic certified region. Do not add complexity or claim global stability before that gate is passed.
