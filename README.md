# Interval-Certified Visibility and Convergence of Hybrid Visual Servoing Under Sampled-Data Control

**Validated intersample visibility · Certified equilibrium analysis · Hybrid visual servoing**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25613238.svg)](https://doi.org/10.5281/zenodo.25613238) [![Archived evidence verification](https://github.com/saed-alqaraleh/whvs-certified-visibility/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/saed-alqaraleh/whvs-certified-visibility/actions/workflows/verify.yml) [![Software: MIT](https://img.shields.io/badge/software-MIT-blue)](LICENSE) [![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-blue)](LICENSE-DATA)

Hybrid visual servoing combines image and pose errors to balance feature visibility and direct camera motion. A positive pose weight alone, however, does not exclude undesired stable equilibria, and visibility at controller updates does not establish visibility between them. **This research connects interval-validated equilibrium analysis with constructive weight scheduling to certify visibility throughout sampled-data holds and convergence to the desired pose.**

The framework combines interval automatic differentiation, validated root continuation, intersample enclosure propagation, radial visibility certification and terminal contraction. The accompanying implementation and numerical records cover a standard four-point benchmark (Case 1a), planar target transfer, bounded pose-estimation error and comparative camera-twist simulations.

## Research at a glance

| Contribution | Certified or measured evidence |
|---|---|
| Undesired stable equilibria | **20 connected parameter segments** certify an exponentially stable undesired branch over squared weight ratios approximately **9,615–10,000**. |
| Intersample visibility | A three-phase schedule certifies ten initial pose boxes with half-width $10^{-7}$; minimum preterminal image margin exceeds **$1.07\times10^{-5}$**. |
| Terminal convergence | All ten boxes enter the radius-0.06 terminal ball in **4.02–4.08 s**; the pose norm contracts by a factor at most **0.99704** per 20 ms update at $\rho=25$. |
| Certified route selection | **10 alternative routes** from Case 1a start 9 enter the terminal ball within 4.06 s. |
| Planar transfer | **12/12 attempted routes** from four screened starts certify, with terminal entry in 3.98–4.22 s. |
| Bounded pose-estimation error | Two full-route certificates admit componentwise translation and rotation errors of $4\times10^{-7}$ and $2\times10^{-6}$ m and rad, respectively. |
| Comparative simulation | The state-based schedule succeeds on all 300 random starts and 14 border starts under both evaluated models; the certified sequences retain sampled visibility on all 14 border starts in the noisy held-twist evaluation. |

The interval certificates use the stated pose-chart hold, target geometry and initial sets. The held-camera-twist experiments are separate simulation evaluations.

![Certified intersample visibility margins](figures/overview/certificate_margins.png)

*Certified margin bounds and sampled margins for the prescribed schedule. [Original publication figure (PDF)](figures/published/certificate_margins.pdf).*

## Framework and analytical contributions

For goal-relative pose $x$, image residual $e(x)$ and its Jacobian $J(x)$, the common-velocity weighted law (unit gain) is

$$
v_\rho(x)=-(I+\rho J^\top J)^{-1}(x+\rho J^\top e(x)),
\qquad \rho=\lambda_{\mathrm{image}}^2/\lambda_{\mathrm{pose}}^2.
$$

The weight is a squared residual-multiplier ratio. The sampled-data certificate uses $x(t_k+t)=x_k+t v_\rho(x_k)$ for $0\le t\le T$, with $T=0.02$ s.

### 1. Validated equilibrium analysis

Interval Krawczyk inclusion certifies stationary roots; interval $LDL^\top$ pivots establish positive Hessian definiteness. Independently certified shared endpoints connect the 20 parameter segments, establishing a stable branch rather than a collection of numerical root estimates. [Branch records](verification/WHVS_Milestone_2_Package/WHVS_M2/results/linked.json).

### 2. Constructive three-phase schedule

```mermaid
flowchart LR
 A[Initial pose box] --> B[Phase 1: ratio 50]
 B --> C[Certified radial visibility]
 C --> D[Phase 2: ratio 0]
 D --> E[Terminal ball]
 E --> F[Phase 3: ratio 25]
 F --> G[Convergence to goal]
```

The first phase propagates interval boxes and verifies positive depth and visibility over complete holds. The radial phase uses the exact factor 0.98 per update and verifies every radial scaling of the endpoint box. The terminal phase establishes invariance and contraction using a geometry-dependent Jacobian Lipschitz bound.

### 3. Terminal contraction

On the terminal ball of radius $r_t$, let $K$ bound the Lipschitz constant of $J$. The controller satisfies $v_\rho(x)=-x+w$ with

$$
\|w\|\le q_\rho\|x\|,\qquad q_\rho=\frac{\sqrt{\rho}Kr_t}{4}.
$$

For $q_\rho<1$, the norm contracts by at most $1-(1-q_\rho)T$ per update. For Case 1a, $r_t=0.06$ and $K<11.36$ give the stated contraction factor at ratio 25. [Terminal interval bounds](verification/WHVS_Milestone_2_Package/WHVS_M2/results/region.json).

### 4. Route selection and transfer

The verifier admits intervals of first-phase weights, allowing a choice among certified routes at the first update. The same enclosure procedure is applied to a planar target and extended to bounded additive pose-estimation errors. Each certificate retains its geometry, initial set and weight sequence.

## Quick start — verify the archived evidence

Use Python 3.13 and the numerical dependencies supplied with the repository.

```bash
git clone https://github.com/saed-alqaraleh/whvs-certified-visibility.git
cd whvs-certified-visibility
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install -r requirements.txt
python scripts/verify.py
python -m pytest -q replay_protocol/test_characterize.py
```

The CPU workflow checks the SHA-256 inventory, Python syntax, linked equilibrium records, terminal constants, route counts, selected visibility and entry bounds, and simulation summaries. Estimator tests exercise synthetic inputs. No physical robot, external dataset or accelerator is required for these checks.

## Reproduction workflows

| Workflow | Inputs and scope |
|---|---|
| Archived evidence verification | Included certificate records, simulation outputs and checksums |
| Mathematical regeneration | Original `mpmath.iv` implementations for equilibrium, interval propagation, terminal bounds and bounded errors |
| Simulation reproduction | Camera model, controller implementations, frozen starts, configurations and numerical drivers |
| Estimator characterization | Synthetic replay and an interface for externally recorded measurements |
| Figure generation | Original numerical outputs and plotting scripts; publication PDFs preserved |

For a direct terminal-bound calculation, from the repository root:

```bash
cd verification/WHVS_Milestone_2_Package/WHVS_M2
python -c "from run import region; print(region())"
```

For complete regeneration, follow [reproduction instructions](docs/REPRODUCIBILITY.md). Original drivers may overwrite archived outputs; execute them in a separate copy. Archived-record verification is distinct from re-executing the interval proofs.

## Experimental evidence

### Interval certificates

| Certificate | Starts / routes | Initial box half-width | Terminal entry (s) | Evidence |
|---|---:|---:|---:|---|
| Case 1a schedule | 10 / 10 | $10^{-7}$ | 4.02–4.08 | [Records](verification/WHVS_Sampled_Visibility_Certificate/) |
| Case 1a alternative routes | 1 / 10 | $10^{-6}$ | ≤4.06 | [Records](verification/WHVS_Start9_Verified_Routes/branches.json) |
| Planar routes | 4 / 12 | $10^{-6}$ | 3.98–4.22 | [Records](verification/WHVS_Planar_Target_Transfer/results.json) |
| Bounded-error routes | 2 / 2 | $10^{-6}$ | 4.02–4.04 | [Records](verification/WHVS_Pose_Estimation_Error/) |

### Comparative simulation

The evaluation includes 150 random starts per geometry and 14 near-border starts. The state-based WHVS schedule is compared with fixed-weight WHVS, IBVS, PBVS, 2.5D visual servoing, switched IBVS/PBVS and CLF–CBF quadratic-program controllers. Exact and realistic held-twist evaluations are recorded separately, including noise, estimated pose and latency.

![Image trajectories for Case 1a](figures/overview/img_traj_case1.png)

*[Original Case 1a image trajectories (PDF)](figures/published/img_traj_case1.pdf) · [Planar trajectories (PDF)](figures/published/img_traj_planar.pdf) · [Robustness evaluation (PDF)](figures/published/robust.pdf).*

See [simulation summaries](simulation_study/out/summary.json), [additional evaluations](simulation_study/out/extra.json), and [robustness records](simulation_study/out/robust.json). These experiments characterize simulated performance; they do not extend the interval guarantees to arbitrary initial poses or physical hardware.

## Repository and evidence map

| Directory | Contents |
|---|---|
| `verification/` | Interval arithmetic, root continuation, feasibility, sampled-data and bounded-error certificates |
| `benchmark/` | Camera models, selected certificates and controller comparison |
| `simulation_study/` | Simulation drivers, controller implementations and original numerical outputs |
| `figures/` | Publication figures, plotting implementations and README previews |
| `replay_protocol/` | Estimator characterization, synthetic replay and measurement interface |
| `scripts/` | Archived-evidence verification |
| `docs/` | Reproduction instructions, manuscript correspondence and rights |

[Reproduction instructions](docs/REPRODUCIBILITY.md) · [Manuscript evidence map](docs/PAPER_MAP.md) · [Rights and scope](docs/RIGHTS.md)

## Citation and licensing

A. H. Abdul Hafez, Saed Alqaraleh and Abdulaziz Alhumam. *Interval-Certified Visibility and Convergence of Hybrid Visual Servoing Under Sampled-Data Control.* Research software and reproducibility materials, version 1.0.0.

Machine-readable citation information is provided in [CITATION.cff](CITATION.cff). The original software is licensed under [MIT](LICENSE); original research data and figures are licensed under [CC BY 4.0](LICENSE-DATA). Third-party dependencies retain their respective licenses.
