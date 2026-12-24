# Interval-Certified Visibility and Convergence of Hybrid Visual Servoing Under Sampled-Data Control

**Hybrid visual servoing · Validated interval propagation · Sampled-data control**

This research analyzes scalar-weighted hybrid visual servoing and establishes visibility and convergence certificates for prescribed weight schedules under sampled-data execution. It combines equilibrium analysis, interval enclosures over complete controller holds, terminal contraction, route selection and bounded pose-estimation error analysis with comparative simulations.

## Research at a glance

| Result | Certified evidence |
|---|---|
| Undesired stable equilibria | Connected branch for squared image-to-pose weight ratios approximately **9,615–10,000** |
| Three-phase schedule (50, 0, 25) | Ten initial boxes; **4.02–4.08 s** terminal entry under a 20 ms pose-chart hold |
| Alternative weight routes | **10** certified routes from Case 1a start 9; terminal entry within 4.06 s |
| Planar transfer | **12/12** routes from four screened starts; terminal entry 3.98–4.22 s |
| Bounded pose error | Two certified routes with componentwise bounds of 4×10⁻⁷ and 2×10⁻⁶ m and rad |

The certificates concern the stated pose-chart hold and initial sets. Separate held-camera-twist simulations evaluate noise, estimated pose and latency. Synthetic replay tests exercise the estimator interface; they are not physical measurements.

[Certified visibility margins (PDF)](figures/published/certificate_margins.pdf) · [Image trajectories (PDF)](figures/published/img_traj_case1.pdf) · [Robustness (PDF)](figures/published/robust.pdf)

## Quick start

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/verify.py
cd replay_protocol
python -m pytest -q test_characterize.py
```

The quick check validates archived file hashes, Python syntax and selected certificate-record counts and bounds. It does not replace interval certificate regeneration. Full mathematical and simulation workflows are described in [Reproducibility](docs/REPRODUCIBILITY.md).

## Research artifacts

| Path | Contents |
|---|---|
| `verification/` | Original interval arithmetic implementations, equilibrium analysis, route certificates, feasibility and bounded-error records |
| `benchmark/` | Camera model, selected certificate records and controller comparison |
| `simulation_study/` | Controller implementations, simulation drivers, raw outputs and statistical summaries |
| `figures/` | Plotting implementations and original publication PDFs |
| `replay_protocol/` | Estimator characterization, synthetic replay and measurement interface |
| `scripts/` | Read-only integrity and archived-record verification |

## Citation and licensing

A. H. Abdul Hafez, Saed Alqaraleh and Abdulaziz Alhumam. *Interval-Certified Visibility and Convergence of Hybrid Visual Servoing Under Sampled-Data Control.* Research software and data.

See [CITATION.cff](CITATION.cff), [MIT license](LICENSE) and [data license](LICENSE-DATA). [Rights and scope](docs/RIGHTS.md).
