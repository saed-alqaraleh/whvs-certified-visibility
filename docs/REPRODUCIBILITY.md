# Reproduction workflows

Use a disposable copy: original drivers may overwrite stored outputs. Run each command from its indicated directory. Python 3.13 and the numerical dependencies in the root requirements file are the reproduction target.

| Original directory under verification/ | Manuscript evidence | Archived reproduction steps |
|---|---|---|
| WHVS_Milestone_1_Package | Sec. 3 equilibrium point, trajectories, analytic interval bounds | WHVS_M1: python run_milestone.py then python verify_interval_bounds.py |
| WHVS_Milestone_2_Package | Sec. 3.2 linked equilibrium branch and Sec. 4 terminal region | WHVS_M2: python run.py then python linked.py |
| WHVS_Online_Controller_Results | Sec. 3.3 and Table 2 primary simulations | python run.py then python audit.py |
| WHVS_Continuous_Weight_Feasibility | Sec. 3.3 and Table 2 feasible intervals and targeted starts | python heldout.py then python neighborhoods.py then python check.py |
| WHVS_Boundary_Feasibility | Sec. 3.3 historical boundary feasibility check | python reproduce.py |
| WHVS_Boundary_Stress_Test | Sec. 3 development baseline and activation study | WHVS_Boundary_Stress_Test: python stress.py then python activation.py |
| WHVS_Sampled_Visibility_Certificate | Table 3 first row, 20 ms schedule | OPENBLAS_NUM_THREADS=1 python certify.py INDEX (0 through 9) |
| WHVS_Start9_Verified_Routes | Table 3 second row, ten alternative routes from start 9 | python branches.py |
| WHVS_Planar_Target_Transfer | Table 3 third row, 12 routes, screen and radial counterexamples | python second.py then python verify_transfer.py |
| WHVS_Pose_Estimation_Error | Table 3 fourth row and Table 4; bounded errors and 120 stress trials | python robust.py case1; python robust.py planar; repeat each with refine appended; python simulate.py |
| WHVS_Estimator_Measurement_and_Replay | Measurement protocol and synthetic checks | python smoke_test.py; see README.md for CSV replay arguments |


## Simulation and figures

```sh
cd simulation_study
python experiments.py ../benchmark out
python extra.py ../benchmark out
python qpbuf.py ../benchmark
python traces.py ../benchmark
python robust.py ../benchmark
python summarize.py
mkdir -p figs
python makefigs.py
python robfig.py
```

From the repository root, `mkdir -p out_b && cd out_b && python ../figures/eq.py ../benchmark && python ../figures/figs.py ../benchmark` regenerates the equilibrium and certificate plots. The publication PDFs in `figures/published/` are preserved; the compact layouts are not identical to the standard plotting workflow.

The benchmark directory contains the four planar records used by the comparison driver; the full twelve-route set is in `verification/WHVS_Planar_Target_Transfer/`.

Run `python compare.py` in `benchmark/` for the selector/QP comparison. Run `python smoke_test.py` and `python -m pytest -q test_characterize.py` in `replay_protocol/` for synthetic replay checks.
