# Optimization Bias in Normalized Policy Gradients: Sharp Bounds and Attracting Equilibria

This repository reproduces the bandit examples, numerical experiments, three figures and two tables in Bram Brongers’ paper. Each simulated MDP is defined by a seed. The archive stores fitted parameters, solver diagnostics and per-run sufficient statistics.

## Install

Use 64-bit Python 3.12 and a CPU. The reference environment used Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1, Numba 0.60.0 and Clarabel 0.10.0. The lock file pins the complete numerical environment. On Windows, pip builds the pinned Matplotlib dependency kiwisolver with the Microsoft C++ Build Tools.

~~~sh
git clone --branch v1.0.0 https://github.com/quaere-verum/normalized-policy-gradients.git
cd normalized-policy-gradients
python -m venv .venv
~~~

Activate with `source .venv/bin/activate` on Linux or macOS, or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Run the following commands from the checkout.

~~~sh
python -m pip install -r requirements-lock.txt
python -u -m repro verify --output results/verify
python -u -m repro smoke --output results/smoke
~~~

**Verify** checks both analytical examples and the finite-step bandit calculation. It reconstructs figures, tables, confidence intervals and case-level results from the archived records. This includes fresh Bellman evaluations at the 728 primary equilibria and all 6,144 terminal parameters in Table 1. Allow a few minutes on a laptop.

**Smoke** solves a reduced set of constrained reward problems, constructs rewards, integrates mean fields, selects equilibria from those newly integrated flows, estimates observation radii, calibrates the step sizes and runs short paired stochastic trajectories. The constructed planar example uses its archived radius after checking representative grid points. The first run includes Numba compilation.

**Full reproduction** starts from the experiment definitions and seeds. It solves 1,152 constrained endpoints, integrates 12,000 mean-field trajectories, estimates basin boundaries and executes more than 138 million sampled updates. Allow tens of minutes or longer depending on CPU, solver and number of workers. Each stage reports its own progress. Four workers parallelize the final trajectory experiment.

~~~sh
python -u -m repro full --output results/full --workers 4
~~~

## Results

Paths below are relative to the chosen output directory. Component guides give individual commands, numerical tolerances, seeds and descriptions of the archived files.

| Paper | Generated outputs | Methods and commands |
| --- | --- | --- |
| Section 4.3, Figure 1 and Section 5.1 | `bounds/sec5_bandit_kl.pdf`, `bounds/bandit_verification.json`, constrained endpoints and descent counts | [Constrained rewards](repro/bounds/README.md) |
| Figure 2 and Sections 5.2–5.3 | `fields/descent_and_equilibria.pdf`, paired estimates, equilibrium diagnostics and complete location-cluster memberships | [Gaussian rewards and equilibria](repro/fields/README.md) |
| Figure 3 and Appendix B.4 | `bounds/stochastic_residence.pdf`, residence statistics and covariance estimates | [Constructed equilibria](repro/bounds/README.md) |
| Table 1 and Section 5.4 | `trajectories/table1.tex`, `trajectories/table1.csv`, `trajectories/case_results.csv`, `trajectories/diagnostics.json` | [Stochastic trajectories](repro/trajectories/README.md) |
| Table B.1 | `protocol.tex`, from the case count and simulation settings | [Analysis entry point](repro/__main__.py) |

Verification uses archived first-exit times and tail moments. The full workflow resimulates them. Numerical equilibrium classifications and estimated observation radii depend on the documented tolerances and grid resolution. Different numerical libraries can produce small differences near a classification threshold. Release validation covered the archive checks and the reduced simulation pipeline. The complete stochastic campaign was not rerun for this release.

The [MIT license](LICENSE) applies to the original code and generated data. Dependencies are installed separately under their respective licenses.
