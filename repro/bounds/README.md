# Constrained rewards and constructed equilibria

Run these commands from the repository root in the documented Python environment.

```sh
python -m repro.bounds verify --output results/verify/bounds
python -m repro.bounds smoke --output results/smoke/bounds
python -m repro.bounds full --output results/full/bounds
```

Add `--stage bandit`, `--stage constrained`, `--stage synthesis`, or `--stage residence` to run an individual experiment.

| Stage | Verification | Full reproduction |
| --- | --- | --- |
| `bandit` | Solve all scalar KL sublevel endpoints, check the finite-step counterexample, and draw Figure 1 (`sec5_bandit_kl.pdf`). | Same computation, requiring no simulation. |
| `constrained` | Reconstruct 288 reference policies, check the four rules' KL calibrations and saved primal-dual gaps, reevaluate the 246 descent witnesses by solving the Bellman equations, and recompute the 24-MDP bootstrap. | Starting from seeded MDP draws, solve for each rule's lower endpoint at expected exact KL 0.01 and evaluate the chosen rewards after the sampled update. |
| `synthesis` | Recompute the gradients, mean fields, Jacobians, noise covariances, Lyapunov inequalities, and matched learning rates of the four constructed examples. | Rebuild the rewards and observation radii. The planar radius uses a 161 by 161 grid. |
| `residence` | Rebuild Figure 3 (`stochastic_residence.pdf`) and its uncertainty intervals from the four examples and the 768 archived first exits and tail summaries. | Rebuild the examples and simulate the 768 normalized trajectories plotted in Figure 3. |

The aggregate commands run `bandit`, `constrained` and `residence`. The latter includes `synthesis`. Verification takes seconds on a CPU. The smoke run exercises 12 endpoint computations and both MDP reward optimizations, checks two planar starting points and simulates two 64-update replicates per example and learning rate. It uses the published planar radius. Full reproduction involves 1,152 endpoint computations, up to 3,000 integration steps per planar grid point and 15.36 million stochastic updates. Allow several minutes on a modern CPU, depending on the solver and the grid integration. The programs print elapsed time, completed policy counts, grid blocks and trajectory replicates.

## Fixed-gradient experiments

At each reference policy the original Gaussian reward fixes the target gradient and the reward bound (its largest absolute entry). The code calibrates the step using that reward and then minimizes first-order improvement with the step held fixed. It parameterizes advantages in the null space of the conditional centering and gradient constraints. A state potential implements the reward box, and an exponential cone for each nonconstant tilted action probability implements the expected exact KL constraint. The two normalized rules use zero regularization. Ordinary and sampled natural gradients have constant improvement at a given gradient.

Clarabel uses absolute and relative gap and feasibility settings of `3e-10` and a 160-iteration limit. The acceptance checks use feasibility and solver residuals up to `1e-8` and a primal-dual gap up to `1e-8 * max(1, abs(objective))` in unscaled first-order units. Numerically marginal problems use a smooth primal solve and globally supporting linear programs. Equivalent optimal rewards can differ through a state potential, and near-equal objectives can have slightly different finite-step changes. The verification path evaluates the exact witnesses used for the published counts.

* `data/bounds/endpoints.csv` contains one row per MDP draw (0–23), feature map, logit range and rule. The fields `value` and `dual` are in units of step size times first-order improvement. The strict-descent threshold is `value < -1e-10`. The actual expected gain is retained for the selected descent rewards.
* `data/bounds/descent_rewards.npz` contains one numeric array per descent row, keyed by draw, feature map, logit range and rule. The first S × A entries are the advantage in state-major order and the last S entries are a Bellman potential. Together they reconstruct the reward. Verification checks the fixed gradient, reward cap, exact expected KL and actual expected return change. For the remaining rows it checks the archived endpoints and their reported dual gaps. Fresh optimization is available with `full --stage constrained`.
* `constrained_rewards.json` reports the counts and percentile intervals. The bootstrap resamples whole MDPs 4,000 times with seed 731429. `bandit_kl_intervals.csv` records the endpoints for Figure 1. `bandit_verification.json` records the calibrated step, three thresholds and the calculation at t = 0.001.

## Construction and trajectories

Both MDPs use `repro.model.generate`, with `SeedSequence([20261126, draw])`. The scalar case uses draw 8, `shared1`, logit range zero and inverse squared score-norm normalization. The planar case uses draw 4, `shared2`, logit range two and inverse state Fisher-trace normalization. Both use zero regularization. Let M map a reward to its advantage at the reference policy. With G₀ the original Gaussian reward gradient and F the original policy Fisher matrix, both programs solve

```text
minimize    sum_i rho_i (M R)_i^2 (z_i^T F z_i)
subject to  G_R = G_0 / sqrt(G_0^T F^dagger G_0)
            h_R = 0
            H_R^T F + F H_R <= -2 (0.5) F    [matrix inequality]
            max_i abs(R_i) <= 5.
```

The target gradients are approximately 0.83564441 and (−0.26276700, −0.52775287), respectively. The native Clarabel solve uses a 200-iteration limit and `1e-10` tolerances. The costs are approximately 0.64813480 and 3.37851875. The unregularized bandit uses slopes (−2, −1, 3) and rewards (13, 0, 2). The regularized bandit uses the same slopes, regularization 0.1, and rewards proportional to (13, 0, 7046/2813), recentered at the midpoint and scaled to unit Fisher-dual gradient norm. Both start at zero.

The observation radius is 0.75 times the estimated distance to the nearest basin boundary. The scalar bandits use root and pole isolation in the exponential parameter. For the scalar MDP the boundaries are the neighboring simple score poles. In the plane the full workflow integrates the mean field on a grid with spacing 0.1 and half-width 8 in each parameter. The grid estimates the boundary at its sampled resolution.

The original constant steps are 0.001, 0.01 and 0.03. Every replicate starts at the equilibrium and takes 20,000 draws from the current discounted occupancy distribution. Replicate seeds are `77500000 + 100000*i + 1000*j + k`, in case order `bandit, shared1, shared2, regularized`, step order as listed above and zero-based replicate index k from 0 through 63. Comparative steps for ordinary and sampled natural gradients are matched to the normalized update's initial expected exact KL.

* `data/bounds/constructed_cases.json` supplies the published reward, reference parameter, radius, Jacobian, noise covariance and matched comparative step sizes.
* `data/bounds/constructed_runs.csv` retains the first exit per normalized run. The sentinel 20001 denotes no exit through the horizon. The three tail-moment columns at the smallest step suffice for the covariance panel. They summarize displacements from the equilibrium over updates 10,001–20,000. The covariance estimate subtracts the squared norm of the pooled mean from the pooled second moment. Its approximate uncertainty uses the replicate-level influence values. The residence proportions use exact binomial intervals.
* The generated files `constructed_equilibria.json`, `constructed_calibration.csv` and `constructed_summary.csv` contain the Bellman quantities, per-method initial KL values, residence counts, predicted covariance traces and empirical trace ratios used in these checks. Fresh runs also generate `constructed_runs.csv`.
