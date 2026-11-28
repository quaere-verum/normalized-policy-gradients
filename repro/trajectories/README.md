# Stochastic trajectories at Gaussian-reward equilibria

This component reproduces Table 1 and the case-level residence and initial KL statistics in Section 5.4. Each of 16 equilibria contributes 32 replicates to each combination of schedule and initialization. Each replicate follows three methods for 20,000 updates. The [per-case results](../../data/trajectories/case_results.csv) give the 64 settings.

From the repository root, with the project dependencies installed, run

~~~sh
python -m repro.trajectories verify --output results/trajectories
python -m repro.trajectories smoke --output results/trajectories-smoke
python -m repro.trajectories full --output results/trajectories-full --flows results/fields/flows.csv.gz --workers 4
~~~

`verify` selects the cases again from the fitted fields. It uses the archived radii and directions and recomputes the exact Bellman quantities, Jacobians, local noise covariances, step sizes and initial KL divergences. It independently evaluates the normalized discounted return at all 6,144 archived terminal parameters. It combines the first-exit records, reconstructed terminal distances and paired returns into the table. It checks the reported counts, medians, contrasts, standard errors, scaled deficits and KL range. The archived first-exit times are inputs to this verification.

`smoke` estimates the basin boundary and runs the sampler anew. By default it uses two selected equilibria, one scalar and one planar, two replicates and 64 updates per trajectory. For each method, schedule and start, it also checks the first replicate against direct Bellman enumeration using the same uniforms. Pass `--flows` with a smaller regenerated fields file to exercise the available fitted roots.

`full` estimates every radius and generates the complete 122,880,000-update experiment. Omit `--flows` to use the bundled fitted fields. With the original environment and five CPU workers the archived stochastic stage took about two minutes. Hardware, numerical libraries and Numba compilation affect runtime. Each worker reports progress after fitting a radius and after each of the four simulation settings.

## Outputs

- `table1.tex` contains a tabular environment with column headers. It uses the LaTeX `booktabs` package. `table1.csv` gives unrounded values.
- `case_results.csv` gives one row per equilibrium, start and schedule. It includes all three initial expected KL values and learning rates, the target fluctuation scale, radius, no-exit and terminal residence counts, the median terminal distance among survivors, and the two paired return contrasts in raw and reward-span units.
- `diagnostics.json` gives the pooled range and median initial KL, the largest within-case matching discrepancy and the 16 constant-step, equilibrium-start residence counts.
- `smoke` and `full` also write `calibrations.json` and `runs.csv.gz` for their simulated cases. The corresponding original inputs are in [data/trajectories](../../data/trajectories/).

## Experimental definitions

Selection uses the 200 MDPs with indices 24 through 223, the two shared-feature families, both normalization rules and relative regularization $10^{-3}$. For each family and rule, sort the verified trajectories by the Jacobian spectral abscissa, breaking ties by seed and reference logit range. Choose ranks nearest the four quartile midpoints, preferring distinct MDPs. The implementation processes the cells with fewest distinct MDPs first and selects 16 distinct MDPs.

The observation radius $r$ is 0.75 times the nearest estimated basin-boundary distance. The scalar estimator uses interval arithmetic to isolate separating roots. The planar estimator follows deterministic flows along 24 equiangular rays and refines the boundary along each ray. `radius_source` records the estimator. In the 16 selected cases all estimates came from separating scalar roots or planar boundary brackets. The two starts are the equilibrium and a displacement of $r/2$ along the nearest estimated boundary direction.

Let $H$ be the Jacobian at the equilibrium and $\Xi$ the covariance of the normalized update atom under its discounted occupancy law. For a proposed step size, solve the discrete Lyapunov equation with transition $I+\eta H$ and noise covariance $\eta^2\Xi$. Set $\sqrt{\operatorname{tr}\Sigma_\eta}/r=0.10$ for the constant step and 0.15 for the initial diminishing step. The diminishing schedule multiplies all three initial step sizes by $(1+t/500)^{-0.75}$, starting at $t=0$. At each start the ordinary and sampled natural policy gradients match the normalized method's initial expected, occupancy-weighted exact KL. The sampled natural gradient uses a relative cutoff of $10^{-12}$ for the Fisher pseudoinverse.

At every step the sampler solves the finite discounted MDP under each method's current policy, draws a state and action from that policy's discounted occupancy and applies its exact-advantage update. A replicate shares uniform variates across the three methods. NumPy's default PCG64 generator receives a separate `SeedSequence` with entries

~~~text
38172416, MDP index, parameter dimension, rule index, reference logit range,
constant-schedule indicator, equilibrium-start indicator, replicate index
~~~

The rule index is zero for score-norm scaling and one for state-trace scaling. Replicate indices start at zero. Observation-ball exits use Euclidean distance in parameter coordinates. The simulation continues after an exit, allowing a trajectory to return. A first-exit value of $T+1$ indicates residence throughout the horizon.

The table pools terminal-distance medians over normalized runs that never exited. Return comparisons include every trajectory. Subtract the baseline return from the normalized return in the same replicate, then average over the 16 equally weighted cases. The reported standard error is the sample standard deviation of the 16 case means divided by four. Scaled contrasts divide each pair by its MDP's one-step reward span before averaging. The 16 cases were selected for this local comparison.
