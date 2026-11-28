# Gaussian rewards and mean-field equilibria

Run the commands below from the repository root. They use the finite-MDP definitions in `repro.model`. The output directory receives numerical tables, diagnostics and the three-panel `descent_and_equilibria.pdf` (Figure 2).

```bash
python -m repro.fields verify --output build/fields-verification
python -m repro.fields smoke --output build/fields-smoke
python -m repro.fields full --output build/fields-full
```

**Verification** reconstructs the stratified intervals and Figure 2 from the saved records. It checks 4,800 Gaussian quadratic-form probabilities and 2,400 independent-block spectra, the realized paired first-order signs and cross-state terms, and freshly computed reward maps in all eight MDP size strata (seeds 24â€“31). It independently evaluates the Bellman field, Fisher-dual gradient, action probabilities, analytical Jacobian, complex-step Jacobian and spectral abscissa at all 728 primary equilibrium positions. The 50-digit primal and adjoint residuals and forward-continuation flags are checked against their saved acceptance thresholds. The verification command also reconstructs all positive-regularization location clusters and checks their memberships against the archive.

**Smoke** regenerates the 48 Gaussian, 24 paired and 120 trajectory/regularization records for MDPs 24 and 220 using the numerical solvers. It additionally integrates a two-dimensional trajectory for MDP 144 that reaches the time limit, refines its root at 50-digit precision and confirms forward continuation. Generated quantities and classifications are compared with the archived records.

**Full** regenerates the three compressed data tables from seeds 24â€“223, then verifies and summarizes those generated records. To run individual stages, use the same output directory for each command.

```bash
python -m repro.fields gaussian --output build/fields-full
python -m repro.fields paired --output build/fields-full
python -m repro.fields flows --output build/fields-full
python -m repro.fields summarize --input build/fields-full --output build/fields-summary
```

The commands report stage progress, elapsed time and estimated remaining time. The archive check takes about half a minute on the reference CPU. Budget several minutes on a single CPU core for the complete field experiment, depending on hardware and the numerical environment. The first integration compiles the Numba Bellman evaluator. The numerical release checks exercised verification and the reduced solver run. The complete flow ensemble was not reintegrated for the release.

## Study design

For MDP index `i`, the generator uses NumPy's default random generator with `SeedSequence([20261126, i])`. The state count is `2 + i % 4`, action count is `3 + (i // 4) % 2`, and the discount is 0.9. Transition rows and the initial distribution are independently Dirichlet with symmetric parameters 0.55 and 1.5. Every comparison in an MDP uses the same independent standard normal immediate rewards. The model generator constructs the state scales, shared normal features, tabular blocks and coupled parameter starts in their original draw order. Initial maximum within-state logit ranges are 0, 2 and 8.

At each reference policy the gradient and normalized update are linear maps of the reward vector. Their symmetrized product gives the spectrum of the Gaussian first-order improvement. A thin singular-value decomposition compresses the reward form to the joint row space. The rank tolerance is `max(S*A,2*p)` times machine precision times the leading singular or eigenvalue scale. A scalar policy uses the angle between the maps. Higher-dimensional cases use Imhof inversion with log-frequency quadrature (absolute and relative error targets of `3e-13`), switching to a shifted contour below `1e-6`. The independent-block state-trace case has a positive semidefinite form by construction. In the paired calculation the shared and independent blocks have identical state-conditional geometry, reference probabilities, occupancies and advantages. Direct Bellman evaluations and the off-diagonal cross-state terms check the realized first-order improvement.

For each trajectory the ridge is fixed at a multiple of the Fisher trace at its own initialization. The primary multiplier is `0.001`. The shared families also use `0`, `0.0001` and `0.01`. The trajectories use orthonormal within-state feature-contrast coordinates. LSODA integrates to time 2,000 (relative tolerance `1e-9`, absolute tolerance `1e-11`) or the first stop: drift norm below `1e-9`, minimum probability below `1e-10`, or displacement 50. Unregularized integrations also stop at a minimum relevant score norm or state Fisher trace of `1e-4`.

Interior candidate endpoints with drift norm below `1e-4` and minimum probability at least `1e-6` undergo damped Newton refinement. Acceptance requires both primal and adjoint mean-field residuals below `1e-12` at 50 digits, minimum probability above `1e-6`, Fisher-dual gradient norm above `1e-3`, spectral abscissa below `-1e-6`, and maximum analytical vs. complex-step Jacobian discrepancy at most `1e-7`. Candidates from time-limited integrations must also pass a continuation towards the same root. Binary64 verification rounds the archived 40-significant-digit coordinates and scales the drift tolerance by the Jacobian and coordinate magnitude. Numerical equilibrium classifications depend on these tolerances.

## Archived records and output

The release contains the following inputs in `data/fields/`.

| File | Contents |
| --- | --- |
| `gaussian.csv.gz` | One record per reference policy and normalization rule, including realized gradientâ€“drift product, strict sign indicator, Gaussian probability and nonzero reward-form spectrum. |
| `paired.csv.gz` | Independent-block probabilities, eigenvalues, realized first-order improvements, scale-aware sign tolerances and cross-state terms. Shared values are joined from the Gaussian table by seed, family, concentration and rule. |
| `flows.csv.gz` | The 4,800 primary trajectories and 7,200 additional shared-family sensitivity records. Keys include the fixed ridge multiplier. Root coordinates, acceptance diagnostics, stopping reason and continuation checks are stored with each candidate where applicable. |
| `clustering.json` | Archived group counts and multiplicities by tolerance, family, rule and positive regularization, including counts when the exact absolute ridge must also match. |
| `cluster_groups.csv` | Memberships of all 267 multi-member location groups over the three tolerances and three positive regularization settings. Every other verified trajectory forms a singleton at that tolerance and setting. |

The labels `sample_score` and `state_trace` denote inverse squared score norm and inverse state Fisher trace. `shared1` and `shared2` denote one and two shared features. `tabular` has independent one-hot stateâ€“action blocks. `mixed` combines the two shared features with a half-scale tabular block. The field `certified` records the numerical acceptance criteria above. The two residual columns `root_residual` and `bellman_residual` evaluate the same drift by primal and adjoint Bellman solves.

The three panels use 10,000 MDP-cluster resamples stratified by the eight state/action-count combinations, with bootstrap seed 2026112804. Each resample preserves every policy and paired alternative within an MDP. For an all-zero observed cell the figure plots the open point, and the exported lower and upper interval fields are empty. The tabular state-trace probability is zero by the state-block decomposition. The tabular score probability averages approximately `3.1383e-6`; its expected event count is `0.001883` over 600 policies, with zero observed.

The output includes the complete bootstrap specification, panel summaries, all reconstructed positive-regularization cluster memberships (including singletons), and per-root equilibrium and score diagnostics. Clustering uses connected components with Euclidean distance at most `1e-3`, `1e-4` or `1e-5` within MDP, family and rule. Different starts can give different absolute ridges, so a shared parameter location may represent several vector fields. The archive also reports how many clusters span different absolute ridges.
