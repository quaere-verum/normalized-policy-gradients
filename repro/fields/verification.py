"""Build uncertainty intervals and verify archived policy, root and sensitivity records."""

import json
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from repro.model import CONCENTRATIONS, REGIMES, complex_basis, linear_field
from .bootstrap import StratifiedMDPBootstrap
from .diagnostics import TOLERANCES, equilibria_diagnostics, parameter_clusters
from .figure import MATPLOTLIB_STYLE, overview_figure
from .flow_math import make_case
from .gaussian import METHODS, imhof_probability
from .generation import ARCHIVE, KEY, PRIMARY, SEEDS, SHARED, gaussian_seed, paired_seed, read
from .sharing import summarize


def check(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(output, name, value):
    (output / name).write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def merged_pairs(gaussian, paired):
    shared = gaussian[gaussian.sharing.isin(SHARED)][
        KEY + ["epsilon_multiplier", "probability", "gradient_dot_field", "reversal"]
    ].rename(
        columns={
            "probability": "q_shared",
            "gradient_dot_field": "L_shared",
            "reversal": "descent_shared",
        }
    )
    frame = paired.merge(
        shared, on=KEY + ["epsilon_multiplier"], how="outer", validate="one_to_one", indicator=True
    )
    check(frame._merge.eq("both").all(), "The paired and original policy keys differ.")
    assert_allclose(
        frame.L_independent + frame.cross_state_term, frame.L_shared, rtol=5e-12, atol=2e-13
    )
    for label in ("shared", "independent"):
        check(
            (frame[f"L_{label}"].abs() > frame[f"sign_tolerance_{label}"]).all(),
            f"A {label} realized improvement is inside its sign tolerance.",
        )
        check(
            (
                frame[f"descent_{label}"]
                == (frame[f"L_{label}"] < -frame[f"sign_tolerance_{label}"])
            ).all(),
            "A recorded paired sign differs from the direct first-order sign.",
        )
    frame["delta_q"] = frame.q_shared - frame.q_independent
    frame["delta_descent"] = frame.descent_shared - frame.descent_independent
    return frame


def summaries(gaussian, paired, flows, output):
    sizes = gaussian[["seed", "states", "actions"]].drop_duplicates()
    seed_sizes = {r.seed: (r.states, r.actions) for r in sizes.itertuples()}
    check(
        seed_sizes == {s: (2 + s % 4, 3 + (s // 4) % 2) for s in SEEDS}, "Invalid MDP size strata."
    )
    bootstrap = StratifiedMDPBootstrap(seed_sizes)
    primary = flows[flows.ridge_multiplier.eq(PRIMARY)]
    sets = [(gaussian, REGIMES), (paired, SHARED), (primary, REGIMES)]
    for frame, families in sets:
        expected = {
            (s, f, c, m) for s in SEEDS for f in families for c in CONCENTRATIONS for m in METHODS
        }
        check(
            set(frame[KEY].itertuples(index=False, name=None)) == expected
            and len(frame) == len(expected),
            "Missing or repeated policy or trajectory.",
        )
    check(gaussian.epsilon_multiplier.eq(PRIMARY).all(), "Unexpected Gaussian regularization.")
    check(
        gaussian.reversal.eq(gaussian.gradient_dot_field.lt(0)).all(),
        "Invalid Gaussian realized sign.",
    )
    check(gaussian.probability.between(0, 1).all(), "Probability outside [0,1].")
    combined = merged_pairs(gaussian, paired)
    controlled = summarize(combined, bootstrap)
    rows, flow_rows = [], []
    for (family, method), group in gaussian.groupby(["sharing", "method"]):
        for metric, field in (("predicted", "probability"), ("observed", "reversal")):
            values = group.groupby("seed")[field].mean().reindex(bootstrap.seeds)
            est, lower, upper = bootstrap.interval(values)
            rows.append(
                dict(
                    sharing=family,
                    method=method,
                    epsilon_multiplier=PRIMARY,
                    metric=metric,
                    estimate=est,
                    lower=lower,
                    upper=upper,
                    policies=len(group),
                )
            )
    for (family, method), group in primary.groupby(["sharing", "method"]):
        values = group.groupby("seed").certified.mean().reindex(bootstrap.seeds)
        est, lower, upper = bootstrap.interval(values)
        flow_rows.append(
            dict(
                sharing=family,
                method=method,
                epsilon_multiplier=PRIMARY,
                estimate=est,
                lower=lower,
                upper=upper,
                trajectories=len(group),
                verified=int(group.certified.sum()),
            )
        )
    average, equilibria = pd.DataFrame(rows), pd.DataFrame(flow_rows)
    for frame, is_observed, name in (
        (average, average.metric.eq("observed"), "gaussian_summary"),
        (
            controlled,
            controlled.metric.eq("observed") & controlled.parameterization.ne("difference"),
            "paired_summary",
        ),
        (equilibria, True, "equilibrium_summary"),
    ):
        frame["all_zero_observed"] = is_observed & frame.estimate.eq(0) & frame.upper.eq(0)
        frame.loc[frame.all_zero_observed, ["lower", "upper"]] = np.nan
        frame.to_csv(output / f"{name}.csv", index=False)
    with plt.rc_context(MATPLOTLIB_STYLE):
        overview_figure(average, controlled, equilibria, output / "descent_and_equilibria.pdf")
    write_json(output, "bootstrap.json", bootstrap.specification())
    return combined, controlled


def check_probability(saved, calculated):
    assert_allclose(calculated, saved, rtol=1e-6, atol=1e-12 if saved > 1e-6 else 1e-45)


def check_spectra_and_pairs(gaussian, pairs):
    # Use archived eigenvalues for the inexpensive probability inversion. Fresh reward maps
    # are additionally built for each of the eight size strata below.
    start = perf_counter()
    for label, frame, spectrum, probability in (
        ("Gaussian spectra", gaussian, "eigenvalues", "probability"),
        ("Independent-block spectra", pairs, "spectrum_independent", "q_independent"),
    ):
        print(f"Checking {len(frame)} {label.lower()}.", flush=True)
        for index, row in enumerate(frame.itertuples(), 1):
            values = np.array(json.loads(getattr(row, spectrum)))
            if label == "Independent-block spectra" and row.method == "state_trace":
                # It is a Gram form; a negative eigenvalue at rounding scale has zero theoretical weight.
                check(
                    values.min(initial=0) >= -1e-12 * max(abs(values).max(initial=0), 1e-300),
                    "Independent state trace has a substantial negative eigenvalue.",
                )
                q = 0.0
            else:
                q = imhof_probability(values)
            check_probability(getattr(row, probability), q)
            if index % 600 == 0:
                print(
                    f"{label}: {index}/{len(frame)}, {perf_counter()-start:.1f}s elapsed.",
                    flush=True,
                )
    print(
        "Checking fresh Bellman maps and shared/independent identities in all eight size strata.",
        flush=True,
    )
    indexed_gaussian = gaussian.set_index(KEY)
    indexed_pairs = pairs.set_index(KEY)
    for seed in range(24, 32):
        for row in gaussian_seed(seed):
            key = tuple(row[k] for k in KEY)
            saved = indexed_gaussian.loc[key]
            check_probability(saved.probability, row["probability"])
            assert_allclose(
                saved.gradient_dot_field, row["gradient_dot_field"], rtol=5e-12, atol=2e-13
            )
            spectrum = np.array(json.loads(saved.eigenvalues))
            computed = np.array(json.loads(row["eigenvalues"]))
            # Compare after padding structural zeros to the reward dimension.
            n = int(saved.states * saved.actions)
            assert_allclose(
                np.sort(np.pad(spectrum, (0, n - len(spectrum)))),
                np.sort(np.pad(computed, (0, n - len(computed)))),
                atol=1e-12 * max(abs(spectrum).max(initial=0), 1e-300),
                rtol=1e-10,
            )
        for row in paired_seed(seed):
            saved = indexed_pairs.loc[tuple(row[k] for k in KEY)]
            for label in ("shared", "independent"):
                check_probability(saved[f"q_{label}"], row[f"q_{label}"])
                assert_allclose(saved[f"L_{label}"], row[f"L_{label}"], rtol=5e-12, atol=2e-13)
            assert_allclose(saved.cross_state_term, row["cross_state_term"], rtol=5e-12, atol=2e-13)


def verify_roots(flows):
    start = perf_counter()
    flagged = flows[flows.certified.eq(1)]
    good = (
        flagged.candidate.eq(1)
        & flagged.root_residual.lt(1e-12)
        & flagged.bellman_residual.lt(1e-12)
        & flagged.root_min_prob.gt(1e-6)
        & flagged.fisher_gradient.gt(1e-3)
        & flagged.spectral_abscissa.lt(-1e-6)
        & flagged.jacobian_error.le(1e-7)
    )
    check(
        good.all() and flagged.loc[flagged.termination.eq("horizon"), "extension_pass"].eq(1).all(),
        "A saved equilibrium fails a certificate or continuation condition.",
    )
    primary = flagged[flagged.ridge_multiplier.eq(PRIMARY)]
    print(f"Reevaluating the Bellman Jacobians at {len(primary)} primary roots.", flush=True)
    for index, row in enumerate(primary.itertuples(), 1):
        case = make_case(row.seed, row.sharing, row.concentration)
        theta = case.basis.T @ np.array(json.loads(row.theta_star))
        kind = "sample" if row.method == "sample_score" else "state"
        problem = case.reduced
        field = linear_field(problem, theta, kind, row.epsilon)
        reward = problem.reward.ravel()
        h = field.h @ reward
        jacobian = field.H @ reward
        independent = complex_basis(problem, theta, kind, row.epsilon) @ reward
        assert_allclose(jacobian, independent, rtol=2e-9, atol=1e-7)
        assert_allclose(
            np.linalg.eigvals(jacobian).real.max(), row.spectral_abscissa, rtol=2e-7, atol=1e-8
        )
        assert_allclose(field.e.p.min(), row.root_min_prob, rtol=1e-8, atol=1e-14)
        # theta_star is archived at 40 significant digits and rounded here to binary64.
        tolerance = 1e-10 + 128 * np.finfo(float).eps * (1 + np.linalg.norm(jacobian)) * (
            1 + np.linalg.norm(theta)
        )
        check(
            np.linalg.norm(h) <= tolerance,
            f"Root field residual {np.linalg.norm(h):g} at seed {row.seed}.",
        )
        if index % 200 == 0 or index == len(primary):
            print(
                f"Bellman root Jacobians: {index}/{len(primary)}, {perf_counter()-start:.1f}s.",
                flush=True,
            )


def results(directory, output, verify=True):
    gaussian, paired, flows = [read(stage, directory) for stage in ("gaussian", "paired", "flows")]
    print("Reconstructing Figure 2 from complete MDP clusters.", flush=True)
    pairs, controlled = summaries(gaussian, paired, flows, output)
    if verify:
        check_spectra_and_pairs(gaussian, pairs)
        verify_roots(flows)
    diagnostics = equilibria_diagnostics(flows, progress=lambda message: print(message, flush=True))
    primary = diagnostics["primary"]
    expected = json.loads((ARCHIVE / "clustering.json").read_text(encoding="utf-8"))
    check(
        json.dumps(primary["clusters"], sort_keys=True)
        == json.dumps(expected["primary"], sort_keys=True),
        "Primary location-cluster counts changed.",
    )
    for multiplier, group in diagnostics["regularization"].items():
        check(
            json.dumps(group["clusters"], sort_keys=True)
            == json.dumps(expected["positive_regularization"][multiplier], sort_keys=True),
            f"Regularization location-cluster counts changed for {multiplier}.",
        )
    # Persist all memberships including singletons, at every archived positive regularization.
    groups = {
        "1e-03": diagnostics["policies"]["primary"],
        **diagnostics["policies"]["nonprimary_positive_regularization"],
    }
    memberships = {
        k: {
            f"{tol:.0e}": [
                [r["policy_id"] for r in group] for group in parameter_clusters(rows, tol)
            ]
            for tol in TOLERANCES
        }
        for k, rows in groups.items()
    }
    archived_groups = pd.read_csv(ARCHIVE / "cluster_groups.csv", dtype={"concentrations": str})
    expected_groups = {
        (
            f"{r.ridge_multiplier:.0e}",
            f"{r.tolerance:.0e}",
            tuple(
                sorted(f"{r.seed}:{r.sharing}:{r.method}:{c}" for c in r.concentrations.split(","))
            ),
        )
        for r in archived_groups.itertuples()
    }
    found_groups = {
        (key, tol, tuple(sorted(group)))
        for key, tolerances in memberships.items()
        for tol, clusters in tolerances.items()
        for group in clusters
        if len(group) > 1
    }
    check(found_groups == expected_groups, "Cluster memberships differ from the reference data.")
    write_json(output, "cluster_memberships.json", memberships)
    write_json(output, "equilibrium_diagnostics.json", diagnostics)
    unregularized = flows[flows.ridge_multiplier.eq(0)]
    expected_zero_keys = {
        (s, f, c, m) for s in SEEDS for f in SHARED for c in CONCENTRATIONS for m in METHODS
    }
    check(
        len(unregularized) == len(expected_zero_keys)
        and set(unregularized[KEY].itertuples(index=False, name=None)) == expected_zero_keys,
        "Incomplete unregularized trajectory grid.",
    )
    cutoff = int(unregularized.termination.eq("denominator_singularity").sum())
    check(
        (int(unregularized.certified.sum()), cutoff) == (465, 1232), "Unregularized counts changed."
    )
    rare = gaussian.query("sharing == 'tabular' and method == 'sample_score'")
    expected_counts = primary["verified_counts"]["by_family"]
    check(
        expected_counts == {"tabular": 0, "mixed": 0, "shared1": 617, "shared2": 111},
        "Verified trajectories by policy family changed.",
    )
    mixed = gaussian.query("sharing == 'mixed'").groupby("method").probability.mean()
    assert_allclose(
        mixed.loc[["sample_score", "state_trace"]], [0.0838849302, 0.0842598788], atol=5e-10, rtol=0
    )
    check(len(rare) == 600 and rare.reversal.sum() == 0, "Unexpected tabular score count.")
    assert_allclose(rare.probability.mean(), 3.1382675037055336e-6, rtol=1e-8, atol=0)
    tabular_trace = gaussian.query("sharing == 'tabular' and method == 'state_trace'")
    check(tabular_trace.probability.eq(0).all(), "Tabular state-trace sign law changed.")
    gradient = primary["effect_sizes"]["overall"]["fisher_dual_norm"]
    assert_allclose(
        [gradient[k] for k in ("q25", "median", "q75")], [0.0613, 0.148, 0.302], rtol=0.004, atol=0
    )
    ratios = primary["score_ratio"]["trajectories"]
    assert_allclose(
        [ratios["median"], ratios["below_one"]["fraction"], ratios["below_point_one"]["fraction"]],
        [0.0528, 0.738, 0.569],
        rtol=0.002,
        atol=0,
    )
    contrasts = controlled.query(
        "parameterization == 'difference' and metric == 'predicted' and method == 'sample_score'"
    ).set_index("sharing")
    assert_allclose(
        contrasts.loc[["shared1", "shared2"], ["estimate", "lower", "upper"]],
        [[0.198, 0.190, 0.206], [0.179, 0.169, 0.189]],
        atol=0.00051,
        rtol=0,
    )
    report = dict(
        primary_roots=primary["verified_trajectories"],
        affected_mdps=primary["affected_mdps"],
        gradient_above_0_01=primary["above_gradient_threshold"],
        fisher_dual_norm=gradient,
        regularized_counts={
            key: v["verified_trajectories"] for key, v in diagnostics["regularization"].items()
        },
        zero_ridge_verified=int(unregularized.certified.sum()),
        zero_ridge_cutoffs=cutoff,
        score_ratio_median=ratios["median"],
        tabular_score_predicted=float(rare.probability.mean()),
        tabular_score_observed=int(rare.reversal.sum()),
        tabular_score_expected_events=float(rare.probability.sum()),
    )
    write_json(output, "fields_results.json", report)
    print(json.dumps(report), flush=True)
