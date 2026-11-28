"""Reevaluate saved equilibrium parameters and summarize trajectory and position counts."""

from collections import Counter, defaultdict
from functools import cache
import json
from time import perf_counter

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from repro.model import CONCENTRATIONS, REGIMES, Evaluation, generate


METHODS = ("sample_score", "state_trace")
TOLERANCES = (1e-3, 1e-4, 1e-5)
MULTIPLIERS = (1e-4, 1e-3, 1e-2)
SEEDS = set(range(24, 224))
GROUP = ("seed", "sharing", "method")
IDENTITY = (*GROUP, "concentration")
GRADIENT_THRESHOLD = 1e-2


def parameter_clusters(rows, tolerance, *, fixed_epsilon=False):
    """Single-linkage clusters in one MDP, feature family and rule at a time."""
    by_group = defaultdict(list)
    keys = (*GROUP, "epsilon") if fixed_epsilon else GROUP
    for row in rows:
        by_group[tuple(row[key] for key in keys)].append(row)

    result = []
    for group in by_group.values():
        if len(group) == 1:
            result.append(group)
            continue
        coordinates = np.array([row["theta_reduced"] for row in group])
        labels = fcluster(
            linkage(coordinates, method="single", metric="euclidean"),
            t=tolerance,
            criterion="distance",
        )
        clusters = defaultdict(list)
        for label, row in zip(labels, group):
            clusters[label].append(row)
        result.extend(clusters.values())
    return result


def read_verified_rows(frame):
    primary = frame[frame.ridge_multiplier.eq(1e-3)]
    sweep = frame[frame.sharing.isin(("shared1", "shared2"))]
    shared_families = ("shared1", "shared2")
    positive = sweep[sweep.seed.isin(SEEDS) & sweep.ridge_multiplier.isin(MULTIPLIERS)]

    def check_grid(frame, families, multiplier):
        expected = {
            (seed, family, method, concentration)
            for seed in SEEDS
            for family in families
            for method in METHODS
            for concentration in CONCENTRATIONS
        }
        observed = set(frame[list(IDENTITY)].itertuples(index=False, name=None))
        if (
            observed != expected
            or len(frame) != len(expected)
            or not frame.ridge_multiplier.eq(multiplier).all()
            or not frame.certified.isin((0, 1)).all()
        ):
            raise ValueError(
                f"Incomplete or inconsistent flow archive at multiplier {multiplier:g}."
            )

    check_grid(primary, REGIMES, 1e-3)
    for multiplier in MULTIPLIERS:
        check_grid(positive[positive.ridge_multiplier.eq(multiplier)], shared_families, multiplier)
    primary = primary[primary.certified.eq(1)].sort_values(list(IDENTITY))
    positive = positive[positive.certified.eq(1)].sort_values(["ridge_multiplier", *IDENTITY])
    return primary, positive


def make_reconstructor():
    """Cache each fixed reward and recover the flow's common coordinate basis."""

    @cache
    def geometry(seed, sharing):
        problem, unit, _ = generate(seed, sharing)
        contrasts = (problem.features - problem.features[:, :1]).reshape(-1, len(unit))
        _, singular, vt = np.linalg.svd(contrasts, full_matrices=False)
        basis = vt[singular > singular[0] * 1e-13].T
        if basis.shape[0] == basis.shape[1]:
            basis = np.eye(len(unit))
        return problem, unit, basis

    @cache
    def initial_trace(seed, sharing, concentration):
        problem, unit, _ = geometry(seed, sharing)
        return float(Evaluation(problem, unit * concentration).f.trace())

    def reconstruct(row, *, evaluate):
        problem, _, basis = geometry(row.seed, row.sharing)
        trace = initial_trace(row.seed, row.sharing, row.concentration)
        theta = np.asarray(json.loads(row.theta_star), dtype=float)
        if (
            basis.shape[1] != row.id_rank
            or theta.shape != (basis.shape[0],)
            or not np.isfinite(theta).all()
        ):
            raise ValueError(f"Invalid reduced coordinates for seed {row.seed} and {row.sharing}.")
        if not np.isclose(row.epsilon, row.ridge_multiplier * trace, atol=1e-15, rtol=1e-12):
            raise ValueError(
                f"Unexpected fixed regularization for seed {row.seed} and {row.sharing}."
            )
        record = {
            "policy_id": f"{row.seed}:{row.sharing}:{row.method}:{row.concentration:g}",
            "seed": row.seed,
            "sharing": row.sharing,
            "method": row.method,
            "concentration": row.concentration,
            "ridge_multiplier": row.ridge_multiplier,
            "epsilon": row.epsilon,
            "initial_fisher_trace": trace,
            "theta_star_archived": row.theta_star,
            "theta_reduced": (basis.T @ theta).tolist(),
            "basis": basis.tolist(),
        }
        if evaluate:
            e = Evaluation(problem, theta)
            gradient = float(np.sqrt(e.grad @ e.natural))
            support = e.w > 0
            weights = np.sqrt(e.w[support])
            weighted_advantage = weights * e.adv.ravel()[support]
            scores = e.score.reshape(len(e.w), -1)[support]
            weighted_scores = weights[:, None] * scores
            coefficients = np.linalg.lstsq(weighted_scores, weighted_advantage, rcond=None)[0]
            projection_norm = float(np.linalg.norm(weighted_scores @ coefficients))
            advantage_rms = float(np.linalg.norm(weighted_advantage))
            if (
                not np.isclose(gradient, row.fisher_gradient, atol=1e-12, rtol=5e-10)
                or not np.isclose(gradient, projection_norm, atol=1e-12, rtol=5e-10)
                or gradient > advantage_rms + 1e-12
                or advantage_rms <= 0
            ):
                raise ValueError(f"Gradient or advantage check failed for {record['policy_id']}.")
            record.update(
                fisher_dual_norm=gradient,
                archived_fisher_dual_norm=row.fisher_gradient,
                projection_norm=projection_norm,
                advantage_rms=advantage_rms,
                gradient_over_advantage_rms=gradient / advantage_rms,
            )
            if row.method == "sample_score":
                record["min_score_sq_over_epsilon"] = float(
                    np.min(np.sum(scores**2, axis=1)) / row.epsilon
                )
        return record

    return reconstruct


def quantiles(values):
    if len(values) == 0:
        return dict(count=0, q25=None, median=None, q75=None)
    q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
    return dict(count=len(values), q25=float(q25), median=float(median), q75=float(q75))


def breakdown(rows, summarize):
    """Keep the overall, marginal and joint family/rule summaries consistent."""
    return dict(
        overall=summarize(rows),
        by_family={
            family: summarize([r for r in rows if r["sharing"] == family]) for family in REGIMES
        },
        by_rule={
            method: summarize([r for r in rows if r["method"] == method]) for method in METHODS
        },
        by_family_and_rule={
            family: {
                method: summarize(
                    [r for r in rows if r["sharing"] == family and r["method"] == method]
                )
                for method in METHODS
            }
            for family in REGIMES
        },
    )


def describe_positions(rows, tolerance):
    clusters = parameter_clusters(rows, tolerance)
    groups = breakdown([group[0] for group in clusters], len)
    groups["distinct_positions"] = groups.pop("overall")
    groups["with_varying_epsilon"] = sum(len({r["epsilon"] for r in g}) > 1 for g in clusters)
    groups["positions_if_epsilon_must_match"] = len(
        parameter_clusters(rows, tolerance, fixed_epsilon=True)
    )
    groups["multiplicity_counts"] = dict(sorted(Counter(map(len, clusters)).items()))
    return groups, clusters


def threshold_fraction(values, bound):
    count = int(np.count_nonzero(np.asarray(values) < bound))
    return dict(count=count, fraction=count / len(values))


def score_ratio_summary(values):
    return dict(
        **quantiles(values),
        below_one=threshold_fraction(values, 1.0),
        below_point_one=threshold_fraction(values, 0.1),
    )


def summarize_cluster_score_ratios(clusters):
    ratios = []
    for group in clusters:
        if group[0]["method"] != "sample_score":
            continue
        values = [r["min_score_sq_over_epsilon"] for r in group]
        ratios.append(
            dict(
                policy_ids=[r["policy_id"] for r in group],
                member_min=min(values),
                member_median=float(np.median(values)),
                member_max=max(values),
            )
        )
    result = score_ratio_summary([r["member_median"] for r in ratios])
    for suffix, bound in (("one", 1.0), ("point_one", 0.1)):
        result[f"any_member_below_{suffix}"] = threshold_fraction(
            [r["member_min"] for r in ratios], bound
        )
        result[f"all_members_below_{suffix}"] = threshold_fraction(
            [r["member_max"] for r in ratios], bound
        )
    return dict(**result, positions=ratios)


def equilibria_diagnostics(frame, *, progress=print):
    """Produce JSON-ready statistics from existing ordinary-reward flow archives."""
    start = perf_counter()
    primary, positive = read_verified_rows(frame)
    if progress is not None:
        progress(
            f"Validated the saved primary and sensitivity flow grids in "
            f"{perf_counter() - start:.2f}s."
        )

    evaluate = make_reconstructor()
    rows = []
    for i, point in enumerate(primary.itertuples(index=False), 1):
        rows.append(evaluate(point, evaluate=True))
        if progress is not None and (i % 200 == 0 or i == len(primary)):
            progress(
                f"Bellman evaluations at saved equilibria: {i}/{len(primary)} "
                f"({perf_counter() - start:.2f}s)."
            )

    affected = len({r["seed"] for r in rows})
    above_threshold = [r["fisher_dual_norm"] > GRADIENT_THRESHOLD for r in rows]
    above = sum(above_threshold)
    score_ratios = [r["min_score_sq_over_epsilon"] for r in rows if r["method"] == "sample_score"]
    if (len(rows), affected, above, len(score_ratios)) != (728, 179, 710, 492):
        raise ValueError("Primary counts differ from the verified flow record.")
    if not np.array_equal(above_threshold, primary.certified_1e2.to_numpy()):
        raise ValueError("The saved gradient threshold count disagrees with the reevaluation.")

    def effect_sizes(group):
        return {
            field: quantiles([r[field] for r in group])
            for field in ("fisher_dual_norm", "gradient_over_advantage_rms")
        }

    cluster_summaries, score_clusters = {}, {}
    for tolerance in TOLERANCES:
        key = f"{tolerance:.0e}"
        cluster_summaries[key], clusters = describe_positions(rows, tolerance)
        score_clusters[key] = summarize_cluster_score_ratios(clusters)
    summary = dict(
        total_mdps=len(SEEDS),
        affected_mdps=affected,
        total_trajectories=len(SEEDS) * len(REGIMES) * len(METHODS) * len(CONCENTRATIONS),
        verified_trajectories=len(rows),
        gradient_threshold=GRADIENT_THRESHOLD,
        above_gradient_threshold=above,
        verified_counts=breakdown(rows, len),
        effect_sizes=breakdown(rows, effect_sizes),
        clusters=cluster_summaries,
        score_ratio=dict(trajectories=score_ratio_summary(score_ratios), by_cluster=score_clusters),
    )

    regularization = {}
    sweep_positions = {}
    for multiplier, expected in zip(MULTIPLIERS, (774, 728, 675)):
        key = f"{multiplier:.0e}"
        group = (
            rows
            if multiplier == 1e-3
            else [
                evaluate(r, evaluate=False)
                for r in positive[positive.ridge_multiplier.eq(multiplier)].itertuples(index=False)
            ]
        )
        if len(group) != expected:
            raise ValueError(f"Unexpected verified trajectory count at {key}.")
        regularization[key] = dict(
            total_trajectories=len(SEEDS) * 2 * len(METHODS) * len(CONCENTRATIONS),
            verified_trajectories=len(group),
            verified_counts=breakdown(group, len),
            clusters={f"{tol:.0e}": describe_positions(group, tol)[0] for tol in TOLERANCES},
        )
        if multiplier != 1e-3:
            sweep_positions[key] = group
        if progress is not None:
            progress(
                f"Positions at relative regularization {key}: {len(group)} verified trajectories "
                f"({perf_counter() - start:.2f}s)."
            )

    return {
        "primary": summary,
        "regularization": regularization,
        "verification": {
            "primary_source": "flows.csv.gz at primary regularization",
            "regularization_source": "flows.csv.gz, shared features",
            "max_fisher_dual_norm_error": max(
                abs(r["fisher_dual_norm"] - r["archived_fisher_dual_norm"]) for r in rows
            ),
            "max_score_projection_norm_error": max(
                abs(r["fisher_dual_norm"] - r["projection_norm"]) for r in rows
            ),
            "cluster_method": (
                "Connected components of the graph with Euclidean distance at most the "
                "specified tolerance, within seed, family and rule. Reduced coordinates use "
                "the orthonormal within-state contrast basis of the flow implementation."
            ),
            "clustering_scope": (
                "Counts pool parameter positions by family and rule. Since epsilon is fixed "
                "at a multiple of the initial Fisher trace, different starts may define "
                "different vector fields. Fixed-epsilon counts use exact equality of the "
                "saved epsilon within the group."
            ),
            "cluster_score_ratio": (
                "Median member ratio per position cluster. Threshold summaries using any or "
                "all members show sensitivity to start-dependent epsilon."
            ),
        },
        "policies": {"primary": rows, "nonprimary_positive_regularization": sweep_positions},
    }
