"""Paired, fixed-policy comparison for independent and shared parameter blocks."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from .gaussian import gradient_advantage_maps, imhof_probability, reduced_spectrum
from repro.model import Evaluation, generate


EPS = np.finfo(float).eps
CHECK_RTOL, CHECK_ATOL = 5e-12, 2e-13


@dataclass
class Reference:
    evaluation: Evaluation
    advantage_map: np.ndarray

    @property
    def features(self):
        return self.evaluation.problem.features[..., :-1]

    @property
    def score(self):
        return self.evaluation.score[..., :-1]

    @property
    def probability(self):
        return self.evaluation.p

    @property
    def occupancy(self):
        return self.evaluation.w.reshape(self.probability.shape)

    @property
    def advantage(self):
        return self.evaluation.adv

    @property
    def reward(self):
        return self.evaluation.problem.reward.ravel()

    @property
    def score_squared(self):
        return np.sum(self.score**2, axis=-1)

    @property
    def state_trace(self):
        return np.einsum("sa,sa->s", self.probability, self.score_squared)

    @property
    def fisher_trace(self):
        return float(self.evaluation.f[:-1, :-1].trace())

    def scales(self, method, multiplier):
        base = self.score_squared if method == "sample_score" else self.state_trace[:, None]
        denominator = base + multiplier * self.fisher_trace
        if np.any(denominator <= 0):
            raise ArithmeticError("Nonpositive normalization denominator")
        return np.broadcast_to(1 / denominator, self.probability.shape)

    def map(self, scale=1):
        return np.einsum("sa,sap,san->pn", self.occupancy * scale, self.score, self.advantage_map)

    def direct_improvement(self, reward, scale):
        evaluation = self.evaluation
        if not np.array_equal(reward, self.reward):
            problem = replace(evaluation.problem, reward=reward.reshape(self.probability.shape))
            evaluation = Evaluation(problem, evaluation.theta)
        weighted = (evaluation.w.reshape(self.probability.shape) * evaluation.adv)[
            ..., None
        ] * self.score
        return weighted.sum(axis=(0, 1)) @ (weighted * scale[..., None]).sum(axis=(0, 1))


def affine_reference(problem, features, offset):
    # Evaluation accepts linear logits. A fixed affine column has coefficient one
    # and is excluded from the trainable score and Fisher geometry above.
    augmented = replace(problem, features=np.concatenate((features, offset[..., None]), axis=-1))
    evaluation = Evaluation(augmented, np.r_[np.zeros(features.shape[-1]), 1.0])
    _, advantage = gradient_advantage_maps(evaluation)
    return Reference(evaluation, advantage.reshape(*evaluation.p.shape, -1))


@dataclass
class Pair:
    shared: Reference
    independent: Reference


def make_pair(seed, family, concentration):
    problem, theta, _ = generate(seed, family)
    features = problem.features
    states, actions, dim = features.shape
    blocks = np.einsum("st,sap->satp", np.eye(states), features).reshape(
        states, actions, states * dim
    )
    offset = features @ (theta * concentration)
    return Pair(
        affine_reference(problem, features, offset), affine_reference(problem, blocks, offset)
    )


@dataclass
class Probability:
    probability: float
    inversion: float
    eigenvalues: np.ndarray
    method: str
    spectrum_tolerance: float
    largest_discarded: float


def quadratic_probability(u, v, *, known_psd=False):
    cross = u.T @ v
    dense = np.linalg.eigvalsh((cross + cross.T) * 0.5)
    scale = np.linalg.norm(u, 2) * np.linalg.norm(v, 2)
    tolerance = EPS * max(cross.shape[0], 2 * u.shape[0]) * scale
    eigenvalues = reduced_spectrum(u, v)
    discarded = np.abs(dense)[np.abs(dense) <= tolerance]
    largest_discarded = float(discarded.max(initial=0))
    if known_psd and dense.min() < -8 * tolerance:
        raise ArithmeticError(
            "Independent state weighting produced a negative mode beyond round-off"
        )
    if u.shape[0] == 1 and scale > 0:
        # Stable eigenvalues of the symmetrized scalar outer product, including
        # angles for which direct eigensolvers lose the small signed eigenvalue.
        uhat, vhat = u.ravel() / np.linalg.norm(u), v.ravel() / np.linalg.norm(v)
        difference, total = np.linalg.norm(uhat - vhat), np.linalg.norm(uhat + vhat)
        eigenvalues = scale / 4 * np.array([-(difference**2), total**2])
        probability = float(2 * np.arctan2(difference, total) / np.pi)
        inversion = invert(eigenvalues)
        assert_allclose(inversion, probability, rtol=2e-8, atol=8e-13)
        return Probability(
            probability,
            inversion,
            eigenvalues,
            "scalar_angle_checked",
            tolerance,
            largest_discarded,
        )
    if known_psd:
        return Probability(
            0.0, 0.0, eigenvalues, "positive_semidefinite", tolerance, largest_discarded
        )
    direct_nonzero = dense[np.abs(dense) > 8 * tolerance]
    for sign in (-1, 1):
        if np.count_nonzero(sign * direct_nonzero > 0) > np.count_nonzero(sign * eigenvalues > 0):
            raise ArithmeticError("Compressed spectrum missed a mode beyond round-off")
    probability = invert(eigenvalues)
    method = (
        "sign_definite"
        if not (np.any(eigenvalues > 0) and np.any(eigenvalues < 0))
        else "imhof_or_shifted_tail"
    )
    return Probability(probability, probability, eigenvalues, method, tolerance, largest_discarded)


def invert(eigenvalues):
    nonzero = eigenvalues[eigenvalues != 0.0]
    return float(imhof_probability(nonzero)) if len(nonzero) else 0.0


def analyze_pair(pair, method, multiplier):
    shared, independent = pair.shared, pair.independent
    scale_shared = shared.scales(method, multiplier)
    scale_independent = independent.scales(method, multiplier)
    assert_allclose(scale_shared, scale_independent, rtol=CHECK_RTOL, atol=0)
    gains = np.einsum("sa,sap,san->spn", shared.occupancy, shared.score, shared.advantage_map)
    updates = np.einsum(
        "sa,sap,san->spn", shared.occupancy * scale_shared, shared.score, shared.advantage_map
    )
    state_g, state_h = gains @ shared.reward, updates @ shared.reward
    matching = state_g @ state_h.T
    cross = float(matching[~np.eye(len(matching), dtype=bool)].sum())
    result = {"cross_state_term": cross}
    for label, reference, weights, u_state, v_state in (
        ("shared", shared, scale_shared, gains.sum(0), updates.sum(0)),
        (
            "independent",
            independent,
            scale_independent,
            gains.reshape(-1, gains.shape[-1]),
            updates.reshape(-1, updates.shape[-1]),
        ),
    ):
        u, v = reference.map(), reference.map(weights)
        assert_allclose(u, u_state, rtol=CHECK_RTOL, atol=CHECK_ATOL)
        assert_allclose(v, v_state, rtol=CHECK_RTOL, atol=CHECK_ATOL)
        reward = reference.reward
        value = float((u @ reward) @ (v @ reward))
        direct = float(reference.direct_improvement(reward, weights))
        tolerance = float(
            64 * EPS * reward.size * np.linalg.norm(u, 2) * np.linalg.norm(v, 2) * (reward @ reward)
        )
        assert_allclose(value, direct, rtol=CHECK_RTOL, atol=max(CHECK_ATOL, tolerance))
        psd = method == "state_trace" and label == "independent"
        if psd:
            assert_allclose(
                value,
                np.sum(scale_shared[:, 0] * np.sum(state_g**2, axis=1)),
                rtol=CHECK_RTOL,
                atol=max(CHECK_ATOL, tolerance),
            )
        probability = quadratic_probability(u, v, known_psd=psd)
        result.update(
            {
                f"L_{label}": value,
                f"direct_L_{label}": direct,
                f"sign_tolerance_{label}": tolerance,
                f"borderline_{label}": abs(value) <= tolerance,
                f"descent_{label}": int(value < -tolerance),
                f"q_{label}": probability.probability,
                f"inversion_{label}": probability.inversion,
                f"spectrum_{label}": probability.eigenvalues.tolist(),
                f"probability_method_{label}": probability.method,
                f"eigen_tolerance_{label}": probability.spectrum_tolerance,
                f"largest_discarded_{label}": probability.largest_discarded,
            }
        )
    assert_allclose(result["L_independent"], matching.trace(), rtol=CHECK_RTOL, atol=CHECK_ATOL)
    assert_allclose(
        result["L_shared"], result["L_independent"] + cross, rtol=CHECK_RTOL, atol=CHECK_ATOL
    )
    result["delta_q"] = result["q_shared"] - result["q_independent"]
    result["delta_descent"] = result["descent_shared"] - result["descent_independent"]
    return result


def check_reference(pair):
    shared, independent = pair.shared, pair.independent
    for name in (
        "probability",
        "occupancy",
        "advantage",
        "advantage_map",
        "score_squared",
        "state_trace",
    ):
        assert_allclose(
            getattr(shared, name), getattr(independent, name), rtol=CHECK_RTOL, atol=CHECK_ATOL
        )
    assert_allclose(shared.fisher_trace, independent.fisher_trace, rtol=CHECK_RTOL, atol=CHECK_ATOL)
    for left, right in zip(shared.score, independent.score, strict=True):
        assert_allclose(left @ left.T, right @ right.T, rtol=CHECK_RTOL, atol=CHECK_ATOL)
        if np.linalg.matrix_rank(left) != np.linalg.matrix_rank(right):
            raise AssertionError("State score rank changed")


def summarize(frame, bootstrap):
    rows = []
    for (family, method, multiplier), group in frame.groupby(
        ["sharing", "method", "epsilon_multiplier"]
    ):
        for metric, prefix, paired in (
            ("predicted", "q", "delta_q"),
            ("observed", "descent", "delta_descent"),
        ):
            for parameterization, field in (
                ("shared", f"{prefix}_shared"),
                ("independent", f"{prefix}_independent"),
                ("difference", paired),
            ):
                per_mdp = group.groupby("seed")[field].mean().reindex(bootstrap.seeds).to_numpy()
                estimate, lower, upper = bootstrap.interval(per_mdp)
                rows.append(
                    dict(
                        sharing=family,
                        method=method,
                        epsilon_multiplier=multiplier,
                        metric=metric,
                        parameterization=parameterization,
                        policies=len(group),
                        estimate=estimate,
                        lower=lower,
                        upper=upper,
                        count=round(group[field].sum()) if metric == "observed" else np.nan,
                    )
                )
    return pd.DataFrame(rows)
