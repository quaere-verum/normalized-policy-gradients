"""Prescribed-gradient reward optimization and stochastic residence for Figure 3."""

from dataclasses import replace
import json
from time import perf_counter

import clarabel as cb
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import brentq

from repro.model import Evaluation, Problem, direct, generate, linear_field
from .kernel import atoms, portrait, trajectory


CASE_NAMES = ("bandit", "shared1", "shared2", "regularized")
STEPS = (0.001, 0.01, 0.03)
HORIZON = 20_000
REPLICATES = 64


def reference(name):
    if name in ("bandit", "regularized"):
        prob = Problem(
            np.ones((1, 3, 1)),
            np.array([[13.0, 0.0, 2.0]]),
            np.ones(1),
            np.array([[[-2.0], [-1.0], [3.0]]]),
            0.0,
        )
        return prob, np.zeros(1), "sample", 0.1 if name == "regularized" else 0.0
    draw, factor, rule = {"shared1": (8, 0, "sample"), "shared2": (4, 2, "state")}[name]
    prob, theta, _ = generate(draw, name)
    return prob, factor * theta, rule, 0.0


def optimal_reward(field):
    """Original Clarabel formulation for the two MDPs, in Fisher eigen-coordinates."""
    vectors = field.Q
    eigenvalues = np.diag(vectors.T @ field.e.f @ vectors)
    rank = len(eigenvalues)
    n = field.e.w.size
    derivative = np.einsum("ia,ijn,jb->abn", vectors, field.H, vectors)
    derivative *= np.sqrt(eigenvalues[:, None, None] / eigenvalues[None, :, None])
    symmetric = (derivative + derivative.swapaxes(0, 1)) / 2
    blocks, rhs, cones = [], [], []

    def add(matrix, bound, cone, equilibrate=False):
        matrix, bound = np.atleast_2d(matrix), np.atleast_1d(bound)
        if equilibrate:
            scale = np.maximum(np.linalg.norm(matrix, axis=1), np.abs(bound)).clip(1e-12)
            matrix, bound = matrix / scale[:, None], bound / scale
        blocks.append(sparse.csc_matrix(matrix))
        rhs.append(bound)
        cones.append(cone)

    add(vectors.T @ field.G, vectors.T @ field.target, cb.ZeroConeT(rank), True)
    add(vectors.T @ field.h, np.zeros(rank), cb.ZeroConeT(rank), True)
    if rank == 1:
        add(symmetric[0, 0], -0.5, cb.NonnegativeConeT(1), True)
    else:
        add(
            np.array(
                [
                    (symmetric[0, 0] + symmetric[1, 1]) / 2,
                    (symmetric[0, 0] - symmetric[1, 1]) / 2,
                    symmetric[0, 1],
                ]
            ),
            [-0.5, 0.0, 0.0],
            cb.SecondOrderConeT(3),
        )
    add(np.vstack([np.eye(n), -np.eye(n)]), np.full(2 * n, 5.0), cb.NonnegativeConeT(2 * n))
    penalty = sparse.csc_matrix(np.triu(2 * (field.M.T * (field.e.w * field.q)) @ field.M))
    opts = cb.DefaultSettings()
    opts.verbose = False
    opts.max_iter = 200
    opts.tol_feas = opts.tol_gap_abs = opts.tol_gap_rel = 1e-10
    opts.tol_infeas_abs = opts.tol_infeas_rel = 1e-10
    result = cb.DefaultSolver(
        penalty, np.zeros(n), sparse.vstack(blocks, format="csc"), np.concatenate(rhs), cones, opts
    ).solve()
    if str(result.status) != "Solved":
        raise ArithmeticError(f"Attracting reward optimization: {result.status}")
    np.testing.assert_allclose(result.obj_val, result.obj_val_dual, rtol=1e-8, atol=1e-8)
    return np.asarray(result.x)


def synthesized(name):
    problem, theta, rule, eps = reference(name)
    if name == "bandit":
        return problem.reward
    field = linear_field(problem, theta, rule, eps)
    if name == "regularized":
        reward = np.array([[13.0, 0.0, 7046 / 2813]])
        reward *= field.target.item() / (field.G @ reward.ravel()).item()
        return reward - (reward.max() + reward.min()) / 2
    return optimal_reward(field).reshape(problem.reward.shape)


def args(problem, rule, eps):
    return (
        np.ascontiguousarray(problem.features),
        np.ascontiguousarray(problem.transition),
        problem.initial,
        problem.gamma,
        problem.reward,
        int(rule == "state"),
        eps,
    )


def radius(name, problem, theta, rule, eps, smoke, archived_radius):
    if name in ("bandit", "regularized"):
        return bandit_radius(eps)
    if name == "shared1":

        def score(t, state):
            features = problem.features[state, :, 0]
            weights = np.exp(t * features - np.max(t * features))
            return np.median(features) - weights @ features / weights.sum()

        poles = [brentq(score, -10.0, 10.0, args=(s,), xtol=1e-15) for s in (0, 1)]
        return 0.75 * min(abs(pole) for pole in poles)
    # The planar study used the nearest grid center classified as escaping.
    axis = np.arange(-80, 81) * 0.1
    offsets = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    if smoke:
        # Exercise the integration at the root and one point outside the sampled basin.
        sample = np.vstack((theta, theta + np.array([8.0, 8.0])))
        classes = portrait(sample, theta, *args(problem, rule, eps))
        if classes[0] != 1:
            raise ArithmeticError("The reference equilibrium failed its geometry check")
        return archived_radius
    best = np.inf
    start = perf_counter()
    for first in range(0, len(offsets), 161):
        block = offsets[first : first + 161]
        label = portrait(theta + block, theta, *args(problem, rule, eps))
        if np.any(label == -1):
            best = min(best, np.linalg.norm(block[label == -1], axis=1).min())
        if first % (161 * 5) == 0:
            print(
                f"Planar basin grid {first+len(block)}/{len(offsets)} "
                f"({perf_counter()-start:.1f}s)",
                flush=True,
            )
    if not np.isfinite(best):
        raise ArithmeticError("No escaping grid center")
    return 0.75 * best


def bandit_radius(eps):
    """Sturm-isolate positive roots and poles of the rational field in exp(theta)."""
    import sympy as sp

    x = sp.symbols("x", positive=True)
    policy = sp.Matrix([1, x, x**5]) / (1 + x + x**5)
    features = sp.Matrix([-2, -1, 3])
    reward = sp.Matrix([13, 0, sp.Rational(7046, 2813) if eps else 2])
    g = features - sp.ones(3, 1) * policy.dot(features)
    advantage = reward - sp.ones(3, 1) * policy.dot(reward)
    ridge = sp.Rational(1, 10) if eps else 0
    field = sp.factor(sum(policy[i] * advantage[i] * g[i] / (g[i] ** 2 + ridge) for i in range(3)))
    distances = []
    for polynomial in sp.fraction(field):
        for (a, b), _ in sp.intervals(polynomial, inf=0, eps=sp.Rational(1, 10**15)):
            root = float((a + b) / 2)
            if root > 0 and abs(root - 1) > 1e-12:
                distances.append(abs(np.log(root)))
    return 0.75 * min(distances)


def characteristics(name, spec):
    initial, theta, rule, eps = reference(name)
    reward = np.asarray(spec["reward"])
    np.testing.assert_allclose(theta, spec["theta"], atol=1e-14, rtol=1e-13)
    problem = replace(initial, reward=reward)
    evaluation, directions, drift = direct(problem, theta, rule, eps)
    base = linear_field(initial, theta, rule, eps)
    jacobian = base.H @ reward.ravel()
    covariance = (directions.T * evaluation.w) @ directions - np.outer(drift, drift)
    np.testing.assert_allclose(drift, 0.0, atol=2e-10)
    np.testing.assert_allclose(jacobian, spec["H"], rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(covariance, spec["noise_cov"], rtol=2e-8, atol=1e-10)
    if np.linalg.eigvals(jacobian).real.max() >= 0:
        raise ArithmeticError(f"Unstable {name}")
    if name != "bandit":
        np.testing.assert_allclose(evaluation.grad, base.target, rtol=2e-8, atol=1e-9)
    if name in ("shared1", "shared2"):
        metric = evaluation.f
        matrix = jacobian.T @ metric + metric @ jacobian + metric
        if np.linalg.eigvalsh(matrix).max() > 1e-8 or np.abs(reward).max() > 5.0 + 1e-8:
            raise ArithmeticError(f"Reward or Lyapunov constraint violated for {name}")
    return problem, theta, rule, eps, jacobian, covariance


def matched_calibrations(name, problem, theta, rule, eps, spec):
    """Match the two comparison methods to the normalized sample's expected exact KL."""
    from scipy.special import logsumexp

    ref, normalized, _ = direct(problem, theta, rule, eps)
    ordinary = ref.x.reshape(len(ref.w), len(theta))
    natural = ordinary @ np.linalg.pinv(ref.f, hermitian=True, rcond=1e-12)

    def cost(directions, eta):
        tilt = eta * np.einsum("sad,id->isa", ref.score, directions)
        old_means = np.sum(tilt * ref.p, axis=-1)
        costs = (logsumexp(ref.logp + tilt, axis=-1) - old_means) @ ref.d
        return ref.w @ costs, costs.max()

    results = []
    for idx, ref_step in enumerate(STEPS):
        target, _ = cost(normalized, ref_step)
        for method, directions in (
            ("Normalized", normalized),
            ("Policy gradient", ordinary),
            ("Sampled natural gradient", natural),
        ):
            eta = ref_step
            if method != "Normalized":
                hi = ref_step
                while cost(directions, hi)[0] < target:
                    hi *= 2
                eta = brentq(lambda t: cost(directions, t)[0] - target, 0.0, hi, xtol=2e-15)
                np.testing.assert_allclose(
                    eta, spec["matched_steps"][method][idx], rtol=2e-8, atol=3e-13
                )
            expected, maximum = cost(directions, eta)
            np.testing.assert_allclose(target, expected, rtol=1e-8, atol=5e-15)
            results.append(
                dict(
                    witness=name,
                    reference_step=ref_step,
                    method=method,
                    step=eta,
                    initial_expected_kl=expected,
                    initial_maximum_kl=maximum,
                )
            )
    return results


def summarize(raw, specs, horizon):
    rows = []
    for name in CASE_NAMES:
        spec = specs[name]
        _, _, _, _, jacobian, covariance = characteristics(name, spec)
        for step in STEPS:
            group = raw.loc[raw.witness.eq(name) & raw.reference_step.eq(step)]
            if group.empty or group.seed.duplicated().any():
                raise ValueError(f"Missing or duplicate {name}/{step} trajectories")
            lyapunov = solve_discrete_lyapunov(
                np.eye(len(jacobian)) + step * jacobian, step**2 * covariance
            )
            trace = np.trace(lyapunov)
            surviving = group.loc[group.first_exit.gt(horizon)]
            ratio, se = np.nan, np.nan
            if step == STEPS[0] and len(surviving) > 1:
                means = surviving[["tail_mean1", "tail_mean2"]].to_numpy()
                center = means.mean(axis=0)
                second = surviving.tail_second_trace.to_numpy()
                ratio = (second.mean() - center @ center) / trace
                se = np.std(second - 2 * means @ center, ddof=1) / np.sqrt(len(means)) / trace
            rows.append(
                dict(
                    witness=name,
                    reference_step=step,
                    seeds=len(group),
                    survivors=len(surviving),
                    linear_cov_trace=trace,
                    predicted_rms_over_radius=np.sqrt(trace) / spec["neighborhood"],
                    survivor_cov_trace_ratio=ratio,
                    survivor_cov_trace_ratio_se=se,
                )
            )
    return pd.DataFrame(rows)


def construct(data, output, mode, only_synthesis=False):
    specs = {s["witness"]: s for s in json.loads((data / "constructed_cases.json").read_text())}
    archived = pd.read_csv(data / "constructed_runs.csv", float_precision="round_trip")
    horizon = 64 if mode == "smoke" else HORIZON
    n_seeds = 2 if mode == "smoke" else REPLICATES
    records, audits, calibrations = [], [], []
    start = perf_counter()
    for idx, name in enumerate(CASE_NAMES):
        spec = specs[name]
        if mode != "verify":
            reward = synthesized(name)
            # Reward potentials are not unique; only the induced advantages affect the dynamics.
            initial, theta, _, _ = reference(name)
            selected = replace(initial, reward=reward)
            original = replace(initial, reward=np.asarray(spec["reward"]))
            np.testing.assert_allclose(
                Evaluation(selected, theta).adv,
                Evaluation(original, theta).adv,
                rtol=3e-6,
                atol=1e-7,
            )
            spec["reward"] = reward.tolist()
        problem, theta, rule, eps, jacobian, covariance = characteristics(name, spec)
        if mode != "verify":
            computed = radius(
                name, problem, theta, rule, eps, mode == "smoke", spec["neighborhood"]
            )
            np.testing.assert_allclose(computed, spec["neighborhood"], atol=1e-8)
            spec["neighborhood"] = computed
        calibrations.extend(matched_calibrations(name, problem, theta, rule, eps, spec))
        field = linear_field(problem, theta, rule, eps)
        audits.append(
            dict(
                witness=name,
                theta=theta.tolist(),
                reward=problem.reward.tolist(),
                gradient=field.e.grad.tolist(),
                jacobian=jacobian.tolist(),
                covariance=covariance.tolist(),
                radius=spec["neighborhood"],
                expected_quadratic_cost=float(field.e.w @ (field.q * field.e.adv.ravel() ** 2)),
            )
        )
        print(
            f"Constructed equilibrium {idx+1}/4: {name} ({perf_counter()-start:.1f}s)", flush=True
        )
        if mode == "verify" or only_synthesis:
            continue
        for j, step in enumerate(STEPS):
            for seed in range(n_seeds):
                rng_seed = 77500000 + 100000 * idx + 1000 * j + seed
                exit_time, mean, second = trajectory(
                    theta, *args(problem, rule, eps), step, horizon, rng_seed, spec["neighborhood"]
                )
                records.append(
                    dict(
                        witness=name,
                        reference_step=step,
                        seed=seed,
                        first_exit=exit_time,
                        tail_mean1=mean[0],
                        tail_mean2=mean[1] if len(mean) > 1 else 0.0,
                        tail_second_trace=second,
                    )
                )
                if seed % 8 == 7 or seed + 1 == n_seeds:
                    print(
                        f"{name} eta={step:g}: {seed+1}/{n_seeds} runs "
                        f"({perf_counter()-start:.1f}s)",
                        flush=True,
                    )
    (output / "constructed_equilibria.json").write_text(json.dumps(audits, indent=2) + "\n")
    pd.DataFrame(calibrations).to_csv(output / "constructed_calibration.csv", index=False)
    if only_synthesis:
        return
    raw = archived if mode == "verify" else pd.DataFrame(records)
    if mode != "verify":
        raw.to_csv(output / "constructed_runs.csv", index=False)
    summary = summarize(raw, specs, horizon)
    summary.to_csv(output / "constructed_summary.csv", index=False)
    if mode == "verify":
        if not raw.first_exit.between(1, HORIZON + 1).all():
            raise ValueError("Invalid first-exit time in the constructed trajectory archive")
        assert len(raw) == len(CASE_NAMES) * len(STEPS) * REPLICATES
        assert set(raw.seed) == set(range(REPLICATES))
        np.testing.assert_array_equal(summary.seeds, np.full(len(summary), REPLICATES))
        np.testing.assert_array_equal(
            summary.survivors.to_numpy().reshape(4, 3),
            [[64, 0, 0], [64, 60, 0], [64, 59, 0], [64, 0, 0]],
        )
        small = summary.loc[summary.reference_step.eq(0.001)]
        np.testing.assert_allclose(
            [small.survivor_cov_trace_ratio.min(), small.survivor_cov_trace_ratio.max()],
            [0.93, 1.05],
            rtol=0,
            atol=0.005,
        )
    return summary, horizon
