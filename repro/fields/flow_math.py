"""Fixed-ridge Bellman fields in identifiable coordinates for ordinary-reward flows."""

from dataclasses import dataclass, replace

import numpy as np
import mpmath as mp
from numba import njit

from repro.model import Evaluation, complex_basis, direct, generate, linear_field


METHOD_IDS = {"sample_score": 0, "state_trace": 1, "pg": 2}


@dataclass
class FlowCase:
    original: object
    reduced: object
    basis: np.ndarray
    theta0: np.ndarray
    x0: np.ndarray
    trace0: float

    def physical(self, x):
        if self.basis.shape[0] == self.basis.shape[1]:
            return x.copy()  # The full-rank basis is exactly the identity.
        return self.theta0 + self.basis @ (x - self.x0)

    def args(self):
        p = self.reduced
        return p.features, p.transition, p.initial, p.gamma, p.reward


def make_case(seed, sharing, concentration):
    problem, unit, _ = generate(seed, sharing)
    # At full support the Fisher range is the span of within-state feature contrasts.
    contrasts = (problem.features - problem.features[:, :1]).reshape(-1, len(unit))
    _, singular, vt = np.linalg.svd(contrasts, full_matrices=False)
    basis = vt[singular > singular[0] * 1e-13].T
    if basis.shape[0] == basis.shape[1]:
        basis = np.eye(len(unit))
    reduced = replace(problem, features=np.ascontiguousarray(problem.features @ basis))
    theta = np.ascontiguousarray(unit * concentration)
    return FlowCase(
        problem,
        reduced,
        basis,
        theta,
        np.ascontiguousarray(basis.T @ theta),
        float(Evaluation(problem, theta).f.trace()),
    )


@njit(cache=True)
def bellman_field(theta, features, transition, initial, gamma, reward, kind, eps):
    """Compute h and event diagnostics. Factor the small Bellman system once for v and d."""
    ns, na, nd = features.shape
    prob = np.empty((ns, na))
    modes = np.empty(ns, np.int64)
    system = np.eye(ns)
    values = np.zeros(ns)
    occupancy = (1 - gamma) * initial
    min_prob = 1.0
    for s in range(ns):
        mode = 0
        for a in range(na):
            logit = 0.0
            for j in range(nd):
                logit += features[s, a, j] * theta[j]
            prob[s, a] = logit
            if logit > prob[s, mode]:
                mode = a
        modes[s] = mode
        maximum = prob[s, mode]
        total = 0.0
        for a in range(na):
            prob[s, a] = np.exp(prob[s, a] - maximum)
            total += prob[s, a]
        for a in range(na):
            w = prob[s, a] / total
            prob[s, a] = w
            min_prob = min(min_prob, w)
            values[s] += w * reward[s, a]
            for k in range(ns):
                system[s, k] -= gamma * w * transition[s, a, k]
    # I - gamma P is a strictly diagonally dominant nonsingular M-matrix.
    for k in range(ns):
        for i in range(k + 1, ns):
            factor = system[i, k] / system[k, k]
            system[i, k] = factor
            values[i] -= factor * values[k]
            for j in range(k + 1, ns):
                system[i, j] -= factor * system[k, j]
    for k in range(ns - 1, -1, -1):
        for j in range(k + 1, ns):
            values[k] -= system[k, j] * values[j]
        values[k] /= system[k, k]
    for i in range(ns):
        for j in range(i):
            occupancy[i] -= system[j, i] * occupancy[j]
        occupancy[i] /= system[i, i]
    for i in range(ns - 1, -1, -1):
        for j in range(i + 1, ns):
            occupancy[i] -= system[j, i] * occupancy[j]

    field = np.zeros(nd)
    mean = np.empty(nd)
    scores = np.empty((na, nd))
    norms = np.empty(na)
    advantages = np.empty(na)
    min_norm_sq = np.inf
    min_trace = np.inf
    for s in range(ns):
        mode = modes[s]
        mean[:] = 0.0
        mean_q = 0.0
        # Subtract the modal action before centering to avoid cancellation near saturation.
        for a in range(na):
            q = reward[s, a] - reward[s, mode]
            for k in range(ns):
                q += gamma * (transition[s, a, k] - transition[s, mode, k]) * values[k]
            advantages[a] = q
            mean_q += prob[s, a] * q
            for j in range(nd):
                scores[a, j] = features[s, a, j] - features[s, mode, j]
                mean[j] += prob[s, a] * scores[a, j]
        trace = 0.0
        for a in range(na):
            norm_sq = 0.0
            for j in range(nd):
                scores[a, j] -= mean[j]
                norm_sq += scores[a, j] ** 2
            norms[a] = norm_sq
            min_norm_sq = min(min_norm_sq, norm_sq)
            trace += prob[s, a] * norm_sq
        min_trace = min(min_trace, trace)
        for a in range(na):
            den = norms[a] + eps if kind == 0 else trace + eps if kind == 1 else 1.0
            if den > 0.0:
                weight = occupancy[s] * prob[s, a] * (advantages[a] - mean_q) / den
                for j in range(nd):
                    field[j] += weight * scores[a, j]
    return field, (1 - gamma) * np.dot(initial, values), min_prob, np.sqrt(min_norm_sq), min_trace


def precise_root(case, y, kind, epsilon, jac):
    """Polish and validate in 50 digits using primal and adjoint Bellman evaluations.

    A scalar field can be extremely steep at a small fixed ridge. A double-coordinate
    round-trip alone may then introduce residuals on the scale of the certificate.
    """
    p = case.original
    ns, na, nd = p.features.shape
    with mp.workdps(50):
        number = lambda x: mp.mpf(float(x))
        gamma = number(p.gamma)
        features = mp.matrix(p.features.reshape(ns * na, nd).tolist())
        transition = mp.matrix(p.transition.reshape(ns * na, ns).tolist())
        reward = mp.matrix(p.reward.ravel().tolist())
        initial = mp.matrix(p.initial.tolist())
        basis = mp.matrix(case.basis.tolist())
        reduced = mp.matrix(y.tolist())
        if basis.rows == basis.cols:
            offset = mp.zeros(nd, 1)
        else:
            offset = mp.matrix(case.theta0.tolist()) - basis * mp.matrix(case.x0.tolist())
        ridge = number(epsilon)
        B = mp.zeros(ns * na, ns)
        for i in range(ns * na):
            B[i, i // na] = 1
        B -= gamma * transition
        for iteration in range(4):
            theta = offset + basis * reduced
            logits = features * theta
            E = mp.zeros(ns, ns * na)
            for s in range(ns):
                index = range(s * na, (s + 1) * na)
                peak = max(logits[i] for i in index)
                weights = [mp.exp(logits[i] - peak) for i in index]
                total = sum(weights)
                for a, i in enumerate(index):
                    E[s, i] = weights[a] / total
            system = mp.eye(ns) - gamma * E * transition
            d = mp.lu_solve(system.T, (1 - gamma) * initial)
            state_r = E * reward
            v = mp.lu_solve(system, state_r)
            advantage = reward - B * v
            expected = E * features
            W = mp.zeros(nd, ns * na)
            for s in range(ns):
                scores = [
                    [features[s * na + a, j] - expected[s, j] for j in range(nd)] for a in range(na)
                ]
                norms = [sum(g * g for g in score) for score in scores]
                trace = sum(E[s, s * na + a] * norms[a] for a in range(na))
                for a, score in enumerate(scores):
                    i = s * na + a
                    den = ridge + (norms[a] if kind == "sample" else trace)
                    for j in range(nd):
                        W[j, i] = d[s] * E[s, i] * score[j] / den
            h = W * advantage
            if mp.norm(h) < mp.mpf("1e-27") or iteration == 3:
                # Apply the reward operator in the opposite order with adjoint Bellman solves.
                adjoint = W * reward
                state_w = W * B
                for j in range(nd):
                    adjoint[j] -= mp.fdot(mp.lu_solve(system.T, state_w[j, :].T), state_r)
                saved = "[" + ",".join(mp.nstr(a, 40) for a in theta) + "]"
                return saved, float(mp.norm(h)), float(mp.norm(adjoint))
            reduced -= mp.lu_solve(mp.matrix(jac.tolist()), basis.T * h)


def certify(case, x, method, epsilon):
    """Damped Newton with the analytic derivative, then independent Bellman and complex checks."""
    kind = "sample" if method == "sample_score" else "state"
    p = case.reduced
    y = x.copy()
    diagnostics = dict(
        candidate=1,
        certified=0,
        certified_1e2=0,
        theta_star="",
        root_residual=np.nan,
        bellman_residual=np.nan,
        root_min_prob=np.nan,
        fisher_gradient=np.nan,
        spectral_abscissa=np.nan,
        jacobian_error=np.nan,
        newton_shift=np.nan,
    )
    for _ in range(40):
        linear = linear_field(p, y, kind, epsilon)
        h = linear.h @ p.reward.ravel()
        jac = linear.H @ p.reward.ravel()
        residual = np.linalg.norm(h)
        if residual < 1e-13:
            break
        try:
            direction = np.linalg.solve(jac, -h)
        except np.linalg.LinAlgError:
            break
        # Keep refinement inside the declared simplex interior.
        for alpha in 0.5 ** np.arange(21):
            trial = y + alpha * direction
            result = bellman_field(trial, *case.args(), METHOD_IDS[method], epsilon)
            if result[2] > 1e-6 and np.linalg.norm(result[0]) < residual:
                y = trial
                break
        else:
            break
    linear = linear_field(p, y, kind, epsilon)
    jac = linear.H @ p.reward.ravel()
    eval_original, _, check = direct(case.original, case.physical(y), kind, epsilon)
    # Independently differentiate the perturbed complex-valued Bellman system.
    independent_jac = complex_basis(p, y, kind, epsilon) @ p.reward.ravel()
    diagnostics.update(
        root_residual=float(np.linalg.norm(linear.h @ p.reward.ravel())),
        bellman_residual=float(np.linalg.norm(check)),
        root_min_prob=float(eval_original.p.min()),
        fisher_gradient=float(np.sqrt(max(0.0, eval_original.grad @ eval_original.natural))),
        spectral_abscissa=float(np.linalg.eigvals(jac).real.max()),
        jacobian_error=float(np.max(np.abs(jac - independent_jac))),
        newton_shift=float(np.linalg.norm(y - x)),
    )
    plausible = (
        diagnostics["fisher_gradient"] > 1e-3
        and diagnostics["root_min_prob"] > 1e-6
        and diagnostics["spectral_abscissa"] < -1e-6
        and diagnostics["jacobian_error"] <= 1e-7
    )
    if plausible and max(diagnostics["root_residual"], diagnostics["bellman_residual"]) < 1e-9:
        saved, primal, adjoint = precise_root(case, y, kind, epsilon, jac)
        diagnostics.update(root_residual=primal, bellman_residual=adjoint)
    else:
        saved = ""
    if plausible and max(diagnostics["root_residual"], diagnostics["bellman_residual"]) < 1e-12:
        diagnostics.update(
            certified=1, certified_1e2=int(diagnostics["fisher_gradient"] > 1e-2), theta_star=saved
        )
    return diagnostics
