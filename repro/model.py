"""Finite log-linear policies. All sample atoms in this module are enumerated."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


@dataclass
class Problem:
    transition: np.ndarray
    reward: np.ndarray
    initial: np.ndarray
    features: np.ndarray
    gamma: float = 0.9


def log_policy(problem, theta):
    logits = problem.features @ theta
    return logits - logsumexp(logits, axis=-1, keepdims=True)


def objectives(problem, probabilities):
    """Supports a batch of policies; normalized infinite-horizon values."""
    kernels = np.einsum("...sa,san->...sn", probabilities, problem.transition)
    rewards = (probabilities * problem.reward).sum(axis=-1)
    system = np.eye(len(problem.initial)) - problem.gamma * kernels
    values = np.linalg.solve(system, rewards[..., None])[..., 0]
    return (1 - problem.gamma) * (values @ problem.initial)


class Evaluation:
    def __init__(self, problem, theta):
        self.problem = problem
        self.theta = theta
        self.logp = log_policy(problem, theta)
        self.p = np.exp(self.logp)
        kernel = np.einsum("sa,san->sn", self.p, problem.transition)
        system = np.eye(len(kernel)) - problem.gamma * kernel
        self.d = np.linalg.solve(system.T, (1 - problem.gamma) * problem.initial)
        self.v = np.linalg.solve(system, (self.p * problem.reward).sum(axis=1))
        self.j = (1 - problem.gamma) * (problem.initial @ self.v)
        self.q = problem.reward + problem.gamma * (problem.transition @ self.v)
        self.adv = self.q - self.v[:, None]
        expected_feature = np.einsum("sa,sai->si", self.p, problem.features)
        self.score = problem.features - expected_feature[:, None, :]
        self.w = (self.p * self.d[:, None]).ravel()
        self.x = self.adv[..., None] * self.score
        self.state_grad = np.einsum("sa,sai->si", self.p, self.x)
        self.grad = self.d @ self.state_grad
        self.fs = np.einsum("sa,sai,saj->sij", self.p, self.score, self.score)
        self.f = np.einsum("s,sij->ij", self.d, self.fs)
        self.natural = np.linalg.pinv(self.f, hermitian=True, rcond=1e-12) @ self.grad


REGIMES = ("tabular", "mixed", "shared2", "shared1")
CONCENTRATIONS = (0.0, 2.0, 8.0)


def generate(seed, regime):
    """Return the MDP, unit logit-range initialization and state feature scales."""
    rng = np.random.default_rng(np.random.SeedSequence([20261126, seed]))
    s, a = 2 + seed % 4, 3 + (seed // 4) % 2
    transition = rng.dirichlet(np.full(s, 0.55), size=(s, a))
    initial = rng.dirichlet(np.full(s, 1.5))
    reward = rng.normal(size=(s, a))
    scales = np.geomspace(0.45, 1.8, s)[rng.permutation(s)]
    shared = rng.normal(size=(s, a, 2)) * scales[:, None, None]
    tabular = np.eye(s * a).reshape(s, a, -1) * scales[:, None, None]
    private_theta, shared_theta = rng.normal(size=s * a), rng.normal(size=2)
    choices = {
        "tabular": (tabular, private_theta),
        "mixed": (
            np.concatenate((shared, 0.5 * tabular), axis=-1),
            np.concatenate((shared_theta, private_theta)),
        ),
        "shared2": (shared, shared_theta),
        "shared1": (shared[:, :, :1], shared_theta[:1]),
    }
    features, theta = choices[regime]
    span = np.ptp(features @ theta, axis=1).max()
    return Problem(transition, reward, initial, features), theta / span, scales


def normalizer(score, pi, kind, eps):
    norm = np.sum(score * score, axis=-1)
    den = (norm if kind == "sample" else np.sum(pi * norm, axis=1, keepdims=True)) + eps
    return np.divide(score, den[..., None], out=np.zeros_like(score), where=den[..., None] > 0), den


def direct(problem, t, kind, eps):
    """Evaluate the normalized drift directly from the Bellman equations."""
    e = Evaluation(problem, t)
    z, _ = normalizer(e.score, e.p, kind, eps)
    updates = e.adv[..., None] * z
    return e, updates.reshape(-1, t.size), e.w @ updates.reshape(-1, t.size)


@dataclass
class LinearField:
    e: Evaluation
    M: np.ndarray
    G: np.ndarray
    h: np.ndarray
    H: np.ndarray  # output coordinate, derivative coordinate, reward atom
    z: np.ndarray
    q: np.ndarray
    Q: np.ndarray
    target: np.ndarray


def linear_field(problem, t, kind, eps):
    e = Evaluation(problem, t)
    ns, na = e.p.shape
    n, d = ns * na, t.size
    state = np.repeat(np.arange(ns), na)
    transition = problem.transition.reshape(n, ns)
    B = np.eye(ns)[state] - problem.gamma * transition
    # Rows of E take the policy-weighted action mean at a state.
    E = np.eye(ns)[:, state] * e.p.ravel()
    L = np.linalg.inv(np.eye(ns) - problem.gamma * E @ transition)
    M = np.eye(n) - B @ L @ E
    scores = e.score.reshape(n, d)
    z0, den = normalizer(e.score, e.p, kind, eps)
    z = z0.reshape(n, d)
    G = (scores.T * e.w) @ M
    W = z.T * e.w
    h = W @ M
    H = np.empty((d, d, n))
    for j in range(d):
        dpi = e.p * e.score[:, :, j]
        dP = np.einsum("sa,san->sn", dpi, problem.transition)
        dd = problem.gamma * L.T @ dP.T @ e.d
        drho = (dd[:, None] * e.p + e.d[:, None] * dpi).ravel()
        dV = L @ (E * scores[:, j]) @ M
        dg = -e.fs[:, None, :, j]
        dnorm = 2 * np.sum(e.score * dg, axis=-1)
        if kind == "state":
            norm = np.sum(e.score**2, axis=-1)
            dnorm = np.sum(dpi * norm + e.p * dnorm, axis=1, keepdims=True)
        if np.any(den == 0):
            # Only identically-zero local score fields have a smooth zero extension.
            identically_zero = np.max(np.ptp(problem.features, axis=1), axis=1) == 0
            if np.any((den == 0) & ~identically_zero[:, None]):
                raise ValueError("zero unregularized score with no smooth extension")
        dz = np.divide(
            dg - z0 * dnorm[..., None],
            den[..., None],
            out=np.zeros_like(z0),
            where=den[..., None] > 0,
        ).reshape(n, d)
        H[:, j] = (z.T * drho + dz.T * e.w) @ M - W @ B @ dV
    ev, Q = np.linalg.eigh(e.f)
    active = ev > ev.max() * 1e-12
    target_norm = np.sqrt(e.grad @ e.natural)
    target = e.grad / target_norm if target_norm > 1e-14 else np.zeros_like(e.grad)
    return LinearField(e, M, G, h, H, z, np.einsum("ni,ij,nj->n", z, e.f, z), Q[:, active], target)


def complex_basis(problem, theta, kind, eps):
    """Independent complex-step Bellman solve on the whole reward basis, through analytic primitives."""
    ns, na = problem.reward.shape
    n = ns * na
    t = theta.astype(complex)
    basis = np.eye(n).reshape(ns, na, n)
    row = np.arange(ns)
    B = np.eye(ns)[:, None, :] - problem.gamma * problem.transition
    cols = []
    for j in range(len(t)):
        tc = t.copy()
        tc[j] += 1e-23j
        logits = problem.features @ tc
        pp = np.exp(logits - logits.real.max(axis=1, keepdims=True))
        pp /= pp.sum(axis=1, keepdims=True)
        kernel = (pp[..., None] * problem.transition).sum(axis=1)
        system = np.eye(ns) - problem.gamma * kernel
        values = np.linalg.solve(system, (basis * pp[..., None]).sum(axis=1))
        advantage = basis - B @ values
        occupancy = np.linalg.solve(system.T, (1 - problem.gamma) * problem.initial)
        # Center relative to the modal feature to retain accuracy at saturation.
        feature = problem.features - problem.features[row, pp.real.argmax(axis=1)][:, None, :]
        score = feature - (pp[..., None] * feature).sum(axis=1, keepdims=True)
        norm = (score * score).sum(axis=-1)
        den = (norm if kind == "sample" else (pp * norm).sum(axis=1, keepdims=True)) + eps
        z = np.divide(score, den[..., None], where=den[..., None] != 0, out=np.zeros_like(score))
        wh = (occupancy[:, None] * pp)[..., None] * z
        cols.append((wh.reshape(n, -1).T @ advantage.reshape(n, n)).imag / 1e-23)
    return np.stack(cols, axis=1)
