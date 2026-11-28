"""Fixed-gradient coordinates, calibrated KL, and independent Bellman evaluation."""

from dataclasses import dataclass
from functools import cached_property
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import brentq
from scipy.special import logsumexp


@dataclass
class Frozen:
    p: np.ndarray
    d: np.ndarray
    g: np.ndarray
    obs: np.ndarray
    transition: np.ndarray
    gamma: float
    initial: np.ndarray
    reward: np.ndarray

    @cached_property
    def w(self):
        return (self.p * self.d[:, None]).ravel()

    @cached_property
    def flat(self):
        return self.g.reshape(len(self.w), -1)

    @cached_property
    def fisher(self):
        return self.flat.T @ (self.w[:, None] * self.flat)

    @cached_property
    def y(self):
        return (self.w * self.obs) @ self.flat

    @cached_property
    def potential(self):
        ns, na = self.p.shape
        return np.repeat(np.eye(ns), na, axis=0) - self.gamma * self.transition.reshape(-1, ns)

    def rule(self, name):
        if name == "pg":
            return self.flat
        if name == "natural":
            return self.flat @ np.linalg.pinv(self.fisher, hermitian=True, rcond=1e-12)
        norm = (self.g**2).sum(axis=-1)
        if name == "state_trace":
            norm = np.broadcast_to((self.p * norm).sum(axis=1, keepdims=True), norm.shape)
        elif name != "sample_score":
            raise ValueError(name)
        denom = norm.ravel()[:, None]
        return np.divide(self.flat, denom, out=np.zeros_like(self.flat), where=denom > 0)


class Geometry:
    def __init__(self, case, z):
        self.case = case
        self.z = z
        self.n = len(case.w)
        self.ns, self.na = case.p.shape
        self.direction = (z @ case.flat.T).reshape(self.n, self.ns, self.na)
        # Remove the floating-point old-policy action mean for stable global KL.
        self.direction -= (self.direction * case.p).sum(axis=-1, keepdims=True)
        self.logp = np.log(case.p)
        self.q = (self.direction**2 * case.w.reshape(case.p.shape)).sum(axis=(1, 2))
        self.c = case.w * (z @ case.y)
        self.wq = case.w * self.q
        self.C = self.wq @ case.obs**2
        self.l2 = np.sqrt(case.w @ case.obs**2)
        self.eq = np.vstack(
            [case.flat.T * case.w, np.repeat(np.eye(self.ns), self.na, axis=1) * case.p.ravel()]
        )
        weights = self.wq[self.wq > 0]
        scale = np.ones(self.n)
        if len(weights):
            scale = np.clip(np.sqrt(np.median(weights) / np.maximum(self.wq, 1e-30)), 0.02, 100.0)
        matrix = self.eq * scale
        norm = np.linalg.norm(matrix, axis=1)
        matrix = matrix[norm > 0] / norm[norm > 0, None]
        self.B = self.l2 * scale[:, None] * null_space(matrix, rcond=1e-12)
        self.k = self.B.shape[1]
        self.lin = self.c @ self.B
        self.progress = self.c @ case.obs
        self.constant = np.linalg.norm(self.lin) <= 3e-12 * max(
            abs(self.progress), np.linalg.norm(self.c) * self.l2, 1e-24
        )

    def distribution(self, A, eta):
        logits = self.logp + self.direction * (eta * A)[:, None, None]
        lse = logsumexp(logits, axis=-1)
        return np.exp(logits - lse[..., None]), lse

    def kl(self, A, eta):
        return self.case.w @ (
            logsumexp(self.logp + self.direction * (eta * A)[:, None, None], axis=-1) @ self.case.d
        )

    def calibrate(self, delta):
        hi = np.sqrt(2 * delta / self.C)
        while self.kl(self.case.obs, hi) < delta:
            hi *= 2
        return brentq(
            lambda eta: self.kl(self.case.obs, eta) - delta, 0.0, hi, xtol=1e-15, rtol=1e-14
        )

    def evaluate(self, A, phi, eta):
        c = self.case
        r = (A + c.potential @ phi).reshape(c.p.shape)
        kernel = np.einsum("sa,san->sn", c.p, c.transition)
        old = np.linalg.solve(np.eye(self.ns) - c.gamma * kernel, (c.p * r).sum(axis=-1))
        realized = r + c.gamma * (c.transition @ old) - old[:, None]
        error = abs(realized.ravel() - A).max()
        newp, lse = self.distribution(A, eta)
        newr = (newp * r).sum(axis=-1)
        if c.gamma:
            kernels = np.einsum("isa,san->isn", newp, c.transition)
            newv = np.linalg.solve(np.eye(self.ns) - c.gamma * kernels, newr[..., None])[..., 0]
        else:
            newv = newr
        gains = (1 - c.gamma) * ((newv - old) @ c.initial)
        return dict(
            bellman_error=error,
            actual_kl=c.w @ (lse @ c.d),
            actual_gain=c.w @ gains,
            max_reward=abs(r).max(),
        )
