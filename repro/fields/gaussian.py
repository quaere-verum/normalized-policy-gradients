"""Gaussian reward quadratic forms and stable left-tail probabilities."""

import math
import json

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

METHODS = ("sample_score", "state_trace")


def reduced_spectrum(u, v, covariance=None):
    """Nonzero spectrum on span([C.T U.T, C.T V.T]), where C C.T = covariance."""
    left, right = u.T, v.T
    if covariance is not None:
        factor = np.linalg.cholesky(covariance)
        left, right = factor.T @ left, factor.T @ right
    basis, scales, _ = np.linalg.svd(np.column_stack((left, right)), full_matrices=False)
    tol = np.finfo(float).eps * max(left.shape[0], left.shape[1] * 2)
    basis = basis[:, scales > tol * scales[0]]
    if not basis.shape[1]:
        return np.empty(0)
    cross = (basis.T @ left) @ (basis.T @ right).T
    values = np.linalg.eigvalsh((cross + cross.T) * 0.5)
    return values[np.abs(values) > tol * np.abs(values).max()]


def imhof_probability(eigenvalues):
    """P(sum(lambda_i Z_i**2) < 0) by Imhof inversion in log frequency.

    Let y = log(2 t max|lambda|). Integrate across the full span of geometric
    transition scales to resolve widely separated positive and negative modes.
    """
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    values = eigenvalues[eigenvalues != 0.0]
    if not len(values):
        return 0.0
    if np.all(values <= 0):
        return 1.0
    if np.all(values > 0):
        return 0.0
    relative = values / np.max(np.abs(values))
    log_relative = np.log(np.abs(relative))
    # At the lower endpoint |sin(theta)| <= r*exp(-40)/2.
    # Above the upper endpoint, the inverse modulus decays at least as exp(-r*y/2)
    # relative to the last center, and an indefinite spectrum has r >= 2.
    lo, hi = -40.0, -log_relative.min() + 40.0

    def integrand(y):
        if y < 320:
            x = math.exp(y) * relative
            phase = 0.5 * np.arctan(x).sum()
            log_modulus = 0.25 * np.log1p(x * x).sum()
        else:
            log_x = y + log_relative
            phase = 0.5 * (np.sign(relative) * np.arctan(np.exp(np.minimum(700, log_x)))).sum()
            log_modulus = 0.25 * np.logaddexp(0, 2 * log_x).sum()
        return math.sin(phase) * math.exp(-log_modulus)

    # An 8-unit mesh also resolves the ends of each smooth transition.
    points = np.arange(lo + 8.0, hi, 8.0)
    integral, error = quad(
        integrand, lo, hi, points=points, epsabs=3e-13, epsrel=3e-13, limit=len(points) + 128
    )
    if error > 1e-10:
        raise ArithmeticError(f"Imhof quadrature error estimate {error:g}")
    probability = 0.5 - integral / np.pi
    if probability < 1e-6:
        return _tilted_left_tail(values)
    return float(np.clip(probability, 0.0, 1.0))


def _tilted_left_tail(values):
    """Shift the inversion contour to avoid subtracting nearly equal numbers.

    For 0 < s < 1/(2|max negative lambda|), invert
    prod(1+2(s+it)lambda)^(-1/2)/(s+it) on that vertical line. Choose the
    saddle point and substitute t=s*u. This is an exact inversion, with the
    rarity of the event isolated in the positive prefactor.
    """
    a = values / -values.min()

    def slope(h):
        return (a / (1 + h * a)).sum()

    h = brentq(slope, 0.0, np.nextafter(1.0, 0.0), xtol=1e-15, rtol=1e-15)
    factor = 1 + h * a
    q = h * a / factor
    prefactor = math.exp(-0.5 * np.log(factor).sum()) / np.pi

    def kernel(u):
        x = q * u
        phase = math.atan(u) + 0.5 * np.arctan(x).sum()
        damping = 0.25 * np.log1p(x * x).sum()
        return math.cos(phase) * math.exp(-damping) / math.hypot(1, u)

    integral, error = quad(kernel, 0.0, np.inf, epsabs=1e-13, epsrel=1e-12, limit=160)
    if error > 1e-10 or integral <= 0:
        raise ArithmeticError(f"Unresolved tilted Gaussian inversion: {integral:g}, {error:g}")
    return prefactor * integral


def gradient_advantage_maps(e):
    """Return U and M with M = I - B (I - gamma P_pi)^-1 E_pi."""
    states, actions = e.p.shape
    select = np.repeat(np.eye(states), actions, axis=0)
    expected = select.T * e.p.ravel()
    transition = e.problem.transition.reshape(states * actions, states)
    bellman = select - e.problem.gamma * transition
    value_map = np.linalg.solve(np.eye(states) - e.problem.gamma * expected @ transition, expected)
    advantage = np.eye(states * actions) - bellman @ value_map
    weighted_scores = e.score.reshape(len(e.w), -1).T * e.w
    return weighted_scores @ advantage, advantage


def policy_rows(e, seed, sharing, concentration):
    u, advantage = gradient_advantage_maps(e)
    reward = e.problem.reward.ravel()
    gradient = u @ reward
    trace = e.fs.trace(axis1=1, axis2=2)[:, None]
    squared = np.sum(e.score**2, axis=2)
    for method in METHODS:
        multiplier = 1e-3
        epsilon = multiplier * e.f.trace()
        denom = (squared if method == "sample_score" else trace) + epsilon
        if np.any(denom == 0.0):
            raise ArithmeticError(f"Undefined score scale at {seed}, {sharing}, {concentration}")
        z = e.score / denom[..., None]
        v = (z.reshape(len(e.w), -1).T * e.w) @ advantage
        eig = reduced_spectrum(u, v)
        if u.shape[0] == 1 and np.linalg.norm(u) and np.linalg.norm(v):
            # Stable equivalent of acos(cosine), including nearly collinear maps.
            uhat, vhat = u / np.linalg.norm(u), v / np.linalg.norm(v)
            prob = 2 * np.arctan2(np.linalg.norm(uhat - vhat), np.linalg.norm(uhat + vhat)) / np.pi
        else:
            prob = imhof_probability(eig)
        progress = gradient @ (v @ reward)
        row = dict(
            seed=seed,
            sharing=sharing,
            concentration=int(concentration),
            states=len(e.d),
            actions=e.p.shape[1],
            parameter_dim=u.shape[0],
            method=method,
            epsilon_multiplier=multiplier,
            epsilon=epsilon,
            rank=len(eig),
            negative_eigenvalues=int((eig < 0).sum()),
            eigenvalues=json.dumps(eig.tolist(), separators=(",", ":")),
            probability=prob,
            gradient_dot_field=progress,
            reversal=int(progress < 0),
        )
        yield row
