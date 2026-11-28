"""Exact on-policy Bellman and occupancy sampling for one- and two-parameter MDPs."""

import math

import numpy as np
from numba import njit


def inputs(problem):
    return (
        np.ascontiguousarray(problem.features),
        problem.transition,
        problem.reward,
        problem.initial,
        problem.gamma,
    )


@njit(cache=True)
def workspace(features):
    ns, na, dim = features.shape
    return (
        np.empty((ns, na)),
        np.empty((ns, na, dim)),
        np.empty((ns, na)),
        np.empty((ns, ns)),
        np.empty(ns),
        np.empty(ns),
        np.empty(ns),
        np.empty((dim, dim)),
        np.empty(ns, np.int64),
    )


@njit(cache=True)
def prepare(theta, features, transition, reward, initial, gamma, work):
    p, g, adv, lu, v, d, trace, fisher, modal = work
    ns, na, dim = features.shape
    fisher[:] = 0.0
    for s in range(ns):
        top = 0
        for a in range(na):
            logit = 0.0
            for j in range(dim):
                logit += theta[j] * features[s, a, j]
            p[s, a] = logit
            if logit > p[s, top]:
                top = a
        modal[s] = top
        max_logit = p[s, top]
        total = 0.0
        for a in range(na):
            p[s, a] = math.exp(p[s, a] - max_logit)
            total += p[s, a]
        v[s] = 0.0
        for a in range(na):
            p[s, a] /= total
            v[s] += p[s, a] * reward[s, a]
        d[s] = (1 - gamma) * initial[s]
        for other in range(ns):
            kernel = 0.0
            for a in range(na):
                kernel += p[s, a] * transition[s, a, other]
            lu[s, other] = (1.0 if s == other else 0.0) - gamma * kernel
    # I - gamma P is a nonsingular, strictly row-diagonally-dominant M-matrix.
    # One small unpivoted LU serves both the value and transposed occupancy solves.
    for i in range(ns):
        for s in range(i + 1, ns):
            m = lu[s, i] / lu[i, i]
            lu[s, i] = m
            for k in range(i + 1, ns):
                lu[s, k] -= m * lu[i, k]
            v[s] -= m * v[i]
    for i in range(ns - 1, -1, -1):
        for k in range(i + 1, ns):
            v[i] -= lu[i, k] * v[k]
        v[i] /= lu[i, i]
    for i in range(ns):
        for k in range(i):
            d[i] -= lu[k, i] * d[k]
        d[i] /= lu[i, i]
    for i in range(ns - 1, -1, -1):
        for k in range(i + 1, ns):
            d[i] -= lu[k, i] * d[k]
    objective = 0.0
    for s in range(ns):
        objective += (1 - gamma) * initial[s] * v[s]
        top = modal[s]
        mean = 0.0
        for a in range(na):
            q = reward[s, a] - reward[s, top]
            for k in range(ns):
                q += gamma * (transition[s, a, k] - transition[s, top, k]) * v[k]
            adv[s, a] = q
            mean += p[s, a] * q
        for a in range(na):
            adv[s, a] -= mean
        trace[s] = 0.0
        for j in range(dim):
            mean = 0.0
            for a in range(na):
                g[s, a, j] = features[s, a, j] - features[s, top, j]
                mean += p[s, a] * g[s, a, j]
            for a in range(na):
                g[s, a, j] -= mean
                trace[s] += p[s, a] * g[s, a, j] ** 2
                for k in range(j + 1):
                    fisher[j, k] += d[s] * p[s, a] * g[s, a, j] * g[s, a, k]
    return objective


@njit(cache=True)
def update(s, a, kind, eps, work, out):
    p, g, adv, lu, v, d, trace, f, modal = work
    dim = len(out)
    for k in range(dim):
        out[k] = g[s, a, k]
    den = 1.0
    if kind == 0:
        den = eps
        for k in range(dim):
            den += out[k] * out[k]
    elif kind == 1:
        den = eps + trace[s]
    elif kind == 3:
        if dim == 1:
            den = f[0, 0]
        else:
            hi = (f[0, 0] + f[1, 1] + math.hypot(f[0, 0] - f[1, 1], 2 * f[1, 0])) / 2
            den = 0.0
            if hi > 0:
                a0, b, c = f[0, 0] / hi, f[1, 0] / hi, f[1, 1] / hi
                ratio = a0 * c - b * b
                x, y = out[0], out[1]
                if ratio > 1e-12:
                    out[0], out[1] = c * x - b * y, a0 * y - b * x
                    den = hi * ratio
                else:
                    # (F / hi - (lo/hi) I) / (1 - lo/hi) is the top projector.
                    out[0], out[1] = (a0 - ratio) * x + b * y, b * x + (c - ratio) * y
                    den = hi * (1 - ratio)
    for k in range(dim):
        out[k] = (adv[s, a] * out[k]) / den if den > 0 else 0.0


@njit(cache=True)
def field(theta, features, transition, reward, initial, gamma, kind, eps, work, out, atom):
    prepare(theta, features, transition, reward, initial, gamma, work)
    out[:] = 0.0
    for s in range(reward.shape[0]):
        for a in range(reward.shape[1]):
            update(s, a, kind, eps, work, atom)
            w = work[5][s] * work[0][s, a]
            for j in range(len(theta)):
                out[j] += w * atom[j]


@njit(cache=True)
def near_other_sink(
    x, features, transition, reward, initial, gamma, kind, eps, unit, work, h, atom
):
    """A small Newton correction and a Hurwitz local Jacobian identify a second sink."""
    delta = 1e-5 * unit
    jac = np.empty((2, 2))
    plus, minus, offset = x.copy(), x.copy(), x.copy()
    for j in range(2):
        offset[j] = x[j] + delta
        field(offset, features, transition, reward, initial, gamma, kind, eps, work, plus, atom)
        offset[j] = x[j] - delta
        field(offset, features, transition, reward, initial, gamma, kind, eps, work, minus, atom)
        offset[j] = x[j]
        for k in range(2):
            jac[k, j] = (plus[k] - minus[k]) / (2 * delta)
    a, b, c, d = jac[0, 0], jac[0, 1], jac[1, 0], jac[1, 1]
    det = a * d - b * c
    if a + d >= -1e-8 or det <= 1e-14:
        return False
    correction = math.hypot(d * h[0] - b * h[1], a * h[1] - c * h[0]) / det
    return correction < 1e-5 * unit


@njit(cache=True)
def ray_flow(start, root, features, transition, reward, initial, gamma, kind, eps, unit):
    """Rescaled Heun path: 1 target, -2 other local sink, -1 distant exit, 0 unresolved."""
    x = start.copy()
    y = x.copy()
    h, g, atom = x.copy(), x.copy(), x.copy()
    work = workspace(features)
    for i in range(6000):
        dist = math.hypot(x[0] - root[0], x[1] - root[1])
        if dist < 1e-3 * unit:
            return 1
        if dist > 64 * unit:
            return -1
        field(x, features, transition, reward, initial, gamma, kind, eps, work, h, atom)
        norm = math.hypot(h[0], h[1])
        if norm < 1e-5 and (i % 32 == 0 or norm < 1e-16):
            if near_other_sink(
                x, features, transition, reward, initial, gamma, kind, eps, unit, work, h, atom
            ):
                return -2
        if norm < 1e-16:
            return 0
        # Bound predictor displacement, and halve it when local curvature is appreciable.
        step = min(0.16 * unit, 0.22 * dist) / norm
        for _retry in range(25):
            y[:] = x + step * h
            field(y, features, transition, reward, initial, gamma, kind, eps, work, g, atom)
            if math.hypot(g[0] - h[0], g[1] - h[1]) <= 0.45 * norm:
                break
            step *= 0.5
        else:
            return 0
        x += 0.5 * step * (h + g)
    return 0


@njit(cache=True)
def trajectory(
    start, root, features, transition, reward, initial, gamma, kind, eps, uniforms, schedule, radius
):
    """Follow every draw through T and record the first exit from the observation ball."""
    x = start.copy()
    work = workspace(features)
    atom = x.copy()
    ns, na = reward.shape
    end = len(uniforms) + 1
    ball_exit = end
    for t in range(len(uniforms)):
        prepare(x, features, transition, reward, initial, gamma, work)
        q = uniforms[t]
        idx = 0
        while idx < ns * na - 1:
            s, a = idx // na, idx % na
            q -= work[5][s] * work[0][s, a]
            if q <= 0:
                break
            idx += 1
        update(idx // na, idx % na, kind, eps, work, atom)
        dist2 = 0.0
        for j in range(len(x)):
            x[j] += schedule[t] * atom[j]
            dist2 += (x[j] - root[j]) ** 2
        if dist2 >= radius**2 and ball_exit == end:
            ball_exit = t + 1
    jfinal = prepare(x, features, transition, reward, initial, gamma, work)
    return x, jfinal, ball_exit
