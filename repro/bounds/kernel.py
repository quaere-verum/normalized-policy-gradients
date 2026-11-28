"""Compiled finite-state updates for the four constructed examples (at most two states, four actions and two parameters)."""

import numpy as np

from numba import njit


@njit
def atoms(theta, features, trans, mu0, gamma, reward, kind, eps, prob, dirs):
    """Fill the exact atoms. Differences relative to the modal action protect concentrated scores."""

    ns, na, nd = features.shape

    p = np.empty((2, 4))

    logits = np.empty((2, 4))

    ds = np.zeros(2)

    meanp = np.zeros(2)

    meanr = np.zeros(2)

    maxidx = np.zeros(2, np.int64)

    local_trace = np.zeros(2)

    gg = np.zeros((2, 4, 2))

    aa = np.zeros((2, 4))

    for s in range(ns):

        im = 0

        for a in range(na):

            v = theta[0] * features[s, a, 0]

            if nd == 2:

                v += theta[1] * features[s, a, 1]

            logits[s, a] = v

            if v > logits[s, im]:

                im = a

        maxidx[s] = im

        total = 0.0

        for a in range(na):

            p[s, a] = np.exp(logits[s, a] - logits[s, im])

            total += p[s, a]

        for a in range(na):

            p[s, a] /= total

            meanp[s] += p[s, a] * trans[s, a, 0]

            meanr[s] += p[s, a] * reward[s, a]

    dv = 0.0

    if ns == 2:

        den = 1.0 - gamma * (meanp[0] - meanp[1])

        dv = (meanr[0] - meanr[1]) / den

        ds[0] = ((1 - gamma) * mu0[0] + gamma * meanp[1]) / den

        ds[1] = ((1 - gamma) * mu0[1] + gamma * (1 - meanp[0])) / den

    else:

        ds[0] = 1.0

    for s in range(ns):

        im = maxidx[s]

        mg0 = 0.0

        mg1 = 0.0

        mq = 0.0

        for a in range(na):

            gg[s, a, 0] = features[s, a, 0] - features[s, im, 0]

            mg0 += p[s, a] * gg[s, a, 0]

            if nd == 2:

                gg[s, a, 1] = features[s, a, 1] - features[s, im, 1]

                mg1 += p[s, a] * gg[s, a, 1]

            aa[s, a] = (
                reward[s, a] - reward[s, im] + gamma * (trans[s, a, 0] - trans[s, im, 0]) * dv
            )

            mq += p[s, a] * aa[s, a]

        for a in range(na):

            g0 = gg[s, a, 0] - mg0

            g1 = gg[s, a, 1] - mg1

            gg[s, a, 0] = g0

            gg[s, a, 1] = g1

            aa[s, a] -= mq

            prob[s * na + a] = p[s, a] * ds[s]

            local_trace[s] += p[s, a] * (g0 * g0 + g1 * g1)

    for s in range(ns):

        for a in range(na):

            i = s * na + a

            g0 = gg[s, a, 0]

            g1 = gg[s, a, 1]

            A = aa[s, a]

            den = 1.0

            if kind == 0:  # sampled-score normalization

                if eps == 0.0 and a == maxidx[s] and p[s, a] > 0.999999:

                    # Exact cancellation of the common tiny probability scale in A*g/||g||^2.

                    top = -np.inf

                    for j in range(na):

                        if j != a:

                            top = max(top, logits[s, j])

                    A = 0.0

                    g0 = 0.0

                    g1 = 0.0

                    for j in range(na):

                        if j != a:

                            w = np.exp(logits[s, j] - top)

                            A += w * (
                                reward[s, a]
                                - reward[s, j]
                                + gamma * (trans[s, a, 0] - trans[s, j, 0]) * dv
                            )

                            g0 += w * (features[s, a, 0] - features[s, j, 0])

                            if nd == 2:

                                g1 += w * (features[s, a, 1] - features[s, j, 1])

                den = g0 * g0 + g1 * g1 + eps

            elif kind == 1:  # state-trace normalization

                den = local_trace[s] + eps

            dirs[i, 0] = A * (g0 / den) if den > 0 else 0.0

            if nd == 2:

                dirs[i, 1] = A * (g1 / den) if den > 0 else 0.0

    return ds[0] * meanr[0] + ds[1] * meanr[1]


@njit
def field(theta, features, trans, mu0, gamma, reward, kind, eps):

    n = reward.size

    d = len(theta)

    prob = np.empty(n)

    directions = np.empty((n, d))

    j = atoms(theta, features, trans, mu0, gamma, reward, kind, eps, prob, directions)

    h = np.zeros(d)

    for i in range(n):

        for k in range(d):

            h[k] += prob[i] * directions[i, k]

    return h, j


@njit
def portrait(points, t0, pf, trans, mu, gamma, rr, kind, eps, max_iter=3000, step=0.08):
    """Sign-preserving time rescaling limits distance per Heun step away from the root."""

    out = np.zeros(len(points), np.int8)

    for i in range(len(points)):

        t = points[i].copy()

        for _ in range(max_iter):

            dist = np.linalg.norm(t - t0)

            if dist < 0.012:

                out[i] = 1

                break

            if dist > 30.0:

                out[i] = -1

                break

            h, _ = field(t, pf, trans, mu, gamma, rr, kind, eps)

            dh = np.linalg.norm(h)

            if dh < 1e-12:

                break

            speed = min(step, 0.12 * max(dist, 0.01))

            a = min(10.0, speed / dh)

            k, _ = field(t + a * h, pf, trans, mu, gamma, rr, kind, eps)

            # A smaller displacement than Euler near a strong change of direction.

            t += 0.5 * a * (h + k)

    return out


@njit
def trajectory(
    theta, features, transitions, initial, gamma, reward, kind, eps, step, steps, seed, radius
):
    """First exit and survivor covariance sufficient statistics on the original seeded draw stream."""

    np.random.seed(seed)

    t = theta.copy()

    n, dimension = reward.size, len(theta)

    weights = np.empty(n)

    updates = np.empty((n, dimension))

    exit_time = steps + 1

    mean = np.zeros(dimension)

    second = np.zeros(dimension)

    count = 0

    for i in range(steps):

        atoms(t, features, transitions, initial, gamma, reward, kind, eps, weights, updates)

        quantile = np.random.random()

        ix = 0

        total = weights[0]

        while ix < n - 1 and quantile > total:

            ix += 1

            total += weights[ix]

        for j in range(dimension):

            t[j] += step * updates[ix, j]

        if exit_time == steps + 1 and np.linalg.norm(t - theta) >= radius:

            exit_time = i + 1

        if i >= steps // 2:

            displacement = t - theta

            count += 1

            for j in range(dimension):

                mean[j] += displacement[j]

                second[j] += displacement[j] * displacement[j]

    return exit_time, mean / count, second.sum() / count
