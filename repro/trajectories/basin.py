"""Scalar basin isolation with outward-rounded intervals, and coarse 2D ray shooting."""

import math
from time import perf_counter

import numpy as np
from mpmath import iv
from scipy.optimize import brentq

from repro.model import log_policy
from .kernel import inputs, ray_flow


class Dual:
    """Propagate interval values and first derivatives through the scalar Bellman solve."""

    def __init__(self, value, derivative=0):
        self.v, self.d = iv.mpf(value), iv.mpf(derivative)

    def __add__(self, other):
        if isinstance(other, Dual):
            return Dual(self.v + other.v, self.d + other.d)
        return Dual(self.v + other, self.d)

    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.v, -self.d)

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        if isinstance(other, Dual):
            return Dual(self.v * other.v, self.d * other.v + self.v * other.d)
        return Dual(self.v * other, self.d * other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, Dual):
            val = self.v / other.v
            return Dual(val, (self.d - val * other.d) / other.v)
        return Dual(self.v / other, self.d / other)

    def exp(self):
        val = iv.exp(self.v)
        return Dual(val, val * self.d)

    def square(self):
        return Dual(self.v**2, 2 * self.v * self.d)


def sign(x):
    return 1 if x.a > 0 else (-1 if x.b < 0 else 0)


def lufactor(matrix):
    """Interval enclosures, with positive pivots required for the real M-matrix."""
    for i in range(len(matrix)):
        pivot = matrix[i][i]
        if sign(pivot.v if isinstance(pivot, Dual) else pivot) != 1:
            raise ArithmeticError("wide interval pivot")
        for k in range(i + 1, len(matrix)):
            m = matrix[k][i] / pivot
            matrix[k][i] = m
            for j in range(i + 1, len(matrix)):
                matrix[k][j] = matrix[k][j] - m * matrix[i][j]
    return matrix


def lusolve(lu, rhs):
    x = list(rhs)
    for i in range(len(x)):
        for j in range(i):
            x[i] -= lu[i][j] * x[j]
    for i in range(len(x) - 1, -1, -1):
        for j in range(i + 1, len(x)):
            x[i] -= lu[i][j] * x[j]
        x[i] = x[i] / lu[i][i]
    return x


class ScalarField:
    def __init__(self, p, kind, eps):
        if eps <= 0:
            raise ValueError("ordinary confirmation requires a fixed, positive epsilon")
        self.p, self.kind, self.eps = p, kind, eps
        self.calls = 0
        self.last_report = perf_counter()
        self.f = [[iv.mpf(float(v)) for v in row] for row in p.features[:, :, 0]]
        self.r = p.reward.tolist()
        self.trans = p.transition.tolist()
        self.gaps = {}
        for side in (-1, 1):
            modal = (side * p.features[:, :, 0]).argmax(axis=1)
            gaps = [[(row[smax] - f) * side for f in row] for row, smax in zip(self.f, modal)]
            smallest = min(gap for row in gaps for gap in row if gap.a > 0)
            self.gaps[side] = modal, gaps, smallest

    def enclose(self, lo, hi, derivative=False):
        """Enclose h(theta) / exp(-smallest_gap * side * theta), including either tail.

        Relative-to-mode scores and advantages avoid subtracting asymptotically equal
        quantities. The positive exponential factor preserves every zero and its sign.
        """
        self.calls += 1
        if perf_counter() - self.last_report > 30:
            print(
                f"Scalar interval isolation: {self.calls} boxes evaluated; checking "
                f"[{lo:.5g}, {hi:.5g}]",
                flush=True,
            )
            self.last_report = perf_counter()
        side = -1 if hi <= 0 or (lo < 0 and -lo > hi) else 1
        modal, gaps, delta = self.gaps[side]
        t = iv.mpf([lo, hi]) * side
        if derivative:
            t = Dual(t, side)

        def weight(gap):
            if gap.a == 0 and gap.b == 0:
                return Dual(1) if derivative else iv.mpf(1)
            x = t * (-gap)
            return x.exp() if derivative else iv.exp(x)

        ns, na = self.p.reward.shape
        prob, scaled = [], []
        for s, row in enumerate(gaps):
            raw = [weight(gap) for gap in row]
            z = sum(raw)
            prob.append([v / z for v in raw])
            scaled.append(
                [None if a == modal[s] else weight(gap - delta) / z for a, gap in enumerate(row)]
            )
        gamma = self.p.gamma
        system, avg_reward = [], []
        for s in range(ns):
            trans = self.trans[s]
            system.append(
                [
                    int(s == k) - gamma * sum(prob[s][a] * trans[a][k] for a in range(na))
                    for k in range(ns)
                ]
            )
            avg_reward.append(sum(prob[s][a] * self.r[s][a] for a in range(na)))
        lu = lufactor(system)
        value = lusolve(lu, avg_reward)
        local = []
        for s in range(ns):
            top = modal[s]
            df = [v - self.f[s][top] for v in self.f[s]]
            mean_f = sum(prob[s][a] * df[a] for a in range(na))
            score = [float(0) - mean_f + x for x in df]
            dq = []
            for a in range(na):
                diff = sum(
                    value[k] * (iv.mpf(self.trans[s][a][k]) - self.trans[s][top][k])
                    for k in range(ns)
                )
                dq.append(diff * gamma + (iv.mpf(self.r[s][a]) - self.r[s][top]))
            mean_q = sum(prob[s][a] * dq[a] for a in range(na))
            sq = [v.square() if derivative else v ** 2 for v in score]
            den = sq if self.kind == 0 else [sum(prob[s][a] * sq[a] for a in range(na))] * na
            b = 0
            for a in range(na):
                if a == top:
                    # The modal score itself carries one common exponential factor.
                    sg = -sum(scaled[s][j] * df[j] for j in range(na) if j != top)
                    weighted_score = prob[s][a] * sg
                else:
                    weighted_score = scaled[s][a] * score[a]
                b += weighted_score * (dq[a] - mean_q) / (den[a] + self.eps)
            local.append(b)
        field_value = lusolve(lu, local)
        return sum(field_value[s] * float(self.p.initial[s]) for s in range(ns)) * (1 - gamma)


def isolate_side(field, start, direction, unit):
    """Search contiguous boxes in order, proving absence or isolating the first root."""

    def interval(a, b):
        return tuple(sorted((start + direction * a, start + direction * b)))

    def bracket(a, b, first_sign):
        while b - a > 4e-12 * max(1.0, abs(start + direction * a)):
            mid = (a + b) / 2
            mark = sign(field.enclose(*interval(mid, mid)))
            if mark == 0:
                raise ArithmeticError("cannot separate a root from bisection endpoint")
            if mark == first_sign:
                a = mid
            else:
                b = mid
        return start + direction * (a + b) / 2

    def first(a, b):
        try:
            area = field.enclose(*interval(a, b))
            if sign(area):
                return None
            derivative = field.enclose(*interval(a, b), derivative=True).d
            if sign(derivative):
                left_sign = sign(field.enclose(*interval(a, a)))
                right_sign = sign(field.enclose(*interval(b, b)))
                if left_sign and right_sign:
                    if left_sign == right_sign:
                        return None
                    return bracket(a, b, left_sign)
        except ArithmeticError:
            pass
        if b - a < 1e-11 * unit:
            raise ArithmeticError(f"unable to resolve scalar basin interval {interval(a,b)}")
        mid = 0.5 * (a + b)
        left_root = first(a, mid)
        return left_root if left_root is not None else first(mid, b)

    center = 1e-4 * unit
    for _ in range(20):
        c = field.enclose(start - center, start + center, derivative=True)
        if (
            sign(c.d)
            and sign(field.enclose(start - center, start - center)) == 1
            and sign(field.enclose(start + center, start + center)) == -1
        ):
            break
        center *= 0.5
    else:
        raise ArithmeticError("could not isolate target root")
    a, b = center, 0.2 * unit
    for _ in range(36):
        root = first(a, b)
        if root is not None:
            return root
        endpoint = start + direction * b
        if direction * endpoint > 0 and b > unit:
            tail = (endpoint, math.inf) if direction == 1 else (-math.inf, endpoint)
            try:
                if sign(field.enclose(*tail)):
                    return direction * math.inf
            except ArithmeticError:
                pass
        a, b = b, 2 * b
    raise ArithmeticError("unable to certify entire scalar tail")


def scalar_basin(p, theta, kind, eps):
    iv.dps = 35
    unit = 1 / np.ptp(p.features[:, :, 0], axis=1).max()
    field = ScalarField(p, kind, eps)
    center = theta.item()
    left = isolate_side(field, center, -1, unit)
    right = isolate_side(field, center, 1, unit)
    radius, direction = min((center - left, -1), (right - center, 1))
    source = "isolated_roots"
    if not np.isfinite(radius):

        def cutoff(direction):
            def fn(r):
                return log_policy(p, theta + direction * r).min() - math.log(1e-6)

            hi = unit
            while fn(hi) > 0:
                hi *= 2
            return brentq(fn, 0.0, hi)

        radius, direction = min((cutoff(s), s) for s in (-1, 1))
        source = "whole_line_interior_cutoff_proxy"
    return dict(working_radius=radius, ray=[direction], radius_source=source)


def planar_basin(p, theta, kind, eps, nrays=24):
    edges = p.features[:, :, None, :] - p.features[:, None, :, :]
    unit = 1 / np.linalg.norm(edges, axis=-1).max()
    inside, status = [], []
    angles = 2 * np.pi * np.arange(nrays) / nrays
    rays = np.column_stack([np.cos(angles), np.sin(angles)])
    for ray in rays:

        def cls(r):
            return ray_flow(theta + r * ray, theta, *inputs(p), kind, eps, unit)

        last, tag = 0.0, "tested_to_cap"
        for radius in unit * np.geomspace(0.015625, 32.0, 23):
            label = cls(radius)
            if label == 1:
                last = radius
                continue
            labels = {-2: "other_sink", -1: "distant_exit", 0: "unresolved"}
            tag = labels[label]
            hi, lo = radius, last
            # Bracket the edge of the connected returning segment on this ray.
            for _ in range(9):
                mid = 0.5 * (lo + hi)
                label_mid = cls(mid)
                if label_mid == 1:
                    lo = mid
                else:
                    hi = mid
                    tag = labels[label_mid]
            last = lo
            break
        inside.append(last)
        status.append(tag)
    i = int(np.argmin(inside))
    source = (
        "radial_boundary"
        if status[i] in ("distant_exit", "other_sink")
        else "radial_" + status[i] + "_proxy"
    )
    if inside[i] <= 0:
        raise ArithmeticError("no positive returning segment on a ray")
    return dict(working_radius=inside[i], ray=rays[i].tolist(), radius_source=source)
