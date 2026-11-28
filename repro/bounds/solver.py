"""Clarabel reward-box and expected-KL program in fixed-gradient advantage coordinates."""

from dataclasses import dataclass

import clarabel as cl
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import logsumexp


@dataclass
class Endpoint:
    advantage: np.ndarray
    potential: np.ndarray
    primal: float
    dual: float


def settings():
    s = cl.DefaultSettings()
    s.verbose = False
    s.tol_gap_abs = s.tol_gap_rel = s.tol_feas = 3e-10
    s.tol_infeas_abs = s.tol_infeas_rel = 3e-10
    s.reduced_tol_gap_abs = s.reduced_tol_gap_rel = s.reduced_tol_feas = 1e-8
    s.max_threads = 1
    s.max_iter = 160
    return s


def optimize(g, eta, cap, budget, value):
    a = g.case.obs
    if g.constant or g.k == 0:
        return Endpoint(a, value, g.progress, g.progress)
    X = np.pad(g.B, ((0, 0), (0, g.ns)))
    H = np.column_stack((g.B, g.case.potential))
    nq = X.shape[1]
    ii, ss = np.nonzero(np.ptp(g.direction, axis=-1) > 0)
    pairs, na = len(ii), g.na
    nexp = pairs * na
    size = nq + pairs + nexp
    part = nq + np.arange(pairs)
    prob = nq + pairs + np.arange(nexp)
    tilt = eta * g.direction[ii, ss].ravel()
    atoms = np.repeat(ii, na)
    boxes = sparse.hstack([np.vstack((H, -H)), sparse.csc_matrix((2 * g.n, size - nq))])
    weights = g.case.w[ii] * g.case.d[ss]
    cost = sparse.coo_matrix((weights / budget, (np.zeros(pairs, int), part)), shape=(1, size))
    pool = sparse.coo_matrix(
        (g.case.p[ss].ravel(), (np.repeat(np.arange(pairs), na), prob)), shape=(pairs, size)
    )
    xblock = sparse.coo_matrix(-tilt[:, None] * X[atoms])
    exponent = np.arange(nexp)
    rows = np.r_[3 * xblock.row, 3 * exponent, 3 * exponent + 2]
    cols = np.r_[xblock.col, np.repeat(part, na), prob]
    vals = np.r_[xblock.data, np.ones(nexp), -np.ones(nexp)]
    expmat = sparse.coo_matrix((vals, (rows, cols)), shape=(3 * nexp, size))
    exprhs = np.column_stack((tilt * a[atoms], np.ones(nexp), np.zeros(nexp))).ravel()
    matrix = sparse.vstack([boxes, pool, cost, expmat], format="csc")
    rhs = np.r_[cap - a, cap + a, np.ones(pairs + 1), exprhs]
    cones = [cl.NonnegativeConeT(2 * g.n + pairs + 1)] + [cl.ExponentialConeT()] * nexp
    scale = max(np.linalg.norm(g.lin), abs(g.progress), 1e-30)
    obj = np.zeros(size)
    obj[: g.k] = g.lin / scale
    sol = cl.DefaultSolver(
        sparse.csc_matrix((size, size)), obj, matrix, rhs, cones, settings()
    ).solve()
    x = np.asarray(sol.x[:nq])
    candidate = a + X @ x
    phi = x[g.k :]
    dual = g.progress + scale * sol.obj_val_dual
    primal = g.c @ candidate
    if (
        str(sol.status) in ("Solved", "AlmostSolved", "InsufficientProgress", "MaxIterations")
        and max(sol.r_prim, sol.r_dual) <= 1e-8
        and residual(g, candidate, phi, eta, cap, budget) <= 1e-8
        and abs(primal - dual) <= 1e-8 * max(1.0, abs(primal))
    ):
        return Endpoint(candidate, phi, primal, dual)
    # Smooth primal refinement and a global dual from supporting LPs, as for
    # numerically marginal exponential-cone solves in the original experiment.
    x0 = x if np.isfinite(x).all() else np.r_[np.zeros(g.k), value]
    return refine(g, eta, cap, budget, X, H, x0, scale)


def residual(g, a, phi, eta, cap, budget):
    return max(
        0.0,
        np.abs(g.eq @ (a - g.case.obs)).max(),
        np.abs(a + g.case.potential @ phi).max() - cap,
        g.kl(a, eta) - budget,
    )


def refine(g, eta, cap, budget, X, H, x0, scale):
    a = g.case.obs

    def atom(candidate):
        tilt = g.logp + g.direction * (eta * candidate)[:, None, None]
        logz = logsumexp(tilt, axis=-1)
        prob = np.exp(tilt - logz[:, :, None])
        charge = g.case.w * (logz @ g.case.d) / budget
        slopes = (g.case.w * eta / budget) * ((prob * g.direction).sum(axis=-1) @ g.case.d)
        return charge, slopes

    matrix = np.vstack([H, -H])
    rhs = np.r_[cap - a, cap + a]
    linear = g.c @ X / scale
    constraints = [
        dict(type="ineq", fun=lambda x: rhs - matrix @ x, jac=lambda x: -matrix),
        dict(
            type="ineq",
            fun=lambda x: 1 - atom(a + X @ x)[0].sum(),
            jac=lambda x: -atom(a + X @ x)[1] @ X,
        ),
    ]
    sol = minimize(
        lambda x: (linear @ x, linear),
        x0,
        jac=True,
        constraints=constraints,
        method="SLSQP",
        options={"ftol": 2e-13, "maxiter": 120},
    )
    candidate = a + X @ sol.x
    phi = sol.x[g.k :]
    primal = g.c @ candidate
    if residual(g, candidate, phi, eta, cap, budget) > 1e-8:
        raise ArithmeticError("Refined reward violates its KL, reward, or gradient constraint")
    # Lower-bound every convex log-partition coordinate by supporting planes.
    planes = [
        np.pad(matrix, ((0, 0), (0, g.n))),
        np.r_[np.zeros(X.shape[1]), np.ones(g.n)][None, :],
    ]
    bounds = [rhs, [1.0]]

    def cut(at):
        vals, slopes = atom(at)
        planes.append(np.column_stack([slopes[:, None] * X, -np.eye(g.n)]))
        bounds.append(-vals + slopes * (at - a))

    width = np.maximum(abs(candidate), g.l2)
    for fraction in (0.0, -1e-4, 1e-4, -0.02, 0.02, -2.0, 2.0):
        cut(candidate + fraction * width)
    cut(np.zeros(g.n))
    coef = np.r_[linear, np.zeros(g.n)]
    opts = settings()
    opts.static_regularization_constant = 1e-10
    for _ in range(24):
        support = sparse.csc_matrix(np.vstack(planes))
        upper = np.concatenate(bounds)
        lp = cl.DefaultSolver(
            sparse.csc_matrix((len(coef), len(coef))),
            coef,
            support,
            upper,
            [cl.NonnegativeConeT(len(upper))],
            opts,
        ).solve()
        dual = g.progress + scale * lp.obj_val_dual
        if max(lp.r_prim, lp.r_dual) <= 1e-8 and abs(primal - dual) <= 1e-8 * max(1.0, abs(primal)):
            return Endpoint(candidate, phi, primal, dual)
        at = a + X @ np.asarray(lp.x[: X.shape[1]])
        if not np.isfinite(at).all():
            break
        cut(at)
    raise ArithmeticError(
        "Could not verify the lower endpoint at the specified primal-dual tolerance"
    )
