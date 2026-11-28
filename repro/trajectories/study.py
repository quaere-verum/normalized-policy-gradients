"""Select equilibria, calibrate steps, and simulate paired occupancy draws."""

import json

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import brentq
from scipy.special import logsumexp

from repro.model import Evaluation, generate, linear_field
from . import kernel
from .basin import planar_basin, scalar_basin

NORMALIZERS = ("sample_score", "state_trace")
FAMILIES = ("shared1", "shared2")
T, REPS, MASTER_SEED = 20_000, 32, 38172416
SCHEDULE_SCALE = 500
SCHEDULE_EXPONENT = 0.75
TARGET_RATIOS = {"constant": 0.1, "diminishing": 0.15}
RULES = ("normalized", "pg", "sampled_natural_pg")


def atoms(e, kind, epsilon):
    if kind == 0:
        u = e.x / ((e.score**2).sum(axis=-1, keepdims=True) + epsilon)
    elif kind == 1:
        u = e.x / (np.trace(e.fs, axis1=1, axis2=2)[:, None, None] + epsilon)
    elif kind == 2:
        u = e.x
    else:
        u = e.x @ np.linalg.pinv(e.f, hermitian=True, rcond=1e-12)
    return u.reshape(-1, len(e.theta))


def exact_state_kl(e, u):
    """Compute every atom's KL at every state, retaining small positive KL."""
    shift = np.einsum("ni,sai->nsa", u.reshape(-1, e.grad.size), e.score)
    shift -= (e.p * shift).sum(axis=2, keepdims=True)
    kl = logsumexp(e.logp + shift, axis=2) - (e.p * shift).sum(axis=2)
    small = np.max(abs(shift), axis=2) < 0.25
    t = shift[small]
    p = np.broadcast_to(e.p, shift.shape)[small]
    # exp(t)-1-t has a double zero. Evaluate its series near zero.
    remainder = np.expm1(t) - t
    tiny = abs(t) < 1e-3
    v = t[tiny]
    remainder[tiny] = v * v * (0.5 + v * (1 / 6 + v * (1 / 24 + v * (1 / 120 + v / 720))))
    kl[small] = np.log1p((p * remainder).sum(axis=1))
    return kl


def exact_kl(e, updates, eta):
    return float(e.w @ (exact_state_kl(e, updates * eta) @ e.d))


def match_kl(e, updates, target):
    if target <= 0:
        raise ValueError("zero initial KL")
    energy = e.w @ np.einsum("ni,ij,nj->n", updates, e.f, updates)
    hi = np.sqrt(2 * target / energy)
    for _ in range(80):
        if exact_kl(e, updates, hi) >= target:
            fraction = brentq(
                lambda z: exact_kl(e, updates, z * hi) / target - 1.0,
                0.0,
                1.0,
                xtol=1e-14,
                rtol=2e-14,
            )
            return hi * fraction
        hi *= 2
    raise ArithmeticError("exact KL match is unbracketed")


def calibrate(h, noise, radius, ratio):
    eig = np.linalg.eigvals(h)
    if eig.real.max() >= 0:
        raise ValueError("attracting Jacobian required")
    limit = np.min(-2 * eig.real / np.abs(eig) ** 2)

    # Rescale the discrete equation by eta to avoid I - (I+eta*H)^2 cancellation.
    # H S + S H' + eta H S H' = -eta Xi, with S the discrete stationary covariance.
    def error(fraction):
        if fraction == 0.0:
            return -1.0
        eta = fraction * limit
        operator = np.kron(np.eye(len(h)), h) + np.kron(h, np.eye(len(h))) + eta * np.kron(h, h)
        cov = np.linalg.solve(operator, -eta * noise.ravel()).reshape(h.shape)
        return np.trace(cov) / (radius * ratio) ** 2 - 1.0

    fraction = brentq(error, 0.0, 1.0 - 1e-11, xtol=1e-25, rtol=1e-14)
    eta = fraction * limit
    independent = solve_discrete_lyapunov(np.eye(len(h)) + eta * h, eta**2 * noise)
    if not np.isclose(np.sqrt(np.trace(independent)) / radius, ratio, rtol=1e-5):
        raise ArithmeticError("discrete Lyapunov target mismatch")
    return float(eta)


def select(rows):
    """Target quartet centers of the ordered abscissae with one root per MDP per cell."""
    pool = {}
    for cell in [(f, n) for f in FAMILIES for n in NORMALIZERS]:
        candidates = [
            r for r in rows if (r["sharing"], r["method"]) == cell and int(r["certified"])
        ]
        pool[cell] = sorted(
            candidates,
            key=lambda r: (
                float(r["spectral_abscissa"]),
                int(r["seed"]),
                float(r["concentration"]),
            ),
        )
    cells = sorted(pool, key=lambda c: (len({int(r["seed"]) for r in pool[c]}), c))
    chosen, used = [], set()
    for cell in cells:
        candidates = pool[cell]
        distinct_mdps = {int(row["seed"]) for row in candidates}
        count = min(4, len(distinct_mdps))
        used_here = set()
        for quartile in range(count):
            quantile = (quartile + 0.5) / count
            target = quantile * (len(candidates) - 1)
            available = [i for i, row in enumerate(candidates) if int(row["seed"]) not in used_here]
            position = min(
                available, key=lambda i: (int(candidates[i]["seed"]) in used, abs(i - target), i)
            )
            row = candidates[position]
            seed = int(row["seed"])
            concentration = float(row["concentration"])
            used.add(seed)
            used_here.add(seed)
            chosen.append(
                dict(
                    seed=seed,
                    sharing=cell[0],
                    method=cell[1],
                    concentration=concentration,
                    theta_star=json.loads(row["theta_star"]),
                    epsilon=float(row["epsilon"]),
                    spectral_abscissa=float(row["spectral_abscissa"]),
                    rank=position + 1,
                    target_quantile=quantile,
                    case_id=f"{seed}_{cell[0]}_{cell[1]}_c{concentration:g}",
                )
            )
    return chosen


def geometry(case, geom=None):
    p, unit, _ = generate(case["seed"], case["sharing"])
    root = np.asarray(case["theta_star"])
    kind = NORMALIZERS.index(case["method"])
    eps = case["epsilon"]
    if not np.isclose(
        eps, 1e-3 * Evaluation(p, unit * case["concentration"]).f.trace(), rtol=1e-10, atol=0.0
    ):
        raise ValueError("incorrect fixed primary regularizer")
    e = Evaluation(p, root)
    u = atoms(e, kind, eps)
    h = e.w @ u
    if np.linalg.norm(h) >= 1e-12 or np.linalg.matrix_rank(e.f) != len(root):
        raise ValueError(
            "selected root does not satisfy the independent Bellman or full-rank check"
        )
    deriv = linear_field(p, root, ("sample", "state")[kind], eps).H @ p.reward.ravel()
    abscissa = np.linalg.eigvals(deriv).real.max()
    if abs(abscissa - case["spectral_abscissa"]) > 1e-7:
        raise ValueError("analytical Jacobian disagreement")
    if geom is None:
        boundary = scalar_basin if len(root) == 1 else planar_basin
        result = boundary(p, root, kind, eps)
        geom = dict(
            r=0.75 * result["working_radius"],
            ray=result["ray"],
            radius_source=result["radius_source"],
        )
    r = geom["r"]
    noise = ((u - h).T * e.w) @ (u - h)
    plans = {}
    for schedule, sigma in TARGET_RATIOS.items():
        eta = calibrate(deriv, noise, r, sigma)
        for start_label in ("root", "offset"):
            x = root if start_label == "root" else root + 0.5 * r * np.asarray(geom["ray"])
            ev = Evaluation(p, x)
            target = exact_kl(ev, atoms(ev, kind, eps), eta)
            etas = [eta] + [match_kl(ev, atoms(ev, k, eps), target) for k in (2, 3)]
            kls = [exact_kl(ev, atoms(ev, k, eps), step) for k, step in zip((kind, 2, 3), etas)]
            if not np.allclose(kls, target, atol=0, rtol=2e-9):
                raise ArithmeticError("expected exact KL mismatch")
            plans[schedule + "_" + start_label] = dict(
                x=x.tolist(), eta=etas, kl=kls, j0=ev.j, target_ratio=sigma
            )
    return dict(**case, **geom, H=deriv.tolist(), noise_cov=noise.tolist(), plans=plans)


def simulate(spec, schedule, start, steps, replicates):
    """Use one independent stream per replicate and share it across its three methods."""
    problem, _, _ = generate(spec["seed"], spec["sharing"])
    inputs = kernel.inputs(problem)
    root = np.asarray(spec["theta_star"])
    kind = NORMALIZERS.index(spec["method"])
    plan = spec["plans"][f"{schedule}_{start}"]
    decay = (
        np.ones(steps)
        if schedule == "constant"
        else (1 + np.arange(steps) / SCHEDULE_SCALE) ** -SCHEDULE_EXPONENT
    )
    rates = [first * decay for first in plan["eta"]]
    records = []
    for replicate in range(replicates):
        key = [
            MASTER_SEED,
            spec["seed"],
            len(root),
            kind,
            int(spec["concentration"]),
            int(schedule == "constant"),
            int(start == "root"),
            replicate,
        ]
        draws = np.random.default_rng(np.random.SeedSequence(key)).random(steps)
        for method, index, rate in zip(RULES, (kind, 2, 3), rates):
            terminal, value, first_exit = kernel.trajectory(
                np.asarray(plan["x"]), root, *inputs, index, spec["epsilon"], draws, rate, spec["r"]
            )
            if not np.isfinite(terminal).all() or not np.isfinite(value):
                raise FloatingPointError((spec["case_id"], schedule, start, replicate, method))
            records.append(
                dict(
                    case_id=spec["case_id"],
                    schedule=schedule,
                    start=start,
                    replicate=replicate,
                    method=method,
                    theta_terminal=json.dumps(terminal.tolist()),
                    J_terminal=value,
                    first_neighborhood_exit=first_exit,
                )
            )
    return records
