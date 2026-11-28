"""Mean-field integration, root refinement and forward-continuation protocol."""

import json
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from .flow_math import METHOD_IDS, bellman_field, certify

HORIZON = 2000.0


@dataclass
class Trajectory:
    x: np.ndarray
    event: str
    values: tuple


def integrate(case, method, epsilon):
    args = (*case.args(), METHOD_IDS[method], epsilon)
    x0 = case.x0
    unregularized = epsilon == 0 and method != "pg"
    names = ["stalled", "boundary", "displacement"]
    if unregularized:
        names.append("denominator_singularity")
    left, right = -np.inf, np.inf
    if unregularized and method == "sample_score" and len(x0) == 1:
        # In one dimension each local score phi_a - E_pi phi is decreasing in theta.
        # Isolate the nearest threshold on each side so no long solver step can skip a pole.
        for features in case.reduced.features[:, :, 0]:

            def mean(x):
                logits = x * features
                weights = np.exp(logits - logits.max())
                return weights @ features / weights.sum()

            x = float(x0[0])
            baseline = mean(x)
            for feature in features:
                score = feature - baseline
                if abs(score) <= 1e-4:
                    continue  # The initial-margin check below records immediate termination.
                target = feature - np.sign(score) * 1e-4
                if score > 0 and mean(x + 50.0) >= target:
                    right = min(right, brentq(lambda t: mean(t) - target, x, x + 50.0))
                if score < 0 and mean(x - 50.0) <= target:
                    left = max(left, brentq(lambda t: mean(t) - target, x - 50.0, x))

    def margins(y, result):
        h, _, min_p, min_g, min_trace = result
        m = [np.linalg.norm(h) / 1e-9 - 1, min_p / 1e-10 - 1, 1 - np.linalg.norm(y - x0) / 50.0]
        if unregularized:
            denom = min_g if method == "sample_score" else min_trace
            m.append(min(denom / 1e-4 - 1, y[0] - left, right - y[0]))
        return m

    # Keep separate event channels. A stiff zero can make the h-norm margin much
    # larger than a nearby score's *positive* distance at the solver's located event.
    # Inferring the trigger from final margin magnitudes would then misclassify it.
    last_t = last_y = last_margins = None

    def event_for(index):
        def event(t, y):
            nonlocal last_t, last_y, last_margins
            if last_t != t or not np.array_equal(last_y, y):
                last_t, last_y = t, y.copy()
                last_margins = margins(y, bellman_field(y, *args))
            return last_margins[index]

        event.terminal = True
        event.direction = -1
        return event

    events = [event_for(i) for i in range(len(names))]
    result = bellman_field(x0, *args)
    initial = margins(x0, result)
    if min(initial) <= 0:
        event = (
            "denominator_singularity"
            if unregularized and initial[-1] <= 0
            else names[np.argmin(initial)]
        )
        return Trajectory(x0, event, result)
    # LSODA selects Adams or BDF internally; both use the given fixed state tolerances.
    sol = solve_ivp(
        lambda t, y: bellman_field(y, *args)[0],
        (0.0, HORIZON),
        x0,
        method="LSODA",
        rtol=1e-9,
        atol=1e-11,
        events=events,
    )
    if not sol.success:
        raise ArithmeticError(f"{method} failed at t={sol.t[-1]}: {sol.message}")
    y = sol.y[:, -1].copy()
    result = bellman_field(y, *args)
    event = next((name for name, hits in zip(names, sol.t_events) if len(hits)), "horizon")
    if event == "denominator_singularity":
        observed = result[3] if method == "sample_score" else result[4]
        if observed > 1.0001e-4:
            raise ArithmeticError(
                f"{method} singularity event at denominator diagnostic {observed}"
            )
    return Trajectory(y, event, result)


def confirm_horizon_limit(case, method, epsilon, run, diagnostics):
    """Extend the original endpoint toward the *same* certified root without changing returns."""
    args = (*case.args(), METHOD_IDS[method], epsilon)
    root = np.array(json.loads(diagnostics["theta_star"]))
    x_star = case.basis.T @ root
    start_distance = np.linalg.norm(run.x - x_star)
    target_distance = max(1e-10, 1e-4 * start_distance)
    if start_distance <= target_distance:
        return 1, 0.0, start_distance

    def arrived(t, y):
        return np.linalg.norm(y - x_star) - target_distance

    def interior(t, y):
        _, _, prob, score, trace = bellman_field(y, *args)
        margin = prob / 1e-6 - 1.0
        if epsilon == 0:
            den = score if method == "sample_score" else trace
            margin = min(margin, den / 1e-4 - 1.0)
        return margin

    arrived.terminal = interior.terminal = True
    arrived.direction = interior.direction = -1
    duration = max(2000.0, 50.0 / -diagnostics["spectral_abscissa"])
    sol = solve_ivp(
        lambda t, y: bellman_field(y, *args)[0],
        (0.0, duration),
        run.x,
        method="LSODA",
        rtol=1e-11,
        atol=1e-13,
        events=(arrived, interior),
    )
    if not sol.success:
        raise ArithmeticError(f"Horizon confirmation failed: {sol.message}")
    return (
        int(len(sol.t_events[0]) > 0),
        float(sol.t[-1]),
        float(np.linalg.norm(sol.y[:, -1] - x_star)),
    )


def analyze(case, method, multiplier):
    epsilon = case.trace0 * multiplier
    run = integrate(case, method, epsilon)
    h, _, min_p, _, _ = run.values
    singular = run.event == "denominator_singularity"
    candidate = min_p >= 1e-6 and np.linalg.norm(h) < 1e-4
    diagnostics = dict(
        candidate=0,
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
    if candidate and not singular:
        diagnostics = certify(case, run.x, method, epsilon)
    diagnostics.update(extension_pass=None, extension_time=None, extension_distance=None)
    if diagnostics["certified"] and run.event == "horizon":
        passed, duration, distance = confirm_horizon_limit(case, method, epsilon, run, diagnostics)
        diagnostics.update(
            extension_pass=passed, extension_time=duration, extension_distance=distance
        )
        if not passed:
            diagnostics.update(certified=0, certified_1e2=0)
    return dict(
        method=method,
        ridge_multiplier=multiplier,
        epsilon=epsilon,
        id_rank=len(case.x0),
        termination=run.event,
        **diagnostics,
    )
