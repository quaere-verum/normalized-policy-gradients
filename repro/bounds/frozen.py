"""Constrained-reward endpoints for the 24-MDP ensemble at expected exact KL 0.01."""

from itertools import product
import json
from time import perf_counter

import numpy as np
import pandas as pd

from repro.model import CONCENTRATIONS, REGIMES, Evaluation, generate
from .geometry import Frozen, Geometry
from .solver import optimize


RULES = ("pg", "natural", "sample_score", "state_trace")
DELTA = 0.01
SIGN_TOL = 1e-10


def case(seed, sharing, concentration):
    problem, theta, _ = generate(seed, sharing)
    ref = Evaluation(problem, theta * concentration)
    return (
        Frozen(
            ref.p,
            ref.d,
            ref.score,
            ref.adv.ravel(),
            problem.transition,
            problem.gamma,
            problem.initial,
            problem.reward,
        ),
        ref.v,
    )


def audit(g, a, phi, eta, cap):
    checks = g.evaluate(a, phi, eta)
    np.testing.assert_allclose(g.eq @ (a - g.case.obs), 0.0, atol=1e-8)
    if (
        checks["bellman_error"] > 1e-8
        or checks["actual_kl"] > DELTA + 1e-8
        or checks["max_reward"] > cap + 1e-8
    ):
        raise ArithmeticError(f"Bellman, KL or reward bound failed: {checks}")
    return float(eta * (g.c @ a)), float(checks["actual_gain"])


def verify(data):
    rows = pd.read_csv(data / "endpoints.csv", float_precision="round_trip")
    keys = ["seed", "sharing", "concentration", "method"]
    expected = set(product(range(24), REGIMES, CONCENTRATIONS, RULES))
    if len(rows) != len(expected) or set(rows[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("Incomplete constrained-reward archive")
    descent = rows.value < -SIGN_TOL
    gap = np.abs(rows.value - rows.dual)
    if (gap > rows.eta * 1e-8 * np.maximum(1.0, abs(rows.value / rows.eta)) + 1e-12).any():
        raise ArithmeticError("An archived primal-dual gap exceeds the numerical tolerance")
    start = perf_counter()
    evaluated = set()
    with np.load(data / "descent_rewards.npz", allow_pickle=False) as store:
        for i, (ids, group) in enumerate(rows.groupby(keys[:3]), 1):
            frozen, _ = case(*ids)
            for row in group.itertuples():
                geom = Geometry(frozen, frozen.rule(row.method))
                np.testing.assert_allclose(geom.kl(frozen.obs, row.eta), DELTA, atol=1e-10)
                if row.value >= -SIGN_TOL:
                    continue
                key = f"{row.seed}_{row.sharing}_{row.concentration}_{row.method}"
                archived = store[key]
                first, actual = audit(
                    geom,
                    archived[: geom.n],
                    archived[geom.n :],
                    row.eta,
                    np.abs(frozen.reward).max(),
                )
                np.testing.assert_allclose(
                    [first, actual], [row.value, row.actual_gain], atol=1e-10, rtol=1e-10
                )
                if (actual < 0) != (row.actual_gain < 0):
                    raise ArithmeticError("Finite-step return classification differs")
                evaluated.add(key)
            if i % 48 == 0:
                print(
                    f"Checked {i}/288 reference policies ({perf_counter()-start:.1f}s)", flush=True
                )
        if evaluated != set(store.files) or len(evaluated) != 246:
            raise ValueError("Witness archive does not match the strict descent rows")
    return rows


def generate_endpoints(output, smoke):
    # The reduced design includes an interior KL optimum, shared features, and a
    # fully tabular fixed-gradient identity. Each runs with all four update rules.
    ids = (
        [(0, "shared1", 2.0), (1, "shared2", 8.0), (0, "tabular", 0.0)]
        if smoke
        else list(product(range(24), REGIMES, CONCENTRATIONS))
    )
    rows, store = [], {}
    start = perf_counter()
    for i, (seed, sharing, concentration) in enumerate(ids, 1):
        frozen, value = case(seed, sharing, concentration)
        cap = np.abs(frozen.reward).max()
        for rule in RULES:
            g = Geometry(frozen, frozen.rule(rule))
            eta = g.calibrate(DELTA)
            try:
                ans = optimize(g, eta, cap, DELTA, value)
            except ArithmeticError as err:
                raise ArithmeticError(
                    f"draw={seed}, {sharing}, range={concentration}, rule={rule}: {err}"
                ) from err
            first, actual = audit(g, ans.advantage, ans.potential, eta, cap)
            if first < -SIGN_TOL:
                store[f"{seed}_{sharing}_{int(concentration)}_{rule}"] = np.r_[
                    ans.advantage, ans.potential
                ]
            rows.append(
                dict(
                    seed=seed,
                    sharing=sharing,
                    concentration=int(concentration),
                    method=rule,
                    eta=eta,
                    value=first,
                    dual=eta * ans.dual,
                    actual_gain=actual,
                )
            )
        if smoke or i % 12 == 0:
            print(f"Optimized {i}/{len(ids)} policies ({perf_counter()-start:.1f}s)", flush=True)
    np.savez_compressed(output / "descent_rewards.npz", **store)
    rows = pd.DataFrame(rows)
    rows.to_csv(output / "endpoints.csv", index=False)
    return rows


def run(data, output, mode):
    rows = verify(data) if mode == "verify" else generate_endpoints(output, mode == "smoke")
    draws = np.random.default_rng(731429).integers(24, size=(4000, 24))
    stats = {}
    for rule, group in rows.groupby("method"):
        losses = group.value < -SIGN_TOL
        both = losses & (group.actual_gain < 0)
        record = dict(
            reference_policies=len(group),
            first_order=int(losses.sum()),
            finite_step=int(both.sum()),
        )
        if mode != "smoke":
            counts = np.bincount(group.seed, weights=losses, minlength=24)
            interval = np.quantile(counts[draws].sum(axis=1) / 288, [0.025, 0.975])
            record["first_order_fraction_ci"] = interval.tolist()
        stats[rule] = record
    if mode == "verify":
        for rule, pair in zip(RULES, [(0, 0), (0, 0), (135, 122), (111, 101)]):
            assert [stats[rule]["first_order"], stats[rule]["finite_step"]] == list(pair)
        for rule, ci in (("sample_score", [43.1, 51.0]), ("state_trace", [33.0, 43.8])):
            np.testing.assert_allclose(
                np.array(stats[rule]["first_order_fraction_ci"]) * 100, ci, atol=0.051
            )
    (output / "constrained_rewards.json").write_text(json.dumps(stats, indent=2) + "\n")
