"""Reproduce the constrained reward and constructed equilibrium experiments."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax

from . import frozen
from .constructed import construct
from .figures import STYLE, bandit_figure, bandit_intervals, figure_residence


DATA = Path(__file__).resolve().parents[2] / "data" / "bounds"


def bandit(output):
    intervals, details = bandit_intervals(output)
    eta = details["step"]
    scores = np.array([-2.0, -1.0, 3.0])
    advantage = np.array([8.0, -5.0, -3.0]) + 0.001 * np.array([4.0, -5.0, 1.0])
    updates = advantage / scores
    probabilities = softmax(eta * np.outer(updates, scores), axis=1)
    change = (probabilities @ advantage).mean() - advantage.mean()
    kl = (-np.log(3 * probabilities)).mean()
    linear = eta * details["original_gradient"] * updates.mean()
    np.testing.assert_allclose(
        [kl, linear, change], [0.0100158, -0.0001292, 0.0008336], rtol=0, atol=1e-7
    )
    details["finite_step_example"] = dict(
        t=0.001, expected_kl=kl, first_order_change=linear, expected_return_change=change
    )
    for metric, expected in (
        ("Exact expected", 0.01000),
        ("Exact uniform", 0.01831),
        ("Quadratic expected", 0.00993),
    ):
        np.testing.assert_allclose(
            details["thresholds"][metric]["cancellation_kl"], expected, atol=5.1e-6
        )
    (output / "bandit_verification.json").write_text(json.dumps(details, indent=2) + "\n")
    with plt.rc_context({**STYLE, "font.size": 9.1, "axes.titlesize": 10, "axes.labelsize": 9.1}):
        bandit_figure(intervals, output / "sec5_bandit_kl.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "smoke", "full"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--stage", choices=("all", "bandit", "constrained", "synthesis", "residence"), default="all"
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    stages = ("bandit", "constrained", "residence") if args.stage == "all" else (args.stage,)
    for stage in stages:
        start = perf_counter()
        print(f"Starting {stage} ({args.mode})", flush=True)
        if stage == "bandit":
            bandit(args.output)
        elif stage == "constrained":
            frozen.run(DATA, args.output, args.mode)
        else:
            result = construct(DATA, args.output, args.mode, only_synthesis=stage == "synthesis")
            if result is not None:
                with plt.rc_context(
                    {**STYLE, "font.size": 8.6, "axes.labelsize": 8.7, "axes.titlesize": 9.7}
                ):
                    figure_residence(args.output, *result)
        print(f"Finished {stage} in {perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
