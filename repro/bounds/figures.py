"""Scalar KL bounds and the two manuscript figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.special import logsumexp
from scipy.stats import beta

WITNESSES = {
    "bandit": "Bandit",
    "regularized": "Regularized bandit",
    "shared1": "One-dimensional MDP",
    "shared2": "Two-dimensional MDP",
}
COLORS = ("#205b7d", "#b1502f", "#438064", "#806d92")
MARKS = ("o", "^", "s", "D")
PDF_METADATA = {"CreationDate": None, "ModDate": None}
STYLE = {
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "lines.linewidth": 1.1,
}


def bandit_intervals(data):
    score = np.array([-2.0, -1.0, 3.0])
    baseline = np.array([8.0, -5.0, -3.0])
    residual = np.array([4.0, -5.0, 1.0])
    gradient = score @ baseline / 3.0
    cap = 13.0
    # The range of A must be at most twice the reward bound, allowing an additive constant.
    offsets = baseline[:, None] - baseline
    slopes = residual[:, None] - residual
    lo = np.max(((2 * cap - offsets) / np.where(slopes, slopes, 1))[slopes < 0])
    hi = np.min(((2 * cap - offsets) / np.where(slopes, slopes, 1))[slopes > 0])

    def kl_atoms(x, step):
        return logsumexp(
            step * np.outer((baseline + x * residual) / score, score), axis=1
        ) - np.log(3.0)

    def expected(x, step):
        return kl_atoms(x, step).mean()

    step = brentq(lambda eta: expected(0, eta) - 0.01, 0.0, 0.2, xtol=1e-15)
    metrics = {
        "Exact expected": lambda x: expected(x, step),
        "Exact uniform": lambda x: kl_atoms(x, step).max(),
        "Quadratic expected": lambda x: 0.5
        * step**2
        * np.mean(score**2)
        * np.mean(((baseline + x * residual) / score) ** 2),
    }

    def progress(x):
        return gradient * np.mean((baseline + x * residual) / score)

    rows, thresholds = [], {}
    for name, metric in metrics.items():
        fit = minimize_scalar(metric, bounds=(lo, hi), method="bounded", options={"xatol": 1e-13})
        x0 = min((lo, hi, fit.x), key=metric)
        assert x0 < 0 and progress(lo) > 0 and progress(hi) < 0
        minimum = metric(x0)
        thresholds[name] = dict(minimum_kl=minimum, cancellation_kl=metric(0.0))
        scales = np.unique(np.r_[np.geomspace(0.002, 0.06, 140), minimum, metric(0)])
        for delta in scales[scales >= minimum]:
            left = (
                lo
                if metric(lo) <= delta
                else brentq(lambda x: metric(x) - delta, lo, x0, xtol=1e-13)
            )
            right = (
                hi
                if metric(hi) <= delta
                else brentq(lambda x: metric(x) - delta, x0, hi, xtol=1e-13)
            )
            assert left <= right and max(metric(left), metric(right)) <= delta + 1e-12
            rows.append(
                dict(
                    metric=name,
                    delta=delta,
                    lower=progress(right),
                    upper=progress(left),
                    residual_at_lower=right,
                    residual_at_upper=left,
                    step=step,
                )
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(data / "bandit_kl_intervals.csv", index=False)
    return frame, dict(
        step=step,
        thresholds=thresholds,
        reward_cap=cap,
        residual_lo=lo,
        residual_hi=hi,
        original_gradient=gradient,
    )


def binomial_bounds(k, n):
    lower = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    upper = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return lower, upper


def figure_residence(dest, summary, horizon):
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.95), layout="constrained")
    for (label, name), color, marker in zip(WITNESSES.items(), COLORS, MARKS):
        s = summary.loc[summary.witness.eq(label)].sort_values("reference_step")
        p = s.survivors / s.seeds
        bounds = np.asarray([binomial_bounds(k, n) for k, n in zip(s.survivors, s.seeds)])
        ax[0].errorbar(
            s.predicted_rms_over_radius,
            p,
            yerr=np.abs(bounds.T - p.to_numpy()),
            marker=marker,
            color=color,
            label=name,
            ms=4,
            capsize=2,
        )
        s = s[s.reference_step == 0.001].iloc[0]
        ax[1].errorbar(
            s.predicted_rms_over_radius,
            s.survivor_cov_trace_ratio,
            yerr=1.96 * s.survivor_cov_trace_ratio_se,
            fmt=marker,
            ms=5,
            color=color,
            capsize=3,
        )
    ax[0].set(
        title=f"(a) No exit through {horizon:,} updates",
        ylabel="Fraction of runs with no exit",
        xscale="log",
        ylim=(-0.07, 1.07),
        xticks=[0.05, 0.1, 0.2, 0.5],
        xticklabels=["0.05", "0.1", "0.2", "0.5"],
    )
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", fontsize=7.7, ncols=4)
    ax[1].set(
        title="(b) Covariance at the smallest step",
        ylabel=r"Covariance trace ratio $\mathrm{tr}(\widehat{\Sigma})/\mathrm{tr}(\Sigma_\eta)$",
        ylim=(0.68, 1.32),
        xlim=(0.02, 0.17),
    )
    ax[1].axhline(1, color=".35", ls="--", lw=0.8)
    for panel in ax:
        panel.set_xlabel(r"Predicted RMS displacement relative to $r$")
        panel.grid(axis="y", alpha=0.18)
    fig.savefig(dest / "stochastic_residence.pdf", metadata=PDF_METADATA)
    plt.close(fig)


def bandit_figure(intervals, destination):
    styles = {
        "Exact expected": ("Expected exact", "#236080", "-"),
        "Exact uniform": ("Per-update exact", "#ae5037", "--"),
        "Quadratic expected": ("Expected quadratic", "#55765d", "-."),
    }
    if set(intervals.metric) != set(styles):
        raise ValueError("Bandit rows must include the three archived KL constraints.")
    figure, axis = plt.subplots(figsize=(5.85, 2.85), layout="constrained")
    for metric, (label, color, style) in styles.items():
        frame = intervals.loc[intervals.metric.eq(metric)].sort_values("delta")
        if not (
            len(frame) > 1
            and frame.delta.gt(0).all()
            and (frame.lower <= frame.upper + 1e-12).all()
        ):
            raise ValueError(f"Invalid archived improvement interval for {metric}.")
        axis.plot(frame.delta, frame.lower, color=color, linestyle=style, label=label)
        axis.plot(frame.delta, frame.upper, color=color, linestyle=style)
    axis.axhline(0, color="0.36", linewidth=0.6)
    ticks = [0.002, 0.005, 0.01, 0.02, 0.05]
    axis.set(
        xscale="log",
        xticks=ticks,
        xticklabels=[f"{x:g}" for x in ticks],
        xlabel="KL bound",
        ylabel=r"Attainable $y^\top h_R$",
    )
    axis.legend(loc="upper left")
    figure.savefig(destination, metadata=PDF_METADATA)
    plt.close(figure)
