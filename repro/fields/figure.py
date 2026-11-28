"""Figure 2 from policy- and trajectory-level summaries."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np
import pandas as pd

from .gaussian import METHODS

FAMILIES = ("tabular", "mixed", "shared2", "shared1")
PRIMARY = 1e-3
COLORS = {"sample_score": "#236080", "state_trace": "#ae5037"}
LABELS = {"sample_score": "Inverse squared score norm", "state_trace": "Inverse state Fisher trace"}
MARKERS = {"sample_score": "o", "state_trace": "^"}
FAMILY_LABELS = ("Tabular", "Mixed", "Shared (2D)", "Shared (1D)")
PDF_METADATA = {"CreationDate": None, "ModDate": None}
MATPLOTLIB_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9.1,
    "axes.titlesize": 10,
    "axes.labelsize": 9.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "lines.linewidth": 1.1,
    "pdf.fonttype": 42,
}


def intervals_for_plot(frame: pd.DataFrame, index: list[str]) -> pd.DataFrame:
    columns = ["estimate", "lower", "upper"]
    missing = frame.lower.isna() & frame.upper.isna()
    valid_zeros = frame.estimate.eq(0) & frame.get("all_zero_observed", False)
    if not (missing == valid_zeros).all():
        raise ValueError("Only all-zero observed cells may omit both interval endpoints.")
    limits = frame.loc[~missing, columns]
    if (
        not np.isfinite(limits).all().all()
        or not limits.ge(0).all().all()
        or not limits.le(1).all().all()
        or not limits.lower.le(limits.upper).all()
    ):
        raise ValueError("Invalid plotted probabilities or intervals.")
    return frame.set_index(index, verify_integrity=True)[columns]


def mark_estimate(axis, x: float, row: pd.Series, method: str, metric: str):
    """Draw an interval and marker separately so a percentile interval may exclude its point."""
    color = COLORS[method]
    if row.lower < row.upper:
        axis.vlines(x, row.lower, row.upper, color=color, alpha=0.85, lw=0.85, zorder=3)
        axis.hlines(
            [row.lower, row.upper], x - 0.023, x + 0.023, color=color, alpha=0.85, lw=0.85, zorder=3
        )
    facecolor = color if metric == "predicted" else "white"
    axis.plot(
        x,
        row.estimate,
        marker=MARKERS[method],
        linestyle="none",
        markersize=4.5,
        markerfacecolor=facecolor,
        markeredgecolor=color,
        markeredgewidth=0.95,
        zorder=4,
    )


def family_descent(axis, average: pd.DataFrame):
    data = average.loc[
        (average.epsilon_multiplier == PRIMARY) & average.metric.isin(["predicted", "observed"])
    ]
    indexed = intervals_for_plot(data, ["sharing", "method", "metric"])
    for j, family in enumerate(FAMILIES):
        for method, offset in zip(METHODS, (-0.18, 0.18)):
            for metric, shift in (("predicted", -0.065), ("observed", 0.065)):
                row = indexed.loc[family, method, metric]
                mark_estimate(axis, j + offset + shift, row, method, metric)
    axis.set(xticks=range(len(FAMILIES)), xticklabels=FAMILY_LABELS, xlim=(-0.5, 3.5))
    axis.set_title("(a) First-order descent under Gaussian rewards", loc="left")
    return indexed.upper.max()


def sharing_descent(axis, controlled: pd.DataFrame):
    types = ("shared", "independent")
    metrics = ("predicted", "observed")
    data = controlled.loc[
        (controlled.epsilon_multiplier == PRIMARY)
        & controlled.parameterization.isin(types)
        & controlled.metric.isin(metrics)
    ]
    indexed = intervals_for_plot(data, ["sharing", "method", "metric", "parameterization"])
    if len(indexed) != 16:
        raise ValueError(
            "The sharing comparison needs both features, rules, metrics and embeddings."
        )
    positions = [0.0, 0.90, 2.12, 3.02]
    for pair_number, family in enumerate(("shared1", "shared2")):
        pair = positions[2 * pair_number : 2 * pair_number + 2]
        for method, offset in zip(METHODS, (-0.14, 0.14)):
            for metric, shift in (("predicted", -0.052), ("observed", 0.052)):
                rows = [indexed.loc[family, method, metric, name] for name in types]
                xs = np.asarray(pair) + offset + shift
                style = "-" if metric == "predicted" else "--"
                axis.plot(
                    xs,
                    [row.estimate for row in rows],
                    color=COLORS[method],
                    alpha=0.35,
                    linewidth=0.85,
                    linestyle=style,
                    zorder=2,
                )
                for x, row in zip(xs, rows):
                    mark_estimate(axis, x, row, method, metric)
        axis.text(
            np.mean(pair),
            -0.31,
            ("One feature per state", "Two features per state")[pair_number],
            transform=axis.get_xaxis_transform(),
            ha="center",
            va="top",
        )
    axis.axvline((positions[1] + positions[2]) / 2, color=".85", linewidth=0.7)
    axis.set(xticks=positions, xticklabels=("Shared", "Independent blocks") * 2, xlim=(-0.5, 3.52))
    axis.set_title("(b) Shared and independent parameter blocks", loc="left")
    return indexed.upper.max()


def equilibria(axis, flow: pd.DataFrame):
    data = intervals_for_plot(flow.loc[flow.epsilon_multiplier.eq(PRIMARY)], ["sharing", "method"])
    for j, family in enumerate(FAMILIES):
        for method, offset in zip(METHODS, (-0.13, 0.13)):
            mark_estimate(axis, j + offset, data.loc[family, method], method, "observed")
    axis.set(xticks=range(len(FAMILIES)), xticklabels=FAMILY_LABELS, xlim=(-0.5, 3.5))
    axis.set_title("(c) Attracting nonstationary equilibria", loc="left")
    return data.upper.max()


def overview_figure(average, sharing, flow, destination: Path):
    keys = ["sharing", "method", "metric"]
    comparable = ["estimate", "lower", "upper"]
    shared = sharing.query("epsilon_multiplier == @PRIMARY and parameterization == 'shared'")
    archived = average.query("epsilon_multiplier == @PRIMARY").set_index(keys)
    shared = shared.set_index(keys)
    expected = archived.loc[shared.index, comparable]
    np.testing.assert_allclose(shared[comparable], expected, rtol=1e-10, atol=1e-13)
    figure, axes = plt.subplots(
        3, 1, figsize=(7.05, 6.40), layout="constrained", gridspec_kw={"height_ratios": [1, 1, 1]}
    )
    figure.get_layout_engine().set(hspace=0.035)
    ceiling = max(family_descent(axes[0], average), sharing_descent(axes[1], sharing))
    flow_ceiling = equilibria(axes[2], flow)
    heights = (
        max(0.4, np.ceil(ceiling / 0.1) * 0.1),
        max(0.4, np.ceil(ceiling / 0.1) * 0.1),
        max(0.8, np.ceil(flow_ceiling / 0.2) * 0.2),
    )
    for panel, upper, tick_step, label in zip(
        axes,
        heights,
        (0.1, 0.1, 0.2),
        ("Descent probability", "Descent probability", "Fraction of runs"),
    ):
        panel.set(ylim=(-0.044 * upper, upper), ylabel=label)
        panel.yaxis.set_major_locator(MultipleLocator(tick_step))
        panel.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        panel.grid(axis="y", color=".88", linewidth=0.65, zorder=0)
        panel.tick_params(axis="x", length=0)
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[m],
            marker=MARKERS[m],
            linestyle="none",
            markerfacecolor="none",
            markersize=5,
            label=LABELS[m],
        )
        for m in METHODS
    ]
    handles += [
        Line2D(
            [],
            [],
            color=".22",
            marker="o",
            linestyle="none",
            markerfacecolor=".22" if label == "Predicted" else "white",
            markersize=5,
            label=label,
        )
        for label in ("Predicted", "Observed")
    ]
    figure.legend(handles=handles, loc="outside upper center", ncols=4, fontsize=8.7)
    figure.savefig(destination, format="pdf", metadata=PDF_METADATA)
    plt.close(figure)
