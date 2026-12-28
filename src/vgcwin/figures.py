"""Figures of the report, drawn in the house style of :mod:`vgcwin.viz`.

Each function takes result tables and the figure text and returns a
matplotlib figure; ``scripts/make_figures.py`` supplies the text and
saves the files. Colour has one meaning in every figure: blue marks
winning teams or results above a reference, orange marks results
below it, and gray marks context or differences the data cannot tell
apart from zero. The rules behind these choices are in
``docs/audit/chart_critique.md``.
"""

import matplotlib.patches as mpatches
import numpy as np
from matplotlib.ticker import (
    FixedLocator,
    MaxNLocator,
    NullLocator,
    StrMethodFormatter,
)
from scipy import stats

from vgcwin import viz

LIGHT_ACCENT = "#8db6e3"
TRAIN_GRAY = "#8c8c8c"


def _finish(fig, title, subtitle, source):
    """Add the headline and source line to a drawn figure.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure.
    title, subtitle, source : str
        Figure text.

    Returns
    -------
    matplotlib.figure.Figure
        The same figure.
    """
    viz.headline(fig, title, subtitle)
    viz.source_line(fig, source)
    return fig


def _hbar_axis(ax):
    """Use vertical gridlines only, for horizontal bar and dot charts.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis to adjust.
    """
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)


def wilson_interval(wins, n, level=0.95):
    """Wilson score interval for a binomial share.

    Parameters
    ----------
    wins : array-like of int
        Successes.
    n : array-like of int
        Trials.
    level : float, optional
        Confidence level.

    Returns
    -------
    tuple of numpy.ndarray
        Lower and upper bounds.
    """
    wins, n = np.asarray(wins, dtype=float), np.asarray(n, dtype=float)
    z = stats.norm.ppf(0.5 + level / 2)
    share = wins / n
    centre = (share + z**2 / (2 * n)) / (1 + z**2 / n)
    half = (
        z
        * np.sqrt(share * (1 - share) / n + z**2 / (4 * n**2))
        / (1 + z**2 / n)
    )
    return centre - half, centre + half


def _note(ax, x, y, text):
    """Write a muted note to the right of a bar's count label.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axis holding the bar.
    x, y : float
        End of the bar.
    text : str
        Note text.
    """
    ax.annotate(
        text,
        (x, y),
        xytext=(36, 0),
        textcoords="offset points",
        va="center",
        fontsize=7.5,
        color=viz.MUTED,
    )


def funnel_figure(stages, split, title, subtitle, source):
    """Entries kept at each step, with the modelled teams by event.

    Parameters
    ----------
    stages : list of (str, int, str)
        Label, entries kept and a note on what the step removed, from
        the first step to the last.
    split : list of (str, int)
        Parts of the last stage, drawn as segments of its bar: the
        main event first.
    title, subtitle, source : str
        Figure text.

    Returns
    -------
    matplotlib.figure.Figure
        The drawn figure.
    """
    fig, ax = viz.new_figure(viz.FULL, 2.4)
    y = np.arange(len(stages))[::-1]
    top = stages[0][1]
    for row, (_, count, note) in zip(y, stages[:-1], strict=False):
        ax.barh(row, count, color=viz.CONTEXT, height=0.62)
        ax.text(
            count + top * 0.01,
            row,
            f"{count:,}",
            va="center",
            fontsize=7.5,
        )
        if note:
            _note(ax, count, row, note)
    left = 0
    colors = [viz.CONTEXT, viz.ACCENT]
    for (_, count), color in zip(split, colors, strict=False):
        ax.barh(y[-1], count, left=left, color=color, height=0.62)
        left += count
    ax.text(
        left + top * 0.01,
        y[-1],
        f"{stages[-1][1]:,}",
        va="center",
        fontsize=7.5,
    )
    _note(ax, left, y[-1], stages[-1][2])
    small_label, small = split[-1]
    ax.annotate(
        small_label,
        (left - small / 2, y[-1] - 0.31),
        xytext=(left + top * 0.03, y[-1] - 0.62),
        fontsize=7.5,
        color=viz.ACCENT,
        va="center",
        arrowprops={"arrowstyle": "-", "color": viz.ACCENT, "lw": 0.7},
    )
    ax.set_yticks(y, [label for label, _, _ in stages])
    ax.set_xlim(0, top * 1.4)
    ax.set_ylim(y[-1] - 0.9, y[0] + 0.5)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Entries")
    _hbar_axis(ax)
    return _finish(fig, title, subtitle, source)


def records_figure(records, wins_needed, title, subtitle, source):
    """Teams by match record, with winning records in blue.

    Parameters
    ----------
    records : pandas.DataFrame
        Columns ``wins``, ``losses`` and ``teams``, one row per record,
        ordered by wins.
    wins_needed : int
        Fewest wins that count as winning for these teams.
    title, subtitle, source : str
        Figure text.

    Returns
    -------
    matplotlib.figure.Figure
        The drawn figure.
    """
    fig, ax = viz.new_figure(viz.FULL, 3.0)
    x = np.arange(len(records))
    winning = records["wins"].to_numpy() >= wins_needed
    colors = np.where(winning, viz.ACCENT, viz.CONTEXT)
    bars = ax.bar(x, records["teams"], color=colors, width=0.7)
    for bar, count in zip(bars, records["teams"], strict=True):
        ax.annotate(
            f"{count:,}",
            (bar.get_x() + bar.get_width() / 2, count),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=7.5,
        )
    labels = [
        f"{w}-{lo}"
        for w, lo in zip(records["wins"], records["losses"], strict=True)
    ]
    ax.set_xticks(x, labels)
    edge = int(np.argmax(winning))
    peak = records["teams"].iloc[[edge - 1, edge]].max()
    ax.annotate(
        "",
        xy=(edge, peak * 1.17),
        xytext=(edge - 1, peak * 1.17),
        arrowprops={"arrowstyle": "<->", "color": viz.INK, "lw": 0.8},
    )
    ax.text(
        edge - 0.5,
        peak * 1.21,
        "one game apart",
        ha="center",
        va="bottom",
        fontsize=7.5,
    )
    ax.set_ylim(0, peak * 1.35)
    ax.set_xlabel("Record after nine rounds (wins-losses)")
    ax.set_ylabel("Teams")
    return _finish(fig, title, subtitle, source)


def usage_figure(usage, top, overall, title, subtitle, source):
    """Use and winning share, with intervals, of the most used Pokemon.

    Parameters
    ----------
    usage : pandas.DataFrame
        Output of :func:`vgcwin.explore.pokemon_usage`.
    top : int
        Number of Pokemon to show.
    overall : float
        Winning share of all teams, the reference line.
    title, subtitle, source : str
        Figure text.

    Returns
    -------
    matplotlib.figure.Figure
        The drawn figure.
    """
    rows = usage.head(top).iloc[::-1]
    fig, (left, right) = viz.new_figure(
        viz.FULL, 4.0, ncols=2, sharey=True, width_ratios=[1, 1.2]
    )
    y = np.arange(len(rows))
    left.barh(y, rows["share_of_teams"] * 100, color=viz.CONTEXT)
    left.set_yticks(
        y,
        [
            f"{p} ({t})"
            for p, t in zip(rows["pokemon"], rows["teams"], strict=True)
        ],
    )
    left.set_xlabel("Teams using it (%)")
    _hbar_axis(left)
    wins = np.round(rows["share_winning"] * rows["teams"])
    low, high = wilson_interval(wins, rows["teams"])
    colors = np.where(
        low > overall,
        viz.ACCENT,
        np.where(high < overall, viz.SECOND, viz.CONTEXT),
    )
    share = rows["share_winning"].to_numpy() * 100
    right.hlines(y, low * 100, high * 100, color=colors, lw=1.4)
    right.scatter(share, y, color=colors, s=18, zorder=3)
    right.axvline(overall * 100, color=viz.MUTED, lw=0.8)
    right.annotate(
        f"all teams {overall:.0%}",
        (overall * 100, len(rows) - 0.4),
        xytext=(3, 0),
        textcoords="offset points",
        fontsize=7.5,
        color=viz.MUTED,
        va="bottom",
    )
    right.set_ylim(-0.6, len(rows) + 0.2)
    right.set_xlim(
        min(low.min(), overall) * 100 - 2, max(high.max(), overall) * 100 + 2
    )
    right.set_xlabel("Of those teams, share winning (%), 95% interval")
    _hbar_axis(right)
    return _finish(fig, title, subtitle, source)


def association_figure(table, labels, family, title, subtitle, source):
    """Dot-and-interval plot of winning-share gaps, with a block gap.

    The thick line is each flag's own 95% bootstrap interval; the thin
    line extends it to a Bonferroni interval for ``family`` flags. A
    gap is coloured only when the thin interval excludes zero, so
    colour and drawn interval always agree.

    Parameters
    ----------
    table : pandas.DataFrame
        Rows of :func:`vgcwin.explore.feature_association` to show,
        positive gaps first, each block in plotting order.
    labels : list of str
        Display label of each row.
    family : int
        Number of flags compared, for the Bonferroni interval.
    title, subtitle, source : str
        Figure text.

    Returns
    -------
    matplotlib.figure.Figure
        The drawn figure.
    """
    diff = table["difference"].to_numpy() * 100
    positive = int((diff > 0).sum())
    positions = np.arange(len(table), dtype=float)
    positions[positive:] += 0.8
    y = positions.max() - positions
    fig, ax = viz.new_figure(viz.FULL, 0.9 + 0.24 * len(table))
    z = stats.norm.ppf(1 - 0.05 / (2 * family))
    half = z * table["se"].to_numpy() * 100
    wide_low, wide_high = diff - half, diff + half
    clear = (wide_low > 0) | (wide_high < 0)
    colors = np.where(
        clear, np.where(diff > 0, viz.ACCENT, viz.SECOND), viz.CONTEXT
    )
    ax.hlines(y, wide_low, wide_high, color=colors, lw=0.8)
    ax.hlines(
        y, table["ci_low"] * 100, table["ci_high"] * 100, color=colors, lw=2.6
    )
    ax.scatter(diff, y, color=colors, zorder=3, s=18)
    ax.axvline(0, color=viz.MUTED, lw=0.8)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Winning share with the flag minus without (points)")
    _hbar_axis(ax)
    return _finish(fig, title, subtitle, source)


AXIS_NAMES = {
    "n_neighbors": "Neighbours k",
    "n_estimators": "Trees",
    "learning_rate": "Learning rate (log)",
    "max_depth": "Maximum tree depth",
    "C": "Regularisation C (log)",
}


def curves_figure(
    curves, specs, chosen, bar, title, subtitle, source, chosen_share=None
):
    """Training and validation accuracy across each model's grid.

    Parameters
    ----------
    curves : pandas.DataFrame
        Second output of :func:`vgcwin.models.evaluate`.
    specs : list of vgcwin.models.ModelSpec
        Models to draw, one panel each, in reading order.
    chosen : dict
        Most often chosen hyperparameter value per model name.
    chosen_share : dict, optional
        Share of splits that chose that value, printed by the ring.
    bar : float
        Accuracy a useful model must beat, drawn in every panel.
    title, subtitle, source : str
        Figure text.

    Returns
    -------
    matplotlib.figure.Figure
        The drawn figure.
    """
    ncols = 3
    nrows = -(-len(specs) // ncols)
    fig, axes = viz.new_figure(
        viz.FULL, 2.3 * nrows, nrows=nrows, ncols=ncols, sharey=True
    )
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(specs) :]:
        ax.set_visible(False)
    for ax, spec in zip(axes, specs, strict=False):
        rows = curves.loc[curves["model"] == spec.name]
        mean = rows.groupby("value")[
            ["train_accuracy", "validation_accuracy"]
        ].agg(["mean", "std"])
        x = mean.index.to_numpy(dtype=float)
        ax.axhline(bar, color=viz.INK, lw=0.7, ls=(0, (3, 2)))
        for col, color, name in (
            ("train_accuracy", TRAIN_GRAY, "train"),
            ("validation_accuracy", viz.ACCENT, "validation"),
        ):
            m, s = mean[(col, "mean")], mean[(col, "std")]
            ax.plot(x, m, color=color, lw=1.4)
            ax.fill_between(x, m - s, m + s, color=color, alpha=0.2, lw=0)
            viz.label_end(ax, x[-1], m.iloc[-1], name, color=color)
        pick = chosen.get(spec.name)
        if pick is not None and float(pick) in set(x):
            val = mean.loc[pick, ("validation_accuracy", "mean")]
            ax.scatter(
                [float(pick)],
                [val],
                s=40,
                facecolor="none",
                edgecolor=viz.INK,
                lw=1.0,
                zorder=4,
            )
            if chosen_share and spec.name in chosen_share:
                ax.annotate(
                    f"{round(chosen_share[spec.name] * 20)}/20",
                    (float(pick), val),
                    xytext=(0, -11),
                    textcoords="offset points",
                    ha="center",
                    fontsize=6.5,
                    color=viz.INK,
                )
        if spec.param in ("C", "learning_rate"):
            ax.set_xscale("log")
            # Label whole decades only, so tick labels never collide.
            ticks = [v for v in spec.grid if float(np.log10(v)).is_integer()]
            ticks = ticks[::2] if len(ticks) > 4 else ticks
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticklabels([f"{v:g}" for v in ticks])
        else:
            ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.set_title(spec.label, fontsize=8.5)
        ax.set_xlabel(AXIS_NAMES.get(spec.param, spec.param), fontsize=7.5)
    for ax in axes[::ncols]:
        ax.set_ylabel("Accuracy")
        ax.annotate(
            f"bar {bar:.3f}",
            (0.02, bar),
            xycoords=("axes fraction", "data"),
            xytext=(0, 2),
            textcoords="offset points",
            fontsize=6.5,
            va="bottom",
        )
    return _finish(fig, title, subtitle, source)


def models_figure(test, summary, highlight, title, subtitle, source):
    """Test accuracy over splits, the spread and the mean's interval.

    Gray dots are single splits and the thin gray line spans their
    middle 95%. The thick line is the corrected 95% interval of the
    mean, and the tick is the mean. Highlighted models are near-black,
    since no model is above the bar.

    Parameters
    ----------
    test : pandas.DataFrame
        First output of :func:`vgcwin.models.evaluate`.
    summary : pandas.DataFrame
        Output of :func:`vgcwin.models.summarise`, best model first.
    highlight : list of str
        Model names to draw in the accent colour.
    title, subtitle, source : str
        Figure text.

    Returns
    -------
    matplotlib.figure.Figure
        The drawn figure.
    """
    order = summary["model"].tolist()[::-1]
    info = summary.set_index("model")
    fig, ax = viz.new_figure(viz.FULL, 3.1)
    bar = test["pcc_125"].mean()
    ax.axvline(bar, color=viz.INK, lw=0.8, ls=(0, (3, 2)))
    ax.axvline(0.5, color=viz.MUTED, lw=0.6)
    top = len(order) - 0.35
    for x_ref, text in ((bar, f"bar {bar:.3f}"), (0.5, "chance 0.50")):
        ax.annotate(
            text,
            (x_ref, top),
            xytext=(3, 0),
            textcoords="offset points",
            fontsize=7.5,
            va="center",
        )
    splits = test["split"].nunique()
    for i, name in enumerate(order):
        acc = test.loc[test["model"] == name, "accuracy"].to_numpy()
        jitter = np.linspace(-0.16, 0.16, len(acc))
        ax.scatter(
            acc,
            i + jitter,
            s=7,
            color=viz.CONTEXT,
            edgecolor=viz.PAPER,
            linewidth=0.3,
            zorder=5,
        )
        low, high = np.percentile(acc, [2.5, 97.5])
        ax.hlines(i, low, high, color=viz.CONTEXT, lw=0.8)
        color = "#333333" if name in highlight else viz.CONTEXT
        ax.hlines(
            i,
            info.loc[name, "accuracy_ci_low"],
            info.loc[name, "accuracy_ci_high"],
            color=color,
            lw=3.2,
            zorder=3,
        )
        ax.vlines(
            acc.mean(), i - 0.22, i + 0.22, color=viz.INK, lw=1.4, zorder=4
        )
        beats = round(info.loc[name, "share_beating_pcc_125"] * splits)
        ax.annotate(
            f"{beats} of {splits}",
            (1.0, i),
            xycoords=("axes fraction", "data"),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=7.5,
            va="center",
            color=viz.MUTED,
        )
    ax.annotate(
        "splits above bar",
        (1.0, top),
        xycoords=("axes fraction", "data"),
        xytext=(4, 0),
        textcoords="offset points",
        fontsize=7,
        va="center",
        color=viz.MUTED,
    )
    ax.set_ylim(-0.6, len(order) - 0.05)
    ax.set_yticks(range(len(order)), [info.loc[n, "label"] for n in order])
    ax.set_xlabel("Test accuracy")
    _hbar_axis(ax)
    return _finish(fig, title, subtitle, source)


def importance_figure(table, labels, title, subtitle, source):
    """Permutation importance with the middle 95% over splits.

    Rows whose drop stays above zero in at least 97.5% of splits are
    blue; the rest are gray.

    Parameters
    ----------
    table : pandas.DataFrame
        Rows of :func:`vgcwin.models.importance` to show, top first.
    labels : list of str
        Display label of each row.
    title, subtitle, source : str
        Figure text.

    Returns
    -------
    matplotlib.figure.Figure
        The drawn figure.
    """
    fig, ax = viz.new_figure(viz.FULL, 0.9 + 0.24 * len(table))
    y = np.arange(len(table))[::-1]
    mean = table["importance_mean"].to_numpy() * 100
    low = table["importance_p025"].to_numpy() * 100
    high = table["importance_p975"].to_numpy() * 100
    colors = np.where(low > 0, viz.ACCENT, viz.CONTEXT)
    ax.hlines(y, low, high, color=colors, lw=1.4)
    ax.scatter(mean, y, color=colors, s=18, zorder=3)
    ax.axvline(0, color=viz.MUTED, lw=0.8)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Drop in test accuracy when shuffled (points)")
    ax.set_xlim(min(low.min(), 0) - 0.5, high.max() + 0.5)
    _hbar_axis(ax)
    return _finish(fig, title, subtitle, source)


def confusion_figure(matrix, splits, class_names, title, subtitle, source):
    """Confusion matrix as mean counts per test split, neutral fills.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Output of :func:`vgcwin.models.pooled_confusion`.
    splits : int
        Number of test splits summed in ``matrix``.
    class_names : list of str
        Names of classes 0 and 1.
    title, subtitle, source : str
        Figure text.

    Returns
    -------
    matplotlib.figure.Figure
        The drawn figure.
    """
    fig, ax = viz.new_figure(viz.HALF + 0.4, 2.9)
    values = matrix.to_numpy() / splits
    totals = values.sum(axis=1, keepdims=True)
    shares = np.divide(
        values, totals, out=np.zeros_like(values), where=totals > 0
    )
    fills = np.array([["#e6e6e6", "#f5f5f5"], ["#f5f5f5", "#e6e6e6"]])
    for (i, j), count in np.ndenumerate(values):
        ax.add_patch(
            mpatches.Rectangle(
                (j - 0.5, i - 0.5), 1, 1, facecolor=fills[i, j], lw=0
            )
        )
        ax.text(
            j,
            i,
            f"{count:.0f} teams\n{shares[i, j]:.0%} of row",
            ha="center",
            va="center",
            fontsize=8,
            fontweight="semibold" if i == j else "normal",
            color=viz.INK,
        )
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(1.5, -0.5)
    ax.set_xticks([0, 1], class_names)
    ax.set_yticks([0, 1], class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Observed")
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return _finish(fig, title, subtitle, source)
