"""Figures of the report, drawn in the house style of :mod:`vgcwin.viz`.

Each function takes result tables and the title text, and returns a
matplotlib figure; ``scripts/make_figures.py`` supplies the text and
saves the files.
"""

import matplotlib.patches as mpatches
import numpy as np

from vgcwin import viz


def pipeline_figure(stages, title, subtitle, source):
    """Draw the study pipeline as a row of boxes joined by arrows.

    Parameters
    ----------
    stages : list of (str, str)
        Steps from left to right, each a bold name and a short
        description.
    title, subtitle, source : str
        Takeaway title, reading guide and source line.

    Returns
    -------
    matplotlib.figure.Figure
        The drawn figure.
    """
    fig, ax = viz.new_figure(viz.FULL, 2.7)
    ax.set_xlim(-1, 101)
    ax.set_ylim(0, 13)
    ax.axis("off")
    gap = 2.4
    width = (100 - (len(stages) - 1) * gap) / len(stages)
    for i, (head, body) in enumerate(stages):
        x = i * (width + gap)
        color = viz.SECOND if i == len(stages) - 1 else viz.ACCENT
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (x, 3),
                width,
                7.5,
                boxstyle="round,pad=0.3,rounding_size=1.0",
                facecolor=viz.PAPER,
                edgecolor=color,
                lw=1.2,
            )
        )
        ax.text(
            x + width / 2,
            9.7,
            head,
            ha="center",
            va="top",
            fontsize=7.5,
            fontweight="semibold",
        )
        ax.text(
            x + width / 2,
            7.4,
            body,
            ha="center",
            va="top",
            fontsize=6.4,
            color=viz.MUTED,
            linespacing=1.3,
        )
        if i:
            ax.annotate(
                "",
                xy=(x - 0.3, 6.75),
                xytext=(x - gap + 0.3, 6.75),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": viz.CONTEXT,
                    "lw": 1.0,
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
            )
    viz.headline(fig, title, subtitle)
    viz.source_line(fig, source)
    return fig


def win_rate_figure(win_rates, threshold, title, subtitle, source):
    """Histogram of win rates with the target threshold marked.

    Parameters
    ----------
    win_rates : pandas.Series
        Win rate of each team in the modelling sample.
    threshold : float
        Win rate at which a team counts as winning.
    title, subtitle, source : str
        Figure text.

    Returns
    -------
    matplotlib.figure.Figure
        The drawn figure.
    """
    fig, ax = viz.new_figure(viz.FULL, 3.0)
    bins = np.arange(-0.025, 1.026, 0.05)
    counts, edges = np.histogram(win_rates, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    colors = [viz.ACCENT if c >= threshold else viz.CONTEXT for c in centres]
    ax.bar(centres, counts, width=0.045, color=colors)
    ax.axvline(threshold, color=viz.INK, lw=0.8, ls=(0, (3, 2)))
    ax.annotate(
        f"threshold {threshold:.2f}",
        (threshold, counts.max()),
        xytext=(-4, 0),
        textcoords="offset points",
        fontsize=7.5,
        ha="right",
        va="top",
    )
    ax.set_xlabel("Win rate (wins over games played)")
    ax.set_ylabel("Teams")
    ax.set_xlim(0, 1)
    viz.headline(fig, title, subtitle)
    viz.source_line(fig, source)
    return fig


def usage_figure(usage, top, title, subtitle, source):
    """Use and winning share of the most used Pokemon.

    Parameters
    ----------
    usage : pandas.DataFrame
        Output of :func:`vgcwin.explore.pokemon_usage`.
    top : int
        Number of Pokemon to show.
    title, subtitle, source : str
        Figure text.

    Returns
    -------
    matplotlib.figure.Figure
        The drawn figure.
    """
    rows = usage.head(top).iloc[::-1]
    fig, (left, right) = viz.new_figure(
        viz.FULL, 3.9, ncols=2, sharey=True, width_ratios=[1, 1]
    )
    y = np.arange(len(rows))
    left.barh(y, rows["share_of_teams"] * 100, color=viz.CONTEXT)
    left.set_yticks(y, rows["pokemon"])
    left.set_xlabel("Teams using it (%)")
    left.grid(axis="x")
    left.grid(axis="y", visible=False)
    overall = (usage["share_winning"] * usage["teams"]).sum()
    overall /= usage["teams"].sum()
    right.axvline(overall * 100, color=viz.MUTED, lw=0.8)
    colors = [
        viz.ACCENT if s > overall else viz.SECOND
        for s in rows["share_winning"]
    ]
    right.scatter(rows["share_winning"] * 100, y, color=colors, zorder=3)
    right.set_xlabel("Of those teams, share winning (%)")
    right.grid(axis="x")
    right.grid(axis="y", visible=False)
    viz.headline(fig, title, subtitle)
    viz.source_line(fig, source)
    return fig


def association_figure(table, labels, title, subtitle, source):
    """Dot-and-interval plot of winning-share differences.

    Parameters
    ----------
    table : pandas.DataFrame
        Rows of :func:`vgcwin.explore.feature_association` to show,
        in plotting order from top to bottom.
    labels : list of str
        Display label of each row.
    title, subtitle, source : str
        Figure text.

    Returns
    -------
    matplotlib.figure.Figure
        The drawn figure.
    """
    fig, ax = viz.new_figure(viz.FULL, 0.6 + 0.24 * len(table))
    y = np.arange(len(table))[::-1]
    diff = table["difference"].to_numpy() * 100
    low = table["ci_low"].to_numpy() * 100
    high = table["ci_high"].to_numpy() * 100
    colors = [viz.ACCENT if d > 0 else viz.SECOND for d in diff]
    ax.hlines(y, low, high, color=colors, lw=1.4)
    ax.scatter(diff, y, color=colors, zorder=3, s=18)
    ax.axvline(0, color=viz.MUTED, lw=0.8)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Winning share with the feature minus without (points)")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    viz.headline(fig, title, subtitle)
    viz.source_line(fig, source)
    return fig


def curves_figure(curves, specs, title, subtitle, source):
    """Training and validation accuracy across each model's grid.

    Parameters
    ----------
    curves : pandas.DataFrame
        Second output of :func:`vgcwin.models.evaluate`.
    specs : list of vgcwin.models.ModelSpec
        Models to draw, one panel each.
    title, subtitle, source : str
        Figure text.

    Returns
    -------
    matplotlib.figure.Figure
        The drawn figure.
    """
    fig, axes = viz.new_figure(viz.FULL, 4.6, nrows=2, ncols=3, sharey=True)
    for ax, spec in zip(axes.flat, specs, strict=True):
        rows = curves.loc[curves["model"] == spec.name]
        mean = rows.groupby("value")[
            ["train_accuracy", "validation_accuracy"]
        ].agg(["mean", "std"])
        x = mean.index.to_numpy(dtype=float)
        for col, color, name in (
            ("train_accuracy", viz.CONTEXT, "train"),
            ("validation_accuracy", viz.ACCENT, "validation"),
        ):
            m, s = mean[(col, "mean")], mean[(col, "std")]
            ax.plot(x, m, color=color, lw=1.4)
            ax.fill_between(x, m - s, m + s, color=color, alpha=0.2, lw=0)
            viz.label_end(ax, x[-1], m.iloc[-1], name, color=color)
        if spec.param in ("C", "learning_rate"):
            ax.set_xscale("log")
        ax.set_title(spec.label, fontsize=8.5)
        ax.set_xlabel(spec.param, fontsize=7.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("Accuracy")
    viz.headline(fig, title, subtitle)
    viz.source_line(fig, source)
    return fig


def models_figure(test, summary, title, subtitle, source):
    """Test accuracy of each model over splits against the chance bar.

    Parameters
    ----------
    test : pandas.DataFrame
        First output of :func:`vgcwin.models.evaluate`.
    summary : pandas.DataFrame
        Output of :func:`vgcwin.models.summarise`.
    title, subtitle, source : str
        Figure text.

    Returns
    -------
    matplotlib.figure.Figure
        The drawn figure.
    """
    order = summary["model"].tolist()[::-1]
    labels = summary.set_index("model")["label"]
    fig, ax = viz.new_figure(viz.FULL, 2.9)
    bar = test["pcc_125"].mean()
    ax.axvline(bar, color=viz.INK, lw=0.8, ls=(0, (3, 2)))
    ax.set_ylim(-0.6, len(order) - 0.1)
    ax.annotate(
        f"1.25 x chance = {bar:.3f}",
        (bar, len(order) - 0.35),
        xytext=(4, 0),
        textcoords="offset points",
        fontsize=7.5,
        va="center",
    )
    for i, name in enumerate(order):
        acc = test.loc[test["model"] == name, "accuracy"].to_numpy()
        jitter = np.linspace(-0.18, 0.18, len(acc))
        ax.scatter(acc, i + jitter, s=7, color=viz.CONTEXT, zorder=2)
        mean, sd = acc.mean(), acc.std(ddof=1)
        color = viz.ACCENT if mean > bar else viz.SECOND
        ax.hlines(i, mean - 1.96 * sd, mean + 1.96 * sd, color=color, lw=1.6)
        ax.scatter([mean], [i], color=color, s=30, zorder=3)
    ax.set_yticks(range(len(order)), [labels[n] for n in order])
    ax.set_xlabel("Test accuracy")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    viz.headline(fig, title, subtitle)
    viz.source_line(fig, source)
    return fig


def importance_figure(table, labels, title, subtitle, source):
    """Permutation importance of the top features with spread.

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
    fig, ax = viz.new_figure(viz.FULL, 0.6 + 0.24 * len(table))
    y = np.arange(len(table))[::-1]
    mean = table["importance_mean"].to_numpy() * 100
    sd = table["importance_std"].to_numpy() * 100
    ax.hlines(y, mean - sd, mean + sd, color=viz.ACCENT, lw=1.4)
    ax.scatter(mean, y, color=viz.ACCENT, s=18, zorder=3)
    ax.axvline(0, color=viz.MUTED, lw=0.8)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Drop in test accuracy when shuffled (points)")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    viz.headline(fig, title, subtitle)
    viz.source_line(fig, source)
    return fig


def confusion_figure(matrix, class_names, title, subtitle, source):
    """Pooled confusion matrix as a labelled heat map.

    Parameters
    ----------
    matrix : pandas.DataFrame
        Output of :func:`vgcwin.models.pooled_confusion`.
    class_names : list of str
        Names of classes 0 and 1.
    title, subtitle, source : str
        Figure text.

    Returns
    -------
    matplotlib.figure.Figure
        The drawn figure.
    """
    fig, ax = viz.new_figure(viz.HALF + 0.6, 3.0)
    values = matrix.to_numpy()
    shares = values / values.sum(axis=1, keepdims=True)
    ax.imshow(shares, cmap="house_seq", vmin=0, vmax=1)
    for (i, j), count in np.ndenumerate(values):
        ax.text(
            j,
            i,
            f"{count:,}\n{shares[i, j]:.0%} of row",
            ha="center",
            va="center",
            fontsize=7.5,
            color=viz.PAPER if shares[i, j] > 0.5 else viz.INK,
        )
    ax.set_xticks([0, 1], class_names)
    ax.set_yticks([0, 1], class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Observed")
    ax.grid(False)
    viz.headline(fig, title, subtitle)
    viz.source_line(fig, source)
    return fig
