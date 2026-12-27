"""Draw the report figures from the files in ``results/``.

Run from the repository root after the other scripts::

    python scripts/make_figures.py

Each figure is saved to ``figures/`` as PNG, SVG and PDF with an alt
text file. Numbers in titles are read from the result files.
"""

import matplotlib.pyplot as plt
import pandas as pd

from vgcwin import config, figures, viz
from vgcwin.dataset import (
    feature_columns,
    feature_label,
    modelling_sample,
)
from vgcwin.models import SPEC_BY_NAME, SPECS

R = config.RESULTS


def source(count, unit="teams"):
    """Source line shared by the figures."""
    return (
        "Limitless standings of six Pokemon Champions Regulation M-A "
        f"events, April 2026; {count:,} {unit}"
    )


def save(fig, name, alt):
    """Save one figure and close it."""
    viz.save(fig, name, folder=config.FIGURES, alt=alt)
    plt.close(fig)


def main():
    """Draw and save every figure."""
    counts = pd.read_csv(R / "filter_counts.csv").set_index("tournament")
    total = counts.loc["total"]
    balance = pd.read_csv(R / "target_balance.csv").iloc[0]
    table = pd.read_csv(config.FEATURES_FILE)
    sample = modelling_sample(table)
    n_features = len(feature_columns(sample))
    n = int(balance["teams"])
    src = source(n)

    stages = [
        ("Scrape", f"6 events\n{total['scraped']:,} entries"),
        ("Clean", f"{total['malformed']} malformed\nsheets removed"),
        ("Features", f"{n_features} per team\nstats, moves, types"),
        ("Sample", f"finished, 8+ games\n{n:,} teams"),
        ("Classify", "6 models\n20 splits, 5-fold CV"),
    ]
    fig = figures.pipeline_figure(
        stages,
        f"{total['scraped']:,} scraped entries become {n:,} modelled teams",
        "Steps of the study, with the entries kept at each one",
        source(int(total["scraped"]), "entries"),
    )
    save(
        fig,
        "fig01_pipeline",
        "Flow of five boxes from scraping six tournaments to classifying "
        f"{n:,} teams with six models over 20 splits.",
    )

    fig = figures.win_rate_figure(
        sample["win_rate_exact"],
        config.WIN_THRESHOLD,
        f"The {config.WIN_THRESHOLD} threshold splits the teams almost "
        "in half",
        f"Win rate of teams that finished with at least "
        f"{config.MIN_GAMES} games; blue bars count as winning "
        f"({int(balance['winning'])} of {n:,})",
        src,
    )
    save(
        fig,
        "fig02_win_rate",
        "Histogram of team win rates with a dashed line at "
        f"{config.WIN_THRESHOLD}; {int(balance['winning'])} of {n} teams "
        "lie at or above it.",
    )

    usage = pd.read_csv(R / "pokemon_usage.csv")
    top = usage.head(15)
    lead = top.iloc[0]
    best = top.sort_values("share_winning", ascending=False).head(3)
    fig = figures.usage_figure(
        usage,
        15,
        f"{lead['pokemon']} is on {lead['share_of_teams']:.0%} of teams; "
        f"{', '.join(best['pokemon'].iloc[:2])} and "
        f"{best['pokemon'].iloc[2]} teams win most often",
        "Fifteen most used Pokemon: share of teams using each, and the "
        "share of those teams that reach the threshold "
        "(line: all teams)",
        src,
    )
    save(
        fig,
        "fig03_usage",
        "Two panels for the fifteen most used Pokemon: bars of the share "
        "of teams using each, and dots of the winning share of those "
        "teams against the overall share.",
    )

    assoc = pd.read_csv(R / "feature_association.csv")
    shown = assoc[assoc["share_with"].between(0.05, 0.95)]
    shown = pd.concat([shown.head(8), shown.tail(6)])
    fig = figures.association_figure(
        shown,
        [feature_label(f) for f in shown["feature"]],
        "Kits of Basculegion and Kingambit carry the largest winning gaps",
        "Winning share of teams with each flag minus teams without it, "
        "with 95% bootstrap intervals; flags held by 5% to 95% of teams",
        src,
    )
    save(
        fig,
        "fig04_association",
        "Dot and interval plot of the eight flags with the largest "
        "positive and the six with the largest negative difference in "
        "winning share.",
    )

    curves = pd.read_csv(R / "model_curves.csv")
    fig = figures.curves_figure(
        curves,
        SPECS,
        "Validation accuracy stays near 0.6 across every model's grid",
        "Mean training and validation accuracy in five-fold "
        "cross-validation, with one standard deviation over 20 splits",
        src,
    )
    save(
        fig,
        "fig05_curves",
        "Six panels of training and validation accuracy against each "
        "model's hyperparameter; validation accuracy stays between "
        "about 0.55 and 0.62.",
    )

    test = pd.read_csv(R / "model_test.csv")
    summary = pd.read_csv(R / "model_summary.csv")
    top_model = summary.iloc[0]
    fig = figures.models_figure(
        test,
        summary,
        f"The best model reaches {top_model['accuracy_mean']:.3f}, just "
        f"under the {balance['pcc_125']:.3f} bar",
        "Test accuracy in each of 20 splits (gray), mean and 95% range "
        "(colour); dashed line at 1.25 times the proportional chance "
        "rate",
        src,
    )
    save(
        fig,
        "fig06_models",
        "Dot plot of test accuracy for six models over 20 splits with "
        f"a dashed line at {balance['pcc_125']:.3f}; every mean lies "
        "left of the line.",
    )

    spec = SPEC_BY_NAME[top_model["model"]]
    importance = pd.read_csv(R / "feature_importance.csv").head(12)
    fig = figures.importance_figure(
        importance,
        [feature_label(f) for f in importance["feature"]],
        f"{feature_label(importance['feature'].iloc[0]).split(' (')[0]} "
        f"and {feature_label(importance['feature'].iloc[1]).split(' (')[0]}"
        f" matter most to the {spec.label}",
        "Mean drop in test accuracy when one feature is shuffled, with "
        "one standard deviation over 20 splits; twelve largest",
        src,
    )
    save(
        fig,
        "fig07_importance",
        "Dot and interval plot of the twelve features whose shuffling "
        "lowers test accuracy most.",
    )

    matrix = pd.read_csv(R / "confusion.csv", index_col=0)
    hits = matrix.to_numpy().diagonal() / matrix.to_numpy().sum(axis=1)
    fig = figures.confusion_figure(
        matrix,
        ["below", "winning"],
        f"About {hits.mean():.0%} of each class is labelled correctly",
        f"{spec.label}, test predictions summed over 20 splits",
        src,
    )
    save(
        fig,
        "fig08_confusion",
        "Two by two confusion matrix with counts and row shares for the "
        f"{spec.label}.",
    )


if __name__ == "__main__":
    main()
