"""Draw the report figures from the files in ``results/``.

Run from the repository root after the other scripts::

    python scripts/make_figures.py

Each figure is saved to ``figures/`` as PNG, SVG and PDF with an alt
text file. Every number and every name in a title, subtitle or alt
text is read from the result files, so a rerun keeps them true.
"""

import math

import matplotlib.pyplot as plt
import pandas as pd

from vgcwin import config, figures, viz
from vgcwin.dataset import feature_label, in_sample
from vgcwin.figures import wilson_interval
from vgcwin.models import SPEC_BY_NAME

R = config.RESULTS
TOP_POKEMON = 15
SHARE_RANGE = (0.05, 0.95)
POSITIVE_ROWS, NEGATIVE_ROWS = 8, 6
IMPORTANCE_ROWS = 12
ALPHA = 0.05


def source(count, unit="teams"):
    """Return the source line shared by the figures.

    Parameters
    ----------
    count : int
        Number of rows the figure draws on.
    unit : str, optional
        What the rows are.

    Returns
    -------
    str
        The source line.
    """
    return (
        "Limitless standings of six Pokemon Champions Regulation M-A "
        f"events, April 2026; {count:,} {unit}"
    )


def save(fig, name, alt):
    """Save one figure with its alt text and close it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure.
    name : str
        File stem in ``figures/``.
    alt : str
        Alt text stating the finding.
    """
    viz.save(fig, name, folder=config.FIGURES, alt=alt)
    plt.close(fig)


def short_label(feature, owners):
    """Label a flag with the Pokemon that carries it most.

    Parameters
    ----------
    feature : str
        Feature column.
    owners : pandas.Series
        Owner per feature, from ``results/flag_owners.csv``.

    Returns
    -------
    str
        For example ``Aqua Jet · Basculegion``.
    """
    label = feature_label(feature)
    name, _, kind = label.partition(" (")
    owner = owners.get(feature)
    if isinstance(owner, str):
        return f"{name} · {owner}"
    return f"{name} {kind.rstrip(')')}".strip() if kind else name


def join_names(names):
    """Join names as ``a``, ``a and b`` or ``a, b and c``.

    Parameters
    ----------
    names : list of str
        Names to join.

    Returns
    -------
    str
        The joined names.
    """
    names = list(names)
    return (
        names[0]
        if len(names) == 1
        else ", ".join(names[:-1]) + f" and {names[-1]}"
    )


def model_group(tied):
    """Name the models that tie for the best mean accuracy.

    Parameters
    ----------
    tied : pandas.DataFrame
        Rows of the model summary within 0.005 of the best mean.

    Returns
    -------
    str
        ``two linear SVMs`` when only the two SVMs tie, else their
        joined labels.
    """
    if set(tied["model"]) == {"svm_l1", "svm_l2"}:
        return "two linear SVMs"
    return join_names(tied["label"])


def funnel(counts, n):
    """Draw Figure 1, the entries kept at each step."""
    total = counts.loc["total"]
    main = int(counts.loc[config.MAIN_EVENT, "modelling"])
    small = n - main
    small_winning = int(
        total["winning"] - counts.loc[config.MAIN_EVENT, "winning"]
    )
    removed = int(total["dropped"] + total["under_min_games"])
    stages = [
        ("Scraped, six events", int(total["scraped"]), ""),
        (
            "Well-formed sheets",
            int(total["clean"]),
            f"{int(total['malformed'])} malformed removed",
        ),
        (
            "Finished, 8+ games",
            n,
            f"{removed:,} dropped or under 8 games removed",
        ),
    ]
    fig = figures.funnel_figure(
        stages,
        [("main", main), ("small", small)],
        f"{main / n:.0%} of the {n:,} modelled teams come from one event",
        f"Entries kept at each step; the last bar splits into the Grand "
        f"Champions Festival (dark, {main:,}) and five small events "
        f"(light, {small}), where {small_winning} of {small} teams are "
        f"winning",
        source(int(total["scraped"]), "entries"),
    )
    save(
        fig,
        "fig01_pipeline",
        f"Three bars shrink from {int(total['scraped']):,} scraped entries "
        f"to {int(total['clean']):,} well-formed sheets and {n:,} teams "
        f"that finished with eight or more games; {main:,} of those come "
        f"from the Grand Champions Festival.",
    )


def records(teams, n):
    """Draw Figure 2, nine-round records with the winning cut."""
    nine = teams[
        in_sample(teams)
        & (teams["games"] == config.NINE_ROUNDS)
        & (teams["tournament"] == config.MAIN_EVENT)
    ]
    table = (
        nine.groupby(["wins", "losses"]).size().rename("teams").reset_index()
    )
    table = table.sort_values("wins").reset_index(drop=True)
    need = math.ceil(config.WIN_THRESHOLD * config.NINE_ROUNDS)
    below = table.loc[table["wins"] == need - 1, "teams"].iloc[0]
    above = table.loc[table["wins"] == need, "teams"].iloc[0]
    fig = figures.records_figure(
        table,
        need,
        f"Winning means {need}-{config.NINE_ROUNDS - need} or better, "
        "one game above the most common losing record",
        f"Teams of the main event that finished nine rounds "
        f"({len(nine):,} of {n:,}); blue records reach the "
        f"{config.WIN_THRESHOLD} win-rate threshold",
        source(len(nine)),
    )
    save(
        fig,
        "fig02_win_rate",
        f"Bar chart of nine-round records: {below} teams went "
        f"{need - 1}-{config.NINE_ROUNDS - need + 1} and {above} went "
        f"{need}-{config.NINE_ROUNDS - need}, the first winning record.",
    )


def usage(overall, n):
    """Draw Figure 3, use and winning share of the top Pokemon."""
    table = pd.read_csv(R / "pokemon_usage.csv")
    top = table.head(TOP_POKEMON).copy()
    wins = (top["share_winning"] * top["teams"]).round()
    top["low"], top["high"] = wilson_interval(wins, top["teams"])
    above = top[top["low"] > overall].sort_values(
        "share_winning", ascending=False
    )
    below = top[top["high"] < overall]
    lead = table.iloc[0]
    fig = figures.usage_figure(
        table,
        TOP_POKEMON,
        overall,
        f"{join_names(above['pokemon'].head(3))} teams reach the threshold "
        "most often",
        f"The {TOP_POKEMON} most used Pokemon ({lead['pokemon']} is on "
        f"{lead['share_of_teams']:.0%} of teams); dots coloured where the "
        "95% Wilson interval excludes the share for all teams",
        source(n),
    )
    save(
        fig,
        "fig03_usage",
        f"Of the {TOP_POKEMON} most used Pokemon, "
        f"{join_names(above['pokemon'])} teams win above the "
        f"{overall:.0%} of all teams and {join_names(below['pokemon'])} "
        "teams below it; the others overlap it.",
    )


def association(n):
    """Draw Figure 4, the largest winning-share gaps by flag."""
    table = pd.read_csv(R / "feature_association.csv")
    owners = pd.read_csv(R / "flag_owners.csv").set_index("feature")["owner"]
    shown = table[table["share_with"].between(*SHARE_RANGE)]
    positive = shown[shown["difference"] > 0].head(POSITIVE_ROWS)
    negative = shown[shown["difference"] < 0].tail(NEGATIVE_ROWS)
    rows = pd.concat([positive, negative])
    clear = positive[positive["p_holm"] < ALPHA]["feature"].map(owners)
    leaders = list(dict.fromkeys(clear.dropna()))
    family = int(table["p_value"].notna().sum())
    fig = figures.association_figure(
        rows,
        [short_label(f, owners) for f in rows["feature"]],
        ALPHA,
        f"Flags of {join_names(leaders)} show the largest gaps",
        "Winning share with each flag minus without, with 95% bootstrap "
        f"intervals; coloured where the gap holds after a Holm correction "
        f"across {family} flags",
        source(n),
    )
    top = rows.iloc[0]
    save(
        fig,
        "fig04_association",
        f"Teams with {short_label(top['feature'], owners)} reach the "
        f"threshold {top['difference'] * 100:.0f} points more often; "
        f"{len(rows) - int((rows['p_holm'] < ALPHA).sum())} of the "
        f"{len(rows)} gaps shown do not hold after the Holm correction.",
    )


def curves(summary, bar, n):
    """Draw Figure 5, training and validation curves."""
    table = pd.read_csv(R / "model_curves.csv")
    specs = [SPEC_BY_NAME[m] for m in summary["model"]]
    chosen = summary.set_index("model")["chosen_mode"].to_dict()
    mean = table.groupby(["model", "value"])["validation_accuracy"].mean()
    high = mean.max()
    relation = "under" if high < bar else "reaching"
    fig = figures.curves_figure(
        table,
        specs,
        chosen,
        bar,
        f"The best validation accuracy on any grid is {high:.3f}, "
        f"{relation} the {bar:.3f} bar",
        "Mean training and validation accuracy in five-fold "
        "cross-validation, band of one standard deviation over 20 "
        "splits; ring marks the value chosen most often",
        source(n),
    )
    save(
        fig,
        "fig05_curves",
        f"Six panels of accuracy against each model's hyperparameter; "
        f"the highest mean validation accuracy, {high:.3f}, sits "
        f"{relation} the dashed bar at {bar:.3f}.",
    )


def models(summary, bar, n):
    """Draw Figure 6, test accuracy of every model."""
    test = pd.read_csv(R / "model_test.csv")
    best = summary.iloc[0]
    tied = summary[summary["accuracy_mean"] >= best["accuracy_mean"] - 0.005]
    clears = (summary["accuracy_ci_low"] > bar).any()
    if clears:
        title = f"The {best['label']} clears the {bar:.3f} bar"
    else:
        title = (
            f"No model clears the {bar:.3f} bar; the {model_group(tied)} "
            f"come closest at {best['accuracy_mean']:.3f}"
        )
    fig = figures.models_figure(
        test,
        summary,
        tied["model"].tolist(),
        title,
        "Test accuracy in 20 splits (dots) and their middle 95% (thin "
        "line); mean (tick) with its corrected 95% interval (thick line)",
        source(n),
    )
    save(
        fig,
        "fig06_models",
        f"Dot plot of six models' test accuracy; the best mean is "
        f"{best['accuracy_mean']:.3f} with a corrected interval of "
        f"{best['accuracy_ci_low']:.3f} to {best['accuracy_ci_high']:.3f}, "
        f"which contains the {bar:.3f} bar.",
    )


def confusion(summary, n):
    """Draw Figure 7, the confusion matrix of the best model."""
    spec = SPEC_BY_NAME[summary.iloc[0]["model"]]
    matrix = pd.read_csv(R / "confusion.csv", index_col=0)
    splits = config.N_SPLITS
    rates = matrix.to_numpy().diagonal() / matrix.to_numpy().sum(axis=1)
    fig = figures.confusion_figure(
        matrix,
        splits,
        ["below", "winning"],
        f"{rates[0]:.0%} of below-threshold and {rates[1]:.0%} of winning "
        "teams are labelled correctly",
        f"{spec.label}, mean counts per test split of "
        f"{round(n * config.TEST_SIZE)} teams over {splits} splits",
        source(n),
    )
    save(
        fig,
        "fig07_confusion",
        f"Two by two table for the {spec.label}: {rates[0]:.0%} of "
        f"below-threshold teams and {rates[1]:.0%} of winning teams are "
        "labelled correctly.",
    )


def importance(summary, n):
    """Draw Figure 8, permutation importance of the best model."""
    spec = SPEC_BY_NAME[summary.iloc[0]["model"]]
    owners = pd.read_csv(R / "flag_owners.csv").set_index("feature")["owner"]
    table = pd.read_csv(R / "feature_importance.csv").head(IMPORTANCE_ROWS)
    steady = int((table["importance_p025"] > 0).sum())
    names = [short_label(f, owners) for f in table["feature"]]
    first = feature_label(table.iloc[0]["feature"]).split(" (")[0]
    second = feature_label(table.iloc[1]["feature"]).split(" (")[0]
    fig = figures.importance_figure(
        table,
        names,
        f"Shuffling {first} or {second} costs the {spec.label} the most "
        "accuracy",
        f"Mean drop in test accuracy when one feature is shuffled, with "
        f"the middle 95% over 20 splits; blue where the drop stays above "
        f"zero ({steady} of the {IMPORTANCE_ROWS} largest)",
        source(n),
    )
    save(
        fig,
        "fig08_importance",
        f"Shuffling {first} lowers accuracy by "
        f"{table.iloc[0]['importance_mean'] * 100:.1f} points and "
        f"{second} by {table.iloc[1]['importance_mean'] * 100:.1f}; "
        f"{steady} of the {IMPORTANCE_ROWS} largest drops stay above "
        "zero in 97.5% of splits.",
    )


def main():
    """Draw and save every figure."""
    counts = pd.read_csv(R / "filter_counts.csv").set_index("tournament")
    balance = pd.read_csv(R / "target_balance.csv").iloc[0]
    summary = pd.read_csv(R / "model_summary.csv")
    teams = pd.read_csv(config.TEAMS_FILE)
    n = int(balance["teams"])
    bar = float(balance["pcc_125"])
    funnel(counts, n)
    records(teams, n)
    usage(float(balance["share_winning"]), n)
    association(n)
    curves(summary, bar, n)
    models(summary, bar, n)
    confusion(summary, n)
    importance(summary, n)


if __name__ == "__main__":
    main()
