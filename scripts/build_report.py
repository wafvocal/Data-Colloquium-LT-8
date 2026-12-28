"""Build the technical report, ``main.ipynb``, from ``results/``.

Every number in the report's prose is read from a file in
``results/``, the generated data tables or ``vgcwin.config`` when the
notebook is built, so the text follows the outputs on every rerun.
The three figures quoted from the colloquium version are read from
its archived notebook. Code cells reload the result files and print
the tables, so a reader can check each number. Run after every other
script; the notebook is executed in place so its tables are stored
with it::

    python scripts/build_report.py
"""

import json
import re
import string

import nbformat as nbf
import pandas as pd
from nbconvert.preprocessors import ExecutePreprocessor

from vgcwin import config, models
from vgcwin.clean import load_tournaments
from vgcwin.dataset import feature_columns, feature_label, in_sample
from vgcwin.figures import wilson_interval

R = config.RESULTS
V0_NOTEBOOK = (
    config.ROOT / "archive" / "v0-baseline" / "MODELING_class_FINAL.ipynb"
)
V0_ROWS = config.ROOT / "archive" / "v0-baseline" / "Final Data"


def pct(value, digits=0):
    """Format a share as a percentage string.

    Parameters
    ----------
    value : float
        Share between 0 and 1.
    digits : int, optional
        Decimal places.

    Returns
    -------
    str
        For example ``95.7%``.
    """
    return f"{value * 100:.{digits}f}%"


def words(count):
    """Spell out counts under ten, as house style asks.

    Parameters
    ----------
    count : int
        A count.

    Returns
    -------
    str
        ``two`` for 2, ``12`` for 12.
    """
    spelled = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
    ]
    return spelled[count] if 0 <= count < 10 else f"{count:,}"


def short_model(label):
    """Shorten ``Linear SVM (L1)`` to ``L1 machine`` for running text.

    Parameters
    ----------
    label : str
        Model label from the summary table.

    Returns
    -------
    str
        The short name, or the label unchanged for other models.
    """
    match = re.match(r"Linear SVM \((L\d)\)", label)
    return f"{match[1]} machine" if match else label


def join_names(names):
    """Join names as ``a``, ``a and b`` or ``a, b and c``.

    Parameters
    ----------
    names : iterable of str
        Names to join.

    Returns
    -------
    str
        The joined names.
    """
    names = list(names)
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + f" and {names[-1]}"


def v0_metrics():
    """Read the colloquium version's reported gradient boosting scores.

    Returns
    -------
    dict
        Accuracy, precision and recall as printed in the archived
        notebook, and the number of rows it modelled.
    """
    cells = json.loads(V0_NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    text = ""
    for cell in cells:
        for output in cell.get("outputs", []):
            text += "".join(output.get("text", ""))
    found = {
        key: float(re.search(rf"{label}: ([0-9.]+)", text)[1])
        for key, label in (
            ("acc", "Accuracy"),
            ("prec", "Precision"),
            ("rec", "Recall"),
        )
    }
    found["rows"] = len(
        pd.read_csv(V0_ROWS / "Updated_Final_Tournament_Dataset.csv")
    )
    return found


def data_numbers(n):
    """Fill ``n`` with the numbers of the data sections."""
    counts = pd.read_csv(R / "filter_counts.csv").set_index("tournament")
    total = counts.loc["total"]
    main = counts.loc[config.MAIN_EVENT]
    small = counts.drop(index=["total", config.MAIN_EVENT])
    n["scraped"] = f"{total['scraped']:,}"
    n["malformed"] = f"{total['malformed']:,}"
    n["malformed_share"] = pct(total["malformed"] / total["scraped"], 1)
    n["clean"] = f"{total['clean']:,}"
    n["dropped"] = f"{total['dropped']:,}"
    n["dropped_share"] = pct(total["dropped"] / total["clean"])
    n["short"] = f"{total['under_min_games']:,}"
    n["sample"] = f"{total['modelling']:,}"
    n["sample_share"] = pct(total["modelling"] / total["clean"], 1)
    n["winning"] = f"{total['winning']:,}"
    n["main_scraped"] = f"{main['scraped']:,}"
    n["main_scraped_share"] = pct(main["scraped"] / total["scraped"])
    n["main_sample"] = f"{main['modelling']:,}"
    n["main_sample_share"] = pct(main["modelling"] / total["modelling"], 1)
    n["small_lo"] = f"{small['scraped'].min()}"
    n["small_hi"] = f"{small['scraped'].max()}"
    small_n, small_w = small["modelling"].sum(), small["winning"].sum()
    n["small_win_text"] = (
        f"all {small_n} of their sample teams are"
        if small_n == small_w
        else f"{small_w} of their {small_n} sample teams are"
    )

    raw = load_tournaments()
    teams = pd.read_csv(config.TEAMS_FILE)
    n["place_na"] = f"{raw['Place'].isna().sum()}"
    n["clean_place_na"] = f"{teams['Place'].isna().sum()}"
    finished = teams[~teams["dropped"]]
    small_rounds = (
        finished[finished["tournament"] != config.MAIN_EVENT]
        .groupby("tournament")["games"]
        .min()
    )
    n["swiss_lo"] = f"{small_rounds.min()}"
    n["swiss_hi"] = f"{small_rounds.max()}"
    main_games = finished.loc[
        finished["tournament"] == config.MAIN_EVENT, "games"
    ]
    n["day_two"] = f"{main_games[main_games > config.NINE_ROUNDS].mode()[0]}"
    sample = teams[in_sample(teams)]
    nine = sample[
        (sample["games"] == config.NINE_ROUNDS)
        & (sample["tournament"] == config.MAIN_EVENT)
    ]
    other = sample.drop(index=nine.index)
    n["nine"] = f"{len(nine):,}"
    n["five_four"] = f"{(nine['wins'] == 5).sum()}"
    n["six_three"] = f"{(nine['wins'] == 6).sum()}"
    n["other"] = f"{len(other)}"
    n["other_win"] = pct(
        (other["win_rate_exact"] >= config.WIN_THRESHOLD).mean(), 1
    )
    n["wr_mean"] = f"{sample['win_rate_exact'].mean():.3f}"
    n["wr_median"] = f"{sample['win_rate_exact'].median():.3f}"
    n["wr_sd"] = f"{sample['win_rate_exact'].std():.3f}"
    n["wr_nine"] = f"{nine['win_rate_exact'].mean():.3f}"
    repeats = teams.groupby("Name")["tournament"].nunique().gt(1).sum()
    n["repeat_names"] = f"{repeats}"
    n["sample_repeat_rows"] = f"{sample['Name'].duplicated(keep=False).sum()}"
    stats = pd.read_csv(config.STATS_FILE)
    n["forms"] = f"{len(stats):,}"

    names = pd.read_csv(R / "name_matches.csv")
    n["names"] = f"{len(names)}"
    n["names_exact"] = f"{(names['status'] == 'exact').sum()}"
    n["names_fuzzy"] = f"{(names['status'] == 'fuzzy').sum()}"
    fix = pd.read_csv(R / "form_fix_changes.csv").set_index("feature")
    n["fix_any"] = f"{fix.loc['any_feature', 'sample_teams_changed']:,}"
    n["fix_bst"] = (
        f"{fix.loc['team_avg_base_stat_total', 'sample_teams_changed']:,}"
    )

    balance = pd.read_csv(R / "target_balance.csv").iloc[0]
    n["share_winning"] = pct(balance["share_winning"], 1)
    n["pcc"] = f"{balance['pcc']:.3f}"
    n["pcc_125"] = f"{balance['pcc_125']:.3f}"

    usage = pd.read_csv(R / "pokemon_usage.csv")
    n["lead_mon"] = usage.iloc[0]["pokemon"]
    n["lead_share"] = pct(usage.iloc[0]["share_of_teams"])
    n["n_species"] = f"{len(usage)}"
    top = usage.head(15).copy()
    wins = (top["share_winning"] * top["teams"]).round()
    top["low"], top["high"] = wilson_interval(wins, top["teams"])
    overall = balance["share_winning"]
    above = top[top["low"] > overall].sort_values(
        "share_winning", ascending=False
    )
    below = top[top["high"] < overall]
    n["above_names"] = join_names(above["pokemon"])
    n["below_names"] = join_names(below["pokemon"])

    corr = pd.read_csv(R / "stat_correlations.csv").set_index("stat")
    n["r_attack"] = f"{corr.loc['attack', 'correlation']:.3f}"
    n["r_hp"] = f"{corr.loc['hp', 'correlation']:.3f}"
    n["r_spatk"] = f"{corr.loc['sp_attack', 'correlation']:.3f}"


def result_numbers(n):
    """Fill ``n`` with the numbers of the results sections."""
    table = pd.read_csv(config.FEATURES_FILE)
    n["n_features"] = f"{len(feature_columns(table))}"
    n["top_moves"] = f"{config.TOP_MOVES}"
    n["top_abilities"] = f"{config.TOP_ABILITIES}"
    n["n_splits"] = f"{config.N_SPLITS}"
    n["seed_lo"] = f"{config.SEED}"
    n["seed_hi"] = f"{config.SEED + config.N_SPLITS - 1}"
    n["test_pct"] = pct(config.TEST_SIZE)
    n["train_pct"] = pct(1 - config.TEST_SIZE)

    assoc = pd.read_csv(R / "feature_association.csv").set_index("feature")
    owners = pd.read_csv(R / "flag_owners.csv").set_index("feature")
    n["family"] = f"{assoc['p_value'].notna().sum()}"
    n["holm_count"] = f"{(assoc['p_holm'] < 0.05).sum()}"
    for key, feat in (
        ("adapt", "ability_adaptability"),
        ("aqua", "move_aqua_jet"),
        ("kowtow", "move_kowtow_cleave"),
        ("flower", "ability_flower_veil"),
        ("intim", "ability_intimidate"),
    ):
        row = assoc.loc[feat]
        n[f"{key}_gap"] = f"{row['difference'] * 100:.1f}"
        n[f"{key}_lo"] = f"{row['ci_low'] * 100:.1f}"
        n[f"{key}_hi"] = f"{row['ci_high'] * 100:.1f}"
    n["adapt_owner_share"] = pct(
        owners.loc["ability_adaptability", "owner_share"]
    )
    n["intim_share"] = pct(assoc.loc["ability_intimidate", "share_with"])
    n["protect_share"] = pct(assoc.loc["move_protect", "share_with"], 2)
    negative = assoc[assoc["difference"] < 0]
    n["neg_holm"] = join_names(
        feature_label(f).split(" (")[0]
        for f in negative[negative["p_holm"] < 0.05].index
    )
    nine = pd.read_csv(R / "feature_association_nine_rounds.csv")
    nine = nine.set_index("feature")
    n["adapt_gap9"] = (
        f"{nine.loc['ability_adaptability', 'difference'] * 100:.1f}"
    )

    summary = pd.read_csv(R / "model_summary.csv").set_index("model")
    test = pd.read_csv(R / "model_test.csv")
    best_name = summary.index[0]
    best = summary.iloc[0]
    second = summary.iloc[1]
    n["best_acc"] = f"{best['accuracy_mean']:.3f}"
    n["best_lo"] = f"{best['accuracy_ci_low']:.3f}"
    n["best_hi"] = f"{best['accuracy_ci_high']:.3f}"
    n["best_auc"] = f"{best['roc_auc_mean']:.3f}"
    n["second_acc"] = f"{second['accuracy_mean']:.3f}"
    n["second_auc"] = f"{second['roc_auc_mean']:.3f}"
    splits = config.N_SPLITS
    first_n = round(best["share_beating_pcc_125"] * splits)
    second_n = round(second["share_beating_pcc_125"] * splits)
    n["beats_text"] = (
        f"each beat the bar in {first_n} of {splits} splits"
        if first_n == second_n
        else f"beat the bar in {first_n} and {second_n} of {splits} splits"
    )
    n["best_short"] = short_model(best["label"])
    n["second_short"] = short_model(second["label"])
    _, _, _, se = models.corrected_interval(
        test.loc[test["model"] == best_name, "accuracy"]
    )
    n["best_se"] = f"{se:.3f}"
    rest = summary.iloc[2:]
    n["rest_lo"] = f"{rest['accuracy_mean'].min():.3f}"
    n["rest_hi"] = f"{rest['accuracy_mean'].max():.3f}"
    n["rest_auc_lo"] = f"{rest['roc_auc_mean'].min():.3f}"
    n["rest_auc_hi"] = f"{rest['roc_auc_mean'].max():.3f}"
    n["rf_train"] = f"{summary.loc['rf', 'train_accuracy_mean']:.3f}"
    n["gbm_acc"] = f"{summary.loc['gbm', 'accuracy_mean']:.3f}"
    for key in ("svm_l2", "knn"):
        row = summary.loc[key]
        n[f"{key}_pick"] = f"{row['chosen_mode']:g}"
        n[f"{key}_pick_n"] = f"{round(row['chosen_mode_share'] * splits)}"
    curves = pd.read_csv(R / "model_curves.csv")
    mean_val = curves.groupby(["model", "value"])["validation_accuracy"].mean()
    n["val_max"] = f"{mean_val.max():.3f}"
    knn_curve = mean_val.loc["knn"]
    peak = knn_curve.idxmax()
    n["knn_peak_text"] = (
        "its mean validation curve also peaks there"
        if float(peak) == float(summary.loc["knn", "chosen_mode"])
        else f"its mean validation curve peaks at k = {peak:g}"
    )

    matrix = pd.read_csv(R / "confusion.csv", index_col=0).to_numpy()
    rates = matrix.diagonal() / matrix.sum(axis=1)
    n["recall_below"] = pct(rates[0])
    n["recall_win"] = pct(rates[1])
    n["test_teams"] = (
        f"{round(int(n['sample'].replace(',', '')) * config.TEST_SIZE)}"
    )

    imp = pd.read_csv(R / "feature_importance.csv")
    for i, key in enumerate(("imp1", "imp2")):
        feat = imp.iloc[i]["feature"]
        n[key] = feature_label(feat).split(" (")[0]
        n[f"{key}_owner"] = (
            owners.loc[feat, "owner"] if feat in owners.index else ""
        )
        n[f"{key}_val"] = f"{imp.iloc[i]['importance_mean'] * 100:.1f}"
    n["imp_steady"] = words((imp["importance_p025"] > 0).sum())
    ranks = imp.reset_index(drop=True)
    for key, feat in (
        ("rank_adapt", "ability_adaptability"),
        ("rank_kowtow", "move_kowtow_cleave"),
    ):
        n[key] = f"{ranks.index[ranks['feature'] == feat][0] + 1}"

    grouped = pd.read_csv(R / "grouped_split.csv")
    n["grp_acc"] = f"{grouped['accuracy'].mean():.3f}"
    n["grp_auc"] = f"{grouped['roc_auc'].mean():.3f}"

    sens = pd.read_csv(R / "sensitivity.csv")
    for pop, key in (
        ("nine_rounds_main_event", "s9"),
        ("with_dropped", "sd"),
    ):
        rows = sens[sens["population"] == pop]
        top = rows.sort_values("accuracy_mean", ascending=False).iloc[0]
        n[f"{key}_teams"] = f"{top['teams']:,}"
        n[f"{key}_label"] = short_model(
            models.SPEC_BY_NAME[top["model"]].label
        )
        n[f"{key}_acc"] = f"{top['accuracy_mean']:.3f}"
        n[f"{key}_lo"] = f"{top['accuracy_ci_low']:.3f}"
        n[f"{key}_hi"] = f"{top['accuracy_ci_high']:.3f}"
        n[f"{key}_bar"] = f"{top['pcc_125']:.3f}"
        n[f"{key}_major"] = f"{top['majority_rate']:.3f}"
    n["s9_auc"] = (
        f"{sens.loc[sens['population'] == 'nine_rounds_main_event', 'roc_auc_mean'].max():.3f}"
    )

    v0 = v0_metrics()
    n["v0_acc"] = f"{v0['acc']:.3f}"
    n["v0_prec"] = f"{v0['prec']:.3f}"
    n["v0_rec"] = f"{v0['rec']:.3f}"
    n["v0_rows"] = f"{v0['rows']:,}"


def numbers():
    """Return every number the prose quotes, read from the outputs."""
    n = {}
    data_numbers(n)
    result_numbers(n)
    return n


def md(text, n):
    """Return a Markdown cell with numbers filled in from ``n``."""
    return nbf.v4.new_markdown_cell(text.strip().format(**n))


def code(text):
    """Return a code cell."""
    return nbf.v4.new_code_cell(text.strip())


def figure(number, name, caption):
    """Return a Markdown cell with a figure and its caption."""
    return nbf.v4.new_markdown_cell(
        f"![Figure {number}](figures/{name}.png)\n\n"
        f"**Figure {number}.** {caption}"
    )


def table(number, caption):
    """Return a Markdown cell holding a table caption."""
    return nbf.v4.new_markdown_cell(f"**Table {number}.** {caption}")


SETUP = """
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)
pd.set_option("display.precision", 3)
RESULTS = Path("results")


def show(name, columns=None):
    \"\"\"Load one results table, keeping and renaming ``columns``.\"\"\"
    table = pd.read_csv(RESULTS / f"{name}.csv")
    if columns:
        table = table[list(columns)].rename(columns=columns)
    return table
"""


def front(n):
    """Return the title, abstract and introduction cells."""
    return [
        md(
            """
# Predicting winning teams from team sheets in six Pokémon Champions VGC tournaments, April 2026

*Data Colloquium, Learning Team 8. Restructured edition of the
colloquium project; the original notebooks are kept in
[`archive/v0-baseline`](archive/v0-baseline) and under the git tag
`v0-baseline`.*

## Abstract

Competitive Pokémon doubles players publish their team sheets on the
Limitless tournament platform, which lets a whole field's team choices
be compared with its results. This report asks whether a team's
composition, as written on its sheet, predicts whether the team wins
at least 57% of its games. Standings and sheets from six online
Regulation Set M-A events give {scraped} entries. Of these, {sample}
teams finished their event with at least eight games, and
{main_sample_share} of them come from one event. Each team is
described by {n_features} features covering base stats, common moves
and abilities, weather and speed-control archetypes, and defensive
type matchups. Six classifiers are tuned by five-fold cross-validation
inside each of {n_splits} stratified train and test splits. The two
linear support vector machines lead, and the better one reaches a
mean test accuracy of {best_acc}. Its corrected 95% interval, {best_lo}
to {best_hi}, contains the usefulness bar of {pcc_125}, set at 1.25
times the proportional chance rate. On the main event's nine-round
teams, which all played the same number of games, accuracy reaches
{s9_acc} against a bar of {s9_bar}. Team sheets therefore carry a
weak signal about results. Flags of Basculegion, Kingambit and
Floette-Eternal show the largest winning gaps, and the model relies
most on those of Basculegion and Sneasler. The report recommends adding
player history and match-level data before sheets are used to judge
individual teams.
""",
            n,
        ),
        md(
            """
## 1. Introduction

Video Game Championships (VGC) is the official competitive format of
Pokémon, played as doubles with a team of six from which four are
brought to each game. In April 2026 the community ran open online
events for the Pokémon Champions game under Regulation Set M-A, and
the Limitless platform published each player's standing, match record
and full team sheet. Those sheets list every Pokémon with its held
item, ability and four moves, so a field's team choices can be set
beside its results.

This report sets out to answer one question: **can the composition
of a team, as written on its team sheet, predict whether that team
wins at least 57% of its games?** The 0.57 threshold comes from the
colloquium version. For the {nine} teams that played the main event's
nine rounds, it separates a 6-3 record from 5-4, one game apart
(Section 2.3).

The answer matters to players, who choose a team weeks before an
event and want to know how much of a result the team itself explains.
It also matters to anyone who ranks teams by tournament records. A
strong link between sheet and result would justify reading the
metagame from sheets alone, while a weak link leaves the larger share
to skill, pairings and matchups. The study also tests how far simple,
interpretable features go before data on players and single games is
needed.

This edition restructures the colloquium project into a tested Python
package and corrects six problems in the original notebooks. Records
were joined back on player name, so the {repeat_names} names that
appear in more than one event could take another entry's record
(Section 2.3).
Regional, Rotom and Mega forms took the types and stats of their base
species (Section 3.1). The scaler was refit on the test split, and
hyperparameters were read from test curves. The precision and recall
figures came from counts typed by hand, and the section labelled as
the support vector machine scored the XGBoost model (Section 3.2).
Section 4.7 compares the corrected results with the colloquium
figures.
""",
            n,
        ),
        md(
            """
### 1.1 Overview of the method

The study runs in five steps, and Figure 1 shows how many entries
each data step keeps. Standings and team sheets were scraped from
Limitless, and malformed sheets are removed. Each remaining team
becomes one row of features, and the modelling sample keeps teams that
finished with at least eight games. Six classifiers are then compared
over repeated splits. The steps live in the `vgcwin` package, and five
scripts in `scripts/` run them in order, as the README describes.
""",
            n,
        ),
        figure(
            1,
            "fig01_pipeline",
            "Entries kept at each data step of the pipeline. The last "
            "bar is the modelling sample, split into the Grand Champions "
            "Festival (dark) and the five small events (light). The "
            "features and the classifier comparison of Section 3 run on "
            "that last bar. Source: `results/filter_counts.csv`.",
        ),
        code(SETUP),
    ]


def data(n):
    """Return the data section."""
    return [
        md(
            """
## 2. Data

### 2.1 Source and collection

The data come from the standings pages of six Limitless events, all
played under Regulation Set M-A (Limitless, 2026). For each event a
scraper requested the standings page and then every player's team-list
page, with a pause between requests. It stored one row per entry with
place, player name, points, match record and the six Pokémon as lists
of name, item, ability and moves. Five events are
listed in `data/sources.yaml` with their tournament IDs and dates, 29
and 30 April 2026. The sixth, The Grand Champions Festival, supplies
{main_scraped} of the {scraped} entries ({main_scraped_share}). Its ID
and date are unrecorded because its scraper is missing from the
colloquium notebooks, and its file has the same columns as the others.
The five small community events hold {small_lo} to {small_hi} entries
each. Base stats and types for {forms} Pokémon forms come from a
separate table whose source is unrecorded in the colloquium version,
and `docs/DATA.md` describes both files. Table 1 gives the counts per
event at each step.
""",
            n,
        ),
        table(
            1,
            "Entries per event at each step: scraped, removed as "
            "malformed, clean, dropped, finished with fewer than eight "
            "games, kept for modelling, and winning.",
        ),
        code(
            """
show(
    "filter_counts",
    {
        "tournament": "event",
        "scraped": "scraped",
        "malformed": "malformed",
        "clean": "clean",
        "dropped": "dropped",
        "under_min_games": "under 8 games",
        "modelling": "modelled",
        "winning": "winning",
    },
)
"""
        ),
        md(
            """
### 2.2 Cleaning and missing values

Cleaning removes {malformed} entries ({malformed_share} of those
scraped) whose sheets the scraper failed to split. Such a sheet holds
a symbol in a Pokémon's name or still contains an unsplit `Ability:`
or `Tera Type:` label, and one bad slot removes the whole team, so
{clean} teams remain. The only missing field in the raw files is the
place, absent for {place_na} entries, of which {clean_place_na}
survive cleaning. All of them belong to players who dropped out, so
they leave the sample at the next step, and place is outside the
feature set in any case. All {names} distinct Pokémon forms on the
sheets match an entry in the stat table, {names_exact} of them exactly.
The other {names_fuzzy} match the default form of a species that has
several, such as Aegislash to Aegislash-Shield. Every feature is
thus defined for every team, and Section 7 discusses the default
forms.
""",
            n,
        ),
        md(
            """
### 2.3 Modelling sample and target

The modelling sample keeps teams whose player finished the event and
played at least eight games, which leaves {sample} of {clean} teams
({sample_share}). The filter removes {dropped} teams ({dropped_share})
marked as dropped and {short} more with fewer than eight games.
Limitless marks a player who leaves before the last round as dropped,
and the record stops there. A dropped team's win rate rests on fewer
games and reflects when the player chose to stop. Each entry is
judged on its own record; the colloquium version merged records on
player name, which gave {v0_rows} rows. The filter concentrates the
sample in the large event, which supplies {main_sample} of the
{sample} teams ({main_sample_share}).

Win rate is wins divided by games played, with each tie counted as a
game and as a non-win. It has a mean of {wr_mean}, a median of
{wr_median} and a standard deviation of {wr_sd}, and {winning} teams
({share_winning}) reach the 0.57 threshold. The main event played nine
Swiss rounds on its first day and {day_two} rounds in all for players
who advanced, and {nine} sample teams stopped after nine. For them the
threshold separates 5-4 ({five_four} teams) from 6-3 ({six_three}
teams), as Figure 2 shows. The other {other} teams, from both the
main event and the small events, reached later rounds by advancing,
and {other_win} of them are winning. The five
small events ran {swiss_lo} or {swiss_hi} Swiss rounds, so a player
there reached eight games only in the top cut, and {small_win_text}
winning.

The proportional chance criterion is the accuracy of guessing each
class at its observed rate, here {pcc}. A useful classifier must clear
1.25 times that, {pcc_125} (Hair et al., 2019).
""",
            n,
        ),
        figure(
            2,
            "fig02_win_rate",
            "Records of the main event's teams that finished after nine "
            "rounds. The 0.57 threshold falls between 5-4 and 6-3; the "
            "teams that played more rounds, and the small events, are "
            "described in the text. Source: `data/interim/teams.csv`.",
        ),
        md(
            """
### 2.4 What the sample plays

The sample uses {n_species} Pokémon, and {lead_mon} alone appears on
{lead_share} of teams. Figure 3 sets the use of
the 15 most common Pokémon beside the share of their teams that reach
the threshold. Among them, {above_names} teams reach the threshold more
often than the {share_winning} of all teams, with intervals that
exclude that share, while {below_names} teams reach it less often. Team averages of
base stats relate weakly to winning (Table 2). The point-biserial
correlation, a Pearson correlation with a 0/1 target, is {r_attack}
for attack, {r_hp} for HP and {r_spatk} for special attack. Protect
appears on {protect_share} of teams, so its flag is nearly constant.
""",
            n,
        ),
        figure(
            3,
            "fig03_usage",
            "The 15 most used Pokémon in the modelling sample. Left: "
            "share of teams that include each one. Right: share of those "
            "teams that reach the threshold, with 95% Wilson intervals "
            "(Wilson, 1927); blue and orange mark intervals entirely "
            "above or below the share for all teams. Source: "
            "`results/pokemon_usage.csv`.",
        ),
        table(
            2,
            "Point-biserial correlation of each team's average base "
            "stats with the 0/1 target. The base stat total, the sum of "
            "the six, is shown for reference and left out of the "
            "features.",
        ),
        code(
            """
show("stat_correlations", {"stat": "stat", "correlation": "r"})
"""
        ),
    ]


def methods(n):
    """Return the methods section."""
    return [
        md(
            """
## 3. Methods

### 3.1 Features

Each team becomes one row of {n_features} model inputs in five
groups, built by `vgcwin.dataset.build_features`. Six stat features
average the base HP, attack, defence, special attack, special defence
and speed of the six members. Forty move flags mark whether any member
carries each of the {top_moves} moves used most across all slots, and
{top_abilities} ability flags do the same for the most common
abilities. Five archetype flags mark sun, rain, sand, snow and Perish
Trap teams, set by a weather or trapping ability or move, including
abilities that a Mega Stone grants. The Tailwind and Trick Room
archetypes equal their move flags in every row, so the move flags
stand for them. Eighteen matchup scores count, for each attacking
type, the members that resist it minus the members weak to it, on the
standard type chart.

Each member is looked up in the form it takes in battle. Sheets write
forms as "Galarian Slowbro" or "Wash Rotom", and most Megas appear
under the base name with the Mega Stone as the held item, such as
Charizard holding Charizardite Y. Names are rewritten to the stat
table's style, a held Mega Stone or Primal Orb selects the Mega or
Primal entry, and types and stats come from that one entry. The
colloquium version used base-species types and stats for these forms.
The correction changes at least one feature for {fix_any} of the
{sample} teams and the base stat total alone for {fix_bst}
(`results/form_fix_changes.csv`). The package keeps the old lookup
behind a switch, and a test confirms that it reproduces every column
of the colloquium dataset.
""",
            n,
        ),
        md(
            """
### 3.2 Models and tuning

The six classifiers of the colloquium version are kept: k-nearest
neighbours (Cover & Hart, 1967), random forest (Breiman, 2001),
gradient boosting (Friedman, 2001), XGBoost (Chen & Guestrin, 2016)
and linear support vector machines with L1 and L2 penalties (Cortes &
Vapnik, 1995), all from scikit-learn and xgboost (Pedregosa et al.,
2011). Each runs in a pipeline whose first step standardises the
features, so the scaler sees training rows only. Each model tunes one
hyperparameter over the grid in Table 3 and keeps library defaults
for the rest, as the colloquium version did. The grids are the
colloquium values, extended downward for the support vector machines
and gradient boosting, whose smallest colloquium value was chosen in
most splits.

The data are split {n_splits} times into {train_pct} training and
{test_pct} test rows, stratified by class, with seeds {seed_lo} to
{seed_hi}. In each split, five-fold cross-validation on the training
part chooses the hyperparameter, and the chosen model is refit on the
whole training part and scored once on the test part. Model selection
thus uses training rows only, whereas the colloquium version chose
each value from the test curves (Varma & Simon, 2006). The report
gives the mean and standard deviation of accuracy, precision, recall,
F1 and ROC AUC over the {n_splits} test sets, and every metric comes
from the model's own predictions.
""",
            n,
        ),
        table(3, "Hyperparameter searched for each model and its grid."),
        code(
            """
from vgcwin.models import SPECS

pd.DataFrame(
    [(s.label, s.param, ", ".join(f"{v:g}" for v in s.grid)) for s in SPECS],
    columns=["model", "hyperparameter", "grid"],
)
"""
        ),
        md(
            """
### 3.3 Comparing a model with the bar

The {n_splits} test scores of a model are correlated, because their
training sets overlap, so their plain standard error understates the
uncertainty of the mean. The corrected resampled t interval of Nadeau
and Bengio (2003) inflates the variance by the ratio of test to
training rows. The report uses it to judge whether a mean differs from
the {pcc_125} bar. It also counts the splits in which a model's
accuracy exceeds the bar computed on that split's test labels.
The best model is the one with the highest mean test accuracy.
""",
            n,
        ),
        md(
            """
### 3.4 Explaining the best model and checking the sample

Permutation importance measures how much test accuracy falls when one
feature's values are shuffled (Breiman, 2001). For the best model it
is averaged over ten shuffles in each split, with the hyperparameter
fixed at the value chosen most often. The middle 95% of the split
results shows its spread. Flags that mark the same Pokémon share
their importance, because shuffling one leaves its partners to carry
the same information. A low rank for one flag can therefore hide a
strong group.

Three checks test how far the result depends on the sample. A grouped
split keeps each player name on one side of the split (Kaufman et
al., 2012). Only {sample_repeat_rows} sample rows share a name, so this
check is weak by construction. Two
sensitivity runs repeat the whole evaluation on other samples. The
first keeps the {nine} nine-round teams of the main event, where every
team played the same number of games and winning means a 6-3 record.
The second keeps every team with at least eight games, dropped or not,
which lifts the main sample's requirement that a player finish. The winning gaps of single flags get a two-proportion test, with a
Holm correction across all {family} varying flags for the number of
comparisons (Holm, 1979).
""",
            n,
        ),
        md(
            """
### 3.5 Design choices

The target stays binary, as in the colloquium version, because a
classifier with a chance bar gives a direct test of usefulness; a
regression on win rate would use more of the outcome, and Section 7
lists it as future work. Move and ability flags cover the {top_moves}
and {top_abilities} most common choices, so that each flag appears on
enough teams to estimate its effect. Rarer options would add sparse
columns that {sample} rows cannot support. The lists are
chosen once on all clean teams from usage counts alone, before any
outcome enters. Random stratified splits are the main design because the
colloquium results used them, and the grouped split and the two
sensitivity samples test how much they flatter the models. Repeated
five-fold cross-validation would be an alternative to {n_splits}
random splits. With {n_splits} splits the corrected standard error of
the best mean is {best_se}, small enough to place it against the bar.
""",
            n,
        ),
    ]


def results(n):
    """Return the results section."""
    return [
        md(
            """
## 4. Results

### 4.1 Which team traits go with winning

Comparing the winning share of teams with and without each flag gives
the simplest view of the data, and the largest gaps belong to the
kits of three Pokémon (Figure 4). Adaptability belongs to Basculegion
in {adapt_owner_share} of the slots that carry it. Teams with it reach
the threshold {adapt_gap} percentage points more often than teams
without it (95% percentile bootstrap interval {adapt_lo} to
{adapt_hi}; Efron & Tibshirani, 1993). Basculegion's Aqua Jet shows {aqua_gap} points ({aqua_lo}
to {aqua_hi}), Kingambit's Kowtow Cleave {kowtow_gap} points ({kowtow_lo}
to {kowtow_hi}), and Floette-Eternal's Flower Veil {flower_gap} points
({flower_lo} to {flower_hi}). Intimidate, carried by {intim_share} of
teams, goes with a gap of {intim_gap} points ({intim_lo} to
{intim_hi}). On the negative side only {neg_holm} keep their gaps
after the Holm correction, and {holm_count} of the {family} flags do
in all. Among the nine-round teams the Adaptability gap
shrinks to {adapt_gap9} points, so part of the pooled gap comes from
teams that played more rounds. These flags mostly identify which
Pokémon a team runs, so they describe this event's metagame and record
associations only.
""",
            n,
        ),
        figure(
            4,
            "fig04_association",
            "Winning share of teams with each flag minus teams without "
            "it, in percentage points, with 95% percentile bootstrap "
            "intervals from 1,000 resamples. Shown are the eight largest "
            "positive and six largest negative gaps among flags held by "
            "5% to 95% of teams, labelled with the Pokémon that carries "
            "the flag most often. The intervals hold for each flag alone; "
            "colour marks gaps that survive the Holm correction. Source: "
            "`results/feature_association.csv`.",
        ),
        md(
            """
### 4.2 Tuning

Across every grid, the highest mean validation accuracy is {val_max},
while training accuracy varies widely (Figure 5). The random forest
fits its training rows almost perfectly, at a mean of {rf_train},
because its trees grow to full depth by default. The linear support
vector machines keep training and validation accuracy close, which is
consistent with strong regularisation limiting overfitting. Some
choices sit at or near a grid edge. The L2 machine chooses C =
{svm_l2_pick} in {svm_l2_pick_n} of {n_splits} splits. The
k-nearest-neighbour model spreads its choices: its modal value, k =
{knn_pick} and the largest on the grid, wins {knn_pick_n} of
{n_splits} splits, and {knn_peak_text}.
""",
            n,
        ),
        figure(
            5,
            "fig05_curves",
            "Mean training (gray) and validation (blue) accuracy in "
            "five-fold cross-validation against each model's "
            "hyperparameter; the band is one standard deviation over the "
            "training splits, the ring marks the value chosen most often "
            "and the dashed line the 0.625 bar. Panels follow the order "
            "of Figure 6. Source: `results/model_curves.csv`.",
        ),
        md(
            """
### 4.3 Model comparison

The two linear support vector machines lead, with mean test
accuracies of {best_acc} for the {best_short} and {second_acc} for the
{second_short}, and ROC AUCs of {best_auc} and {second_auc} (Table 4).
The {best_short}'s corrected 95% interval runs from {best_lo} to
{best_hi} and contains the {pcc_125} bar. The two machines
{beats_text} (Figure 6). The tree
ensembles and k-nearest neighbours follow at {rest_lo} to {rest_hi},
with ROC AUCs of {rest_auc_lo} to {rest_auc_hi}. Every model sits well
above chance, and each corrected interval contains the bar or lies
below it.
""",
            n,
        ),
        figure(
            6,
            "fig06_models",
            "Test accuracy of each model in the 20 splits (gray dots) "
            "and their middle 95% (thin line). The tick marks the mean "
            "and the thick line its corrected 95% interval (Nadeau & "
            "Bengio, 2003); blue marks the two leading models. The "
            "dashed line is the 0.625 bar and the solid line chance. "
            "Source: `results/model_test.csv`.",
        ),
        table(
            4,
            "Test metrics of each model over 20 splits: means, the "
            "standard deviation of accuracy, its corrected 95% interval, "
            "the hyperparameter chosen most often and the share of "
            "splits above the bar.",
        ),
        code(
            """
show(
    "model_summary",
    {
        "label": "model",
        "accuracy_mean": "accuracy",
        "accuracy_std": "sd",
        "accuracy_ci_low": "ci low",
        "accuracy_ci_high": "ci high",
        "precision_mean": "precision",
        "recall_mean": "recall",
        "f1_mean": "F1",
        "roc_auc_mean": "ROC AUC",
        "train_accuracy_mean": "train acc",
        "chosen_mode": "chosen value",
        "share_beating_pcc_125": "share above bar",
    },
)
"""
        ),
        md(
            """
### 4.4 Errors

Averaged over the {n_splits} test sets of {test_teams} teams, the
{best_short} labels {recall_below} of teams below the threshold and
{recall_win} of winning teams correctly (Figure 7). The errors fall on
both classes in similar numbers, so the model favours neither class.
""",
            n,
        ),
        figure(
            7,
            "fig07_confusion",
            "Confusion matrix of the best model as mean counts per test "
            "split, with each cell's share of its observed class; correct "
            "cells are in bold. Source: `results/confusion.csv`.",
        ),
        md(
            """
### 4.5 Which features the model uses

Shuffling {imp1} ({imp1_owner}) lowers the {best_short}'s test accuracy
by {imp1_val} points on average, and shuffling {imp2} ({imp2_owner}) by
{imp2_val} points (Figure 8). These {imp_steady} features are the only
ones whose drop stays above zero in the middle 95% of splits; the
rest, including the attack average and several matchup scores,
overlap zero and each other. Several flags from Section 4.1 rank lower
here, such as Adaptability at rank {rank_adapt} and Kowtow Cleave at
rank {rank_kowtow}. Each shares its information with partner flags of
the same Pokémon.
""",
            n,
        ),
        figure(
            8,
            "fig08_importance",
            "Permutation importance of the twelve features whose "
            "shuffling lowers the best model's test accuracy most, as "
            "the mean over 20 splits with their middle 95%. Blue marks "
            "features whose drop stays above zero. Labels name the "
            "Pokémon that carries each flag most often. Source: "
            "`results/feature_importance.csv`.",
        ),
        md(
            """
### 4.6 Checks of the sample

The three checks summarised in Table 5 leave the main result in
place. With player names kept to one side of each split, the
{best_short} reaches a mean accuracy of {grp_acc} and a ROC AUC of
{grp_auc}, close to the random-split result. So few names repeat that
this check has little power. On the {s9_teams} nine-round
teams of the main event, the {s9_label} reaches {s9_acc} (corrected
interval {s9_lo} to {s9_hi}) and a ROC AUC of {s9_auc}. Guessing the
majority class there already scores {s9_major}, and the bar is
{s9_bar}, so the subgroup in which every team played the same rounds
shows the same weak signal. With dropped teams kept, the {sd_label}
reaches {sd_acc} on {sd_teams} teams (interval {sd_lo} to {sd_hi}),
against a majority rate of {sd_major} and a bar of {sd_bar}.
""",
            n,
        ),
        table(
            5,
            "Best model of each sensitivity sample: size, majority-class "
            "rate, bar, mean test accuracy with its corrected 95% "
            "interval and ROC AUC.",
        ),
        code(
            """
sens = pd.read_csv(RESULTS / "sensitivity.csv")
best = sens.sort_values("accuracy_mean").groupby("population").tail(1)
best[
    [
        "population",
        "model",
        "teams",
        "majority_rate",
        "pcc_125",
        "accuracy_mean",
        "accuracy_ci_low",
        "accuracy_ci_high",
        "roc_auc_mean",
    ]
].rename(
    columns={
        "majority_rate": "majority",
        "pcc_125": "bar",
        "accuracy_mean": "accuracy",
        "accuracy_ci_low": "ci low",
        "accuracy_ci_high": "ci high",
        "roc_auc_mean": "ROC AUC",
    }
)
"""
        ),
        md(
            """
### 4.7 Comparison with the colloquium results

The colloquium version reported a gradient boosting accuracy of
{v0_acc}, with precision {v0_prec} and recall {v0_rec}, against the
same 0.625 bar, on {v0_rows} rows built with the name merge and a
scaler refit on the test split. With those leaks removed, the same
model reaches {gbm_acc} as a mean over {n_splits} splits, and the
leading models reach {best_acc}. The colloquium conclusion that team
sheets sit near the usefulness bar holds, and the corrected
evaluation places every model below it on average.
""",
            n,
        ),
    ]


def closing(n):
    """Return the discussion, conclusion, limitations and references."""
    return [
        md(
            """
## 5. Discussion

The results describe a field in which a handful of Pokémon account
for the largest winning gaps. Teams with Basculegion, Kingambit or Eternal Flower Floette
reached the threshold more often in these events, and the best model
leans most on the flags of Basculegion and Sneasler. Stat averages and
type matchups each add a little, with drops that overlap zero. A
sheet records choices made before the event, while a result also
depends on pairings, opponents and in-game decisions, which the sheet
leaves out, and the modest gain over chance is consistent with that.

Usage in VGC can shift quickly after a strong result, so the
Pokémon that led in April may lose their edge once opponents adapt.
The method transfers more easily than the findings: the package
rebuilds the same features and evaluation for any Limitless event
whose standings and sheets are public.
""",
            n,
        ),
        md(
            """
## 6. Conclusion

Team composition, as written on a sheet, predicts whether a team wins
at least 57% of its games only weakly. The best of six classifiers
reaches a mean test accuracy of {best_acc} and a ROC AUC of
{best_auc}, with a corrected interval that contains the {pcc_125}
bar. The nine-round subgroup gives the same picture. The flags
that carry the model mark a few common Pokémon, led by Basculegion and
Sneasler. A sheet shows which Pokémon appear on teams that reach the
threshold, and judging an individual team needs player history and
match-level data, which the report recommends collecting.
""",
            n,
        ),
        md(
            """
## 7. Limitations and future work

The sample limits how far the findings reach. It comes from six
online events under one regulation, with {main_sample_share} of it
from one event whose ID and date are unrecorded. The eight-game rule
keeps players who finished, and {other_win} of the {other} teams that
reached later rounds are winners by the structure of the events. Together these raise the pooled mean win rate to {wr_mean},
against {wr_nine} for the nine-round teams.
Swiss pairing matches players by record, so the win rates of
different teams depend on one another. The stat table has no recorded
source, and the scraper for the largest event is missing, so neither
step can be rerun exactly; the raw files stay in `data/raw` for that
reason.

The way features are measured adds further limits to the findings.
Species with several forms take a default form when the sheet names
none, so Palafin is scored
in Zero Form and female Basculegion with male stats. Held items enter
only through Mega Stones and Primal Orbs, and other items such as
Focus Sash or Choice Scarf stay outside the features. Each model tunes
one hyperparameter, and several choices sit at a grid edge. The
bootstrap intervals of Figure 4 hold for each flag alone, and
correlated flags split their importance in Figure 8.

Five extensions would address these gaps. Presence flags for the
most used Pokémon, or grouped importance by Pokémon, would state
directly what the move and ability flags now capture by proxy. Player
history, such as earlier placings or rating, would separate skill
from team choice. Pairing data, which Limitless shows for each round,
would allow a model of each match from both teams' sheets. A
regression on win rate, or an ordinal model of the record, would use
the full outcome. Collecting later events would test whether the
leading Pokémon of April 2026 hold their edge as the metagame adapts.
""",
            n,
        ),
        nbf.v4.new_markdown_cell(REFERENCES.strip()),
    ]


REFERENCES = """
## References

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5-32.
https://doi.org/10.1023/A:1010933404324

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting
system. In *Proceedings of the 22nd ACM SIGKDD International
Conference on Knowledge Discovery and Data Mining* (pp. 785-794). ACM.
https://doi.org/10.1145/2939672.2939785

Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine
Learning, 20*(3), 273-297. https://doi.org/10.1007/BF00994018

Cover, T., & Hart, P. (1967). Nearest neighbor pattern
classification. *IEEE Transactions on Information Theory, 13*(1),
21-27. https://doi.org/10.1109/TIT.1967.1053964

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the
bootstrap*. Chapman & Hall.

Friedman, J. H. (2001). Greedy function approximation: A gradient
boosting machine. *The Annals of Statistics, 29*(5), 1189-1232.
https://doi.org/10.1214/aos/1013203451

Hair, J. F., Black, W. C., Babin, B. J., & Anderson, R. E. (2019).
*Multivariate data analysis* (8th ed.). Cengage.

Holm, S. (1979). A simple sequentially rejective multiple test
procedure. *Scandinavian Journal of Statistics, 6*(2), 65-70.

Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage
in data mining: Formulation, detection, and avoidance. *ACM
Transactions on Knowledge Discovery from Data, 6*(4), Article 15.
https://doi.org/10.1145/2382577.2382579

Limitless. (2026). *Limitless tournament platform: Standings and team
lists of six Pokémon Champions Regulation Set M-A events* [Data set].
https://play.limitlesstcg.com

Nadeau, C., & Bengio, Y. (2003). Inference for the generalization
error. *Machine Learning, 52*(3), 239-281.
https://doi.org/10.1023/A:1024068626366

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B.,
Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V.,
Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., &
Duchesnay, E. (2011). Scikit-learn: Machine learning in Python.
*Journal of Machine Learning Research, 12*, 2825-2830.

Varma, S., & Simon, R. (2006). Bias in error estimation when using
cross-validation for model selection. *BMC Bioinformatics, 7*, Article
91. https://doi.org/10.1186/1471-2105-7-91

Wilson, E. B. (1927). Probable inference, the law of succession, and
statistical inference. *Journal of the American Statistical
Association, 22*(158), 209-212.
https://doi.org/10.1080/01621459.1927.10502953
"""


def check_keys(cells, n):
    """Fail when a computed number is never quoted in the prose.

    Parameters
    ----------
    cells : list
        Notebook cells built from templates.
    n : dict
        Numbers available to the templates.

    Raises
    ------
    ValueError
        If any key of ``n`` appears in no template.
    """
    used = set()
    for builder in (front, data, methods, results, closing):
        source = builder.__code__.co_consts
        for const in source:
            if isinstance(const, str):
                used |= {
                    field
                    for _, field, _, _ in string.Formatter().parse(const)
                    if field
                }
    unused = set(n) - used
    if unused:
        raise ValueError(f"numbers never quoted: {sorted(unused)}")


def build():
    """Return the report notebook."""
    n = numbers()
    cells = [*front(n), *data(n), *methods(n), *results(n), *closing(n)]
    check_keys(cells, n)
    # Fixed ids, so a rebuild with unchanged results changes nothing.
    for number, cell in enumerate(cells):
        cell["id"] = f"cell-{number:03d}"
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    return nb


def main():
    """Write and execute ``main.ipynb`` at the repository root."""
    nb = build()
    ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(
        nb, {"metadata": {"path": str(config.ROOT)}}
    )
    # Drop run timestamps, so an unchanged report rebuilds identically.
    for cell in nb["cells"]:
        cell.get("metadata", {}).pop("execution", None)
    nbf.write(nb, config.ROOT / "main.ipynb")
    print(f"wrote main.ipynb with {len(nb['cells'])} cells")


if __name__ == "__main__":
    main()
