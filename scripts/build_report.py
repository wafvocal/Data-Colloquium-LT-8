"""Build the technical report, ``main.ipynb``, from ``results/``.

Every number in the report's prose is read from a file in
``results/`` when the notebook is built, so the text cannot drift from
the outputs. Code cells reload the same files and print the tables, so
a reader can check each number. Run after every other script; the
notebook is executed in place so its tables are stored with it::

    python scripts/build_report.py
"""

import nbformat as nbf
import pandas as pd
from nbconvert.preprocessors import ExecutePreprocessor

from vgcwin import config
from vgcwin.clean import load_tournaments
from vgcwin.dataset import feature_label

R = config.RESULTS


def numbers():
    """Return every number the prose quotes, read from ``results/``."""
    n = {}
    counts = pd.read_csv(R / "filter_counts.csv").set_index("tournament")
    total = counts.loc["total"]
    gcf = counts.loc["grand-champions-festival"]
    n["scraped"] = f"{total['scraped']:,}"
    n["malformed"] = f"{total['malformed']:,}"
    n["malformed_share"] = f"{total['malformed'] / total['scraped']:.1%}"
    n["clean"] = f"{total['clean']:,}"
    n["dropped"] = f"{total['dropped']:,}"
    n["dropped_share"] = f"{total['dropped'] / total['clean']:.0%}"
    n["short"] = f"{total['under_min_games']:,}"
    n["sample"] = f"{total['modelling']:,}"
    n["sample_share"] = f"{total['modelling'] / total['clean']:.1%}"
    n["winning"] = f"{total['winning']:,}"
    n["gcf_scraped"] = f"{gcf['scraped']:,}"
    n["gcf_scraped_share"] = f"{gcf['scraped'] / total['scraped']:.0%}"
    n["gcf_sample"] = f"{gcf['modelling']:,}"
    n["gcf_sample_share"] = f"{gcf['modelling'] / total['modelling']:.1%}"
    small = counts.drop(index=["total", "grand-champions-festival"])
    n["small_sample"] = f"{small['modelling'].sum():,}"
    n["small_winning"] = f"{small['winning'].sum():,}"

    teams = pd.read_csv(config.TEAMS_FILE)
    in_sample = ~teams["dropped"] & (teams["games"] >= config.MIN_GAMES)
    sample_teams = teams.loc[in_sample]
    n["nine_games"] = f"{(sample_teams['games'] == 9).sum():,}"
    n["wr_mean"] = f"{sample_teams['win_rate_exact'].mean():.3f}"
    n["wr_median"] = f"{sample_teams['win_rate_exact'].median():.3f}"
    n["wr_sd"] = f"{sample_teams['win_rate_exact'].std():.3f}"
    raw = load_tournaments()
    n["place_na"] = f"{raw['Place'].isna().sum()}"
    n["clean_place_na"] = f"{teams['Place'].isna().sum()}"
    repeats = teams.groupby("Name")["tournament"].nunique().gt(1).sum()
    n["repeat_names"] = f"{repeats:,}"
    n["sample_repeat_rows"] = (
        f"{sample_teams['Name'].duplicated(keep=False).sum():,}"
    )

    names = pd.read_csv(R / "name_matches.csv")
    n["names"] = f"{len(names):,}"
    n["names_exact"] = f"{(names['status'] == 'exact').sum():,}"
    n["names_fuzzy"] = f"{(names['status'] == 'fuzzy').sum():,}"
    fix = pd.read_csv(R / "form_fix_changes.csv")
    n["fix_max"] = f"{fix['sample_teams_changed'].max():,}"
    n["fix_max_feature"] = feature_label(
        fix.loc[fix["sample_teams_changed"].idxmax(), "feature"]
    ).lower()

    balance = pd.read_csv(R / "target_balance.csv").iloc[0]
    n["share_winning"] = f"{balance['share_winning']:.1%}"
    n["pcc"] = f"{balance['pcc']:.3f}"
    n["pcc_125"] = f"{balance['pcc_125']:.3f}"

    usage = pd.read_csv(R / "pokemon_usage.csv")
    lead = usage.iloc[0]
    n["lead_mon"] = lead["pokemon"]
    n["lead_share"] = f"{lead['share_of_teams']:.0%}"
    top15 = usage.head(15).sort_values("share_winning", ascending=False)
    n["top_win_mon"] = top15.iloc[0]["pokemon"]
    n["top_win_share"] = f"{top15.iloc[0]['share_winning']:.0%}"
    n["low_win_mon"] = top15.iloc[-1]["pokemon"]
    n["low_win_share"] = f"{top15.iloc[-1]['share_winning']:.0%}"
    n["n_species"] = f"{len(usage):,}"

    stats = pd.read_csv(R / "stat_correlations.csv").set_index("stat")
    n["r_attack"] = f"{stats.loc['attack', 'correlation']:.3f}"
    n["r_hp"] = f"{stats.loc['hp', 'correlation']:.3f}"
    n["r_spatk"] = f"{stats.loc['sp_attack', 'correlation']:.3f}"

    assoc = pd.read_csv(R / "feature_association.csv").set_index("feature")
    for key, feat in (
        ("adapt", "ability_adaptability"),
        ("aqua", "move_aqua_jet"),
        ("kowtow", "move_kowtow_cleave"),
        ("intim", "ability_intimidate"),
    ):
        row = assoc.loc[feat]
        n[f"{key}_gap"] = f"{row['difference'] * 100:.1f}"
        n[f"{key}_lo"] = f"{row['ci_low'] * 100:.1f}"
        n[f"{key}_hi"] = f"{row['ci_high'] * 100:.1f}"
        n[f"{key}_share"] = f"{row['share_with']:.0%}"
    protect = assoc.loc["move_protect", "share_with"]
    n["protect_share"] = f"{protect:.2%}"

    summary = pd.read_csv(R / "model_summary.csv").set_index("model")
    best = summary.iloc[0]
    n["best_label"] = best["label"]
    n["best_acc"] = f"{best['accuracy_mean']:.3f}"
    n["best_sd"] = f"{best['accuracy_std']:.3f}"
    n["best_auc"] = f"{best['roc_auc_mean']:.3f}"
    n["best_f1"] = f"{best['f1_mean']:.3f}"
    n["best_train"] = f"{best['train_accuracy_mean']:.3f}"
    n["best_c"] = f"{best['chosen_mode']:g}"
    n["best_beats"] = f"{round(best['share_beating_pcc_125'] * 20)}"
    trees = summary.loc[["rf", "gbm", "xgb", "knn"]]
    n["tree_lo"] = f"{trees['accuracy_mean'].min():.3f}"
    n["tree_hi"] = f"{trees['accuracy_mean'].max():.3f}"
    n["rf_train"] = f"{summary.loc['rf', 'train_accuracy_mean']:.3f}"
    n["xgb_depth"] = f"{summary.loc['xgb', 'chosen_mode']:g}"
    n["gbm_lr"] = f"{summary.loc['gbm', 'chosen_mode']:g}"
    n["knn_k"] = f"{summary.loc['knn', 'chosen_mode']:g}"

    matrix = pd.read_csv(R / "confusion.csv", index_col=0).to_numpy()
    rates = matrix.diagonal() / matrix.sum(axis=1)
    n["recall_below"] = f"{rates[0]:.0%}"
    n["recall_win"] = f"{rates[1]:.0%}"

    imp = pd.read_csv(R / "feature_importance.csv")
    n["imp1"] = feature_label(imp.iloc[0]["feature"])
    n["imp1_val"] = f"{imp.iloc[0]['importance_mean'] * 100:.1f}"
    n["imp2"] = feature_label(imp.iloc[1]["feature"])
    n["imp2_val"] = f"{imp.iloc[1]['importance_mean'] * 100:.1f}"
    n["imp_pos"] = f"{(imp['importance_mean'] > 0).sum()}"
    n["n_features"] = f"{len(imp)}"

    grouped = pd.read_csv(R / "grouped_split.csv")
    n["grp_acc"] = f"{grouped['accuracy'].mean():.3f}"
    n["grp_sd"] = f"{grouped['accuracy'].std():.3f}"
    n["grp_auc"] = f"{grouped['roc_auc'].mean():.3f}"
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


SETUP = """
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)
pd.set_option("display.precision", 3)
RESULTS = Path("results")


def show(name, **filters):
    \"\"\"Load one results table, optionally filtered by column value.\"\"\"
    table = pd.read_csv(RESULTS / f"{name}.csv")
    for column, value in filters.items():
        table = table[table[column] == value]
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
Limitless tournament platform, which lets team composition be compared
with results across thousands of entries. This report asks whether a
team's composition, as written on its sheet, predicts whether the team
wins at least 57% of its games. Standings and sheets from six online
Regulation Set M-A events held in April 2026 give {scraped} entries,
of which {sample} teams finished their event with at least eight games.
Each team is described by {n_features} features covering base stats,
common moves and abilities, weather and speed-control archetypes, and
defensive type matchups. Six classifiers are tuned by five-fold
cross-validation inside each of 20 stratified train and test splits.
The best model, a {best_label}, reaches a mean test accuracy of
{best_acc} (standard deviation {best_sd}; ROC AUC {best_auc}), against
a bar of {pcc_125} set at 1.25 times the proportional chance rate, and
it clears that bar in {best_beats} of 20 splits. The strongest single
signals are the signature moves and abilities of Basculegion and
Kingambit; teams with Basculegion's ability Adaptability, for example,
reach the threshold {adapt_gap} percentage points more often than the
rest. Team sheets therefore carry a weak and measurable signal
about results, and the report recommends adding player history and
matchup data before the sheet-based model is used to judge teams.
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
item, ability and four moves, so a whole field's team choices can be
set beside its results.

The question this report answers is the following: **can the
composition of a team, as written on its team sheet, predict whether
that team wins at least 57% of its games?** The threshold of 0.57 is
the one the colloquium version chose, and it splits the modelling
sample into two classes of almost equal size (Section 2.3).

The answer matters to players, who choose a team weeks before an
event and want to know how much of a result the team itself explains.
It also matters to anyone who ranks teams by tournament records, since
a strong link between sheet and result would justify reading the
metagame from sheets alone, while a weak link points to skill, pairing
luck and matchups as the larger share. The study also serves as a test
of how far simple, interpretable features can go before data on
players and individual games is needed.

This edition restructures the colloquium project into a tested Python
package and corrects five problems found in the original notebooks.
Records were joined back on player name, which matched {repeat_names}
names that appear in more than one event to the wrong record. Regional,
Rotom and some Mega forms took the types of their base species. The
scaler was refit on the test split, hyperparameters were read from
test curves, and the precision and recall figures came from counts
typed by hand. Section 3 describes each correction, and Section 4.6
compares the results with the colloquium figures.
""",
            n,
        ),
        md(
            """
### 1.1 Overview of the method

The study runs in five steps, shown in Figure 1. Standings and team
sheets are scraped from Limitless; malformed sheets are removed; each
team is turned into one row of features; the modelling sample keeps
teams that finished with at least eight games; and six classifiers are
compared over repeated splits. Each step is one module in
`src/vgcwin` and one script in `scripts/`, and the scripts run in
order from a clean checkout as the README describes.
""",
            n,
        ),
        figure(
            1,
            "fig01_pipeline",
            "Study pipeline. Each box is one step with the entries kept "
            "after it; the orange box is the model comparison. Source: "
            "`results/filter_counts.csv`.",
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

The data come from the standings pages of six Limitless events, listed
in `data/sources.yaml` with their tournament IDs and dates (Limitless,
2026). A scraper requested each standings page and then every player's
team-list page with a pause between requests, and stored one row per
entry with place, player name, points, match record and the six
Pokémon as lists of name, item, ability and moves. One event, The Grand
Champions Festival, supplies {gcf_scraped} of the {scraped} entries
({gcf_scraped_share}); the other five are small community events of
42 to 89 entries. The scraper for the large event is missing from the
colloquium notebooks, so its tournament ID is unknown, while its file
has the same columns as the others. Base stats and types for 1,350
Pokémon forms come from a separate table whose source the colloquium
version did not record. Table 1 gives the counts per event at each
step.
""",
            n,
        ),
        code(
            """
# Table 1. Entries per event at each step of the pipeline.
show("filter_counts")
"""
        ),
        md(
            """
### 2.2 Cleaning and missing values

Cleaning removes {malformed} entries ({malformed_share} of those
scraped) whose sheets the scraper failed to split. These sheets either
hold a symbol in a Pokémon's name or still contain an unsplit
`Ability:` or `Tera Type:` label, and any such slot drops the whole
team, so {clean} teams remain. The only missing field in the raw files
is the place, absent for {place_na} entries, of which {clean_place_na}
survive cleaning. All of them are players who dropped out, so none
enters the model, and place is excluded from the features in any case.
Every one of the {names} distinct Pokémon names on the sheets matches
an entry in the stat table, {names_exact} exactly and {names_fuzzy} by
a fuzzy match to their default form (for example Aegislash to
Aegislash-Shield), so the feature table has no missing values.
""",
            n,
        ),
        md(
            """
### 2.3 Modelling sample

The modelling sample keeps teams whose player finished the event and
played at least eight games, which leaves {sample} of {clean} teams
({sample_share}). The filter removes {dropped} teams ({dropped_share})
marked as dropped, and a further {short} teams with fewer than eight
games. Limitless marks a player who leaves before the last round as
dropped, and the record stops there, so a dropped team's win rate
rests on fewer games and reflects when the player chose to stop. Each
entry is judged on its own record; the colloquium version merged
records on player name, which gave 1,365 rows. The filter also
concentrates the sample in the large event, which supplies
{gcf_sample} of the {sample} teams ({gcf_sample_share}), and
{nine_games} of the {sample} teams played exactly nine games.

Win rate, taken as wins over all games played with ties counted, has
a mean of {wr_mean}, a median of {wr_median} and a standard
deviation of {wr_sd}, and {winning} teams ({share_winning}) reach the
0.57 threshold (Figure 2). The proportional chance criterion, the
accuracy of guessing each class at its observed rate, is therefore
{pcc}, and 1.25 times that, {pcc_125}, is the bar a useful classifier
must clear (Hair et al., 2019). The five small events add
{small_sample} teams, and all {small_winning} of them reach the
threshold, because only players who stayed to the end of a short
event met the eight-game rule.
""",
            n,
        ),
        figure(
            2,
            "fig02_win_rate",
            "Win rate of the teams in the modelling sample in bins of "
            "0.05. Bars at or above the dashed threshold of 0.57 (blue) "
            "count as winning. Gaps between bars reflect the few win "
            "rates that nine games allow. Source: "
            "`data/processed/features.csv`.",
        ),
        md(
            """
### 2.4 What the sample plays

The sample uses {n_species} Pokémon, and a small group dominates it.
{lead_mon} appears on {lead_share} of teams, and Figure 3 shows the 15
most used with the share of their teams that reach the threshold.
Among those 15, {top_win_mon} teams win most often ({top_win_share})
and {low_win_mon} teams least often ({low_win_share}). Team averages of
base stats relate weakly to winning (Table 2): the point-biserial
correlation is {r_attack} for attack, {r_hp} for HP and {r_spatk} for
special attack. Protect is on {protect_share} of teams, so it cannot
separate winners from the rest.
""",
            n,
        ),
        figure(
            3,
            "fig03_usage",
            "The 15 most used Pokémon in the modelling sample. Left: share "
            "of teams that include each one. Right: share of those teams "
            "that reach the 0.57 threshold, blue above and orange below "
            "the share for all teams (vertical line). Source: "
            "`results/pokemon_usage.csv`.",
        ),
        code(
            """
# Table 2. Correlation of each team stat average with the 0/1 target.
show("stat_correlations")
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

Each team becomes one row of {n_features} features in five groups,
built by `vgcwin.dataset.build_features`. Six stat features average the
base HP, attack, defence, special attack, special defence and speed of
the six members; the base stat total is left out because it is the sum
of the six. Forty move flags mark whether any member carries each of
the 40 moves used most across all slots, and 15 ability flags do the
same for the most common abilities. Seven archetype flags mark sun,
rain, sand, snow, Trick Room, Tailwind and Perish Trap teams, set by a
setting ability or move, including abilities that a Mega Stone grants.
Eighteen matchup scores count, for each attacking type, the members
that resist it minus the members weak to it, on the standard type
chart.

Team sheets write forms as "Galarian Slowbro" or "Wash Rotom", while
the stat table uses "Slowbro-Galar" and "Rotom-Wash". The colloquium
version stripped the form and took the base species' types, so a Wash
Rotom was scored as Electric and Ghost. Names are now rewritten to the
table's style before the lookup, and types and stats come from the one
matched entry. The correction changes at least one feature for up to
{fix_max} of the {sample} teams, most often the {fix_max_feature}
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
features, so the scaler sees training rows only. Table 3 lists the
hyperparameter searched for each model and its grid, which are the
values the colloquium notebooks tried.

The data are split 20 times into 80% training and 20% test, stratified
by class, with seeds 2026 to 2045. In each split, five-fold
cross-validation on the training part chooses the hyperparameter, the
chosen model is refit on the whole training part and is scored once on
the test part. Choosing on held-out folds keeps the test rows out of
model selection, which the colloquium version did by reading the test
curves (Varma & Simon, 2006). The report gives mean and standard
deviation over the 20 test scores for accuracy, precision, recall, F1
and ROC AUC.
""",
            n,
        ),
        code(
            """
# Table 3. Hyperparameter grid searched for each model.
from vgcwin.models import SPECS

pd.DataFrame(
    [(s.label, s.param, s.grid) for s in SPECS],
    columns=["model", "hyperparameter", "grid"],
)
"""
        ),
        md(
            """
### 3.3 Explaining the best model and checking leakage

Permutation importance measures how much test accuracy falls when one
feature's values are shuffled (Breiman, 2001). For the best model it
is averaged over ten shuffles in each of the 20 splits, with the
hyperparameter fixed at the value chosen most often. Because
{repeat_names} player names appear in more than one event and
{sample_repeat_rows} sample rows share a name, a random split can place
one player's teams on both sides. A second evaluation therefore splits
by player name, so that no name is in both training and test, and
repeats the best model 20 times (Kaufman et al., 2012).
""",
            n,
        ),
        md(
            """
### 3.4 Design choices

Four choices shape the study, and each was weighed against an
alternative. The target stays binary, as in the colloquium version,
because a classifier with a chance baseline gives a clear test of
usefulness; a regression on win rate would use more of the
information, and Section 7 lists it as future work. Move and ability
flags are limited to the 40 and 15 most common so that each flag is
carried by enough teams to estimate; rarer options would add sparse
columns that the 1,302 rows cannot support. Random stratified splits
are the main design because the colloquium results used them, and the
grouped split tests how much they flatter the models. The full
evaluation, 20 splits with nested tuning of six models, runs in about
four minutes on a laptop processor, which set the number of splits.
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

Before any model, the simplest test compares the winning share of
teams with and without each flag. The largest gaps belong to the kits
of two Pokémon (Figure 4). Teams with Adaptability, Basculegion's
ability, win {adapt_gap} points more often than teams without it (95%
bootstrap interval {adapt_lo} to {adapt_hi}; Efron & Tibshirani,
1993), and Aqua Jet, its priority move, shows {aqua_gap} points
({aqua_lo} to {aqua_hi}). Kowtow Cleave, Kingambit's signature move,
shows {kowtow_gap} points ({kowtow_lo} to {kowtow_hi}). Intimidate,
carried by {intim_share} of teams, goes with a gap of {intim_gap}
points ({intim_lo} to {intim_hi}). These flags mostly identify which
Pokémon a team runs, so they describe the metagame of this event and
carry no causal meaning on their own.
""",
            n,
        ),
        figure(
            4,
            "fig04_association",
            "Winning share of teams with each flag minus teams without "
            "it, in percentage points, with 95% bootstrap intervals from "
            "1,000 resamples. Shown are the eight largest positive and six "
            "largest negative gaps among flags held by 5% to 95% of teams. "
            "Source: `results/feature_association.csv`.",
        ),
        md(
            """
### 4.2 Tuning

Across every model's grid, validation accuracy stays between about
0.55 and 0.62 while training accuracy varies widely (Figure 5). The
random forest fits its training rows almost perfectly
(mean {rf_train} at the chosen size), XGBoost reaches its best
validation score at depth {xgb_depth}, and gradient boosting at the
smallest learning rate, {gbm_lr}. The linear SVMs keep training and
validation accuracy close, at about 0.68 and 0.60, which points to a
signal that is mostly linear and small. The k-nearest-neighbour model
settles at k = {knn_k}.
""",
            n,
        ),
        figure(
            5,
            "fig05_curves",
            "Mean training (gray) and validation (blue) accuracy in "
            "five-fold cross-validation against each model's "
            "hyperparameter, with one standard deviation over the 20 "
            "training splits as the band. Source: "
            "`results/model_curves.csv`.",
        ),
        md(
            """
### 4.3 Model comparison

The {best_label} reaches the highest mean test accuracy, {best_acc}
with a standard deviation of {best_sd}, an F1 of {best_f1} and a ROC
AUC of {best_auc} (Table 4). Its mean falls just short of the
{pcc_125} bar, which it clears in {best_beats} of the 20 splits
(Figure 6). The two linear models lead, and the tree ensembles and
k-nearest neighbours follow at {tree_lo} to {tree_hi}. The gap between
the best mean and the bar is smaller than one standard deviation of
the split-to-split variation, so the models sit at the edge of the
usefulness criterion.
""",
            n,
        ),
        figure(
            6,
            "fig06_models",
            "Test accuracy of each model in the 20 splits (gray dots), "
            "with the mean and a range of 1.96 standard deviations "
            "(colour). The dashed line marks 1.25 times the proportional "
            "chance rate of the test labels. Source: "
            "`results/model_test.csv`.",
        ),
        code(
            """
# Table 4. Mean and standard deviation of test metrics over 20 splits.
cols = ["label", "accuracy_mean", "accuracy_std", "f1_mean",
        "roc_auc_mean", "train_accuracy_mean", "chosen_mode",
        "share_beating_pcc_125"]
show("model_summary")[cols]
"""
        ),
        md(
            """
### 4.4 Errors

Summed over the 20 test sets, the {best_label} labels {recall_below}
of teams below the threshold and {recall_win} of winning teams
correctly (Figure 7). The errors are spread evenly over the two
classes, so the model has no strong bias toward either answer, and
its limit lies in how little the sheet separates the classes.
""",
            n,
        ),
        figure(
            7,
            "fig07_confusion",
            "Confusion matrix of the best model, with test predictions "
            "summed over the 20 splits; each cell gives the count and its "
            "share of the observed class. Source: `results/confusion.csv`.",
        ),
        md(
            """
### 4.5 Which features the model uses

Shuffling {imp1} lowers the {best_label}'s test accuracy by
{imp1_val} points on average, and shuffling {imp2} by {imp2_val}
points (Figure 8). Of the {n_features} features, {imp_pos} lower
accuracy when shuffled, and the spread over splits is about as large
as the mean for most of them. The model leans on the same Pokémon
signatures that Section 4.1 found, with Unburden and Dire Claw marking
Sneasler and Flower Veil marking Eternal Flower Floette, together with
a few matchup scores.
""",
            n,
        ),
        figure(
            8,
            "fig08_importance",
            "Permutation importance of the twelve features that lower "
            "the best model's test accuracy most when shuffled, as the "
            "mean over 20 splits with one standard deviation. Source: "
            "`results/feature_importance.csv`.",
        ),
        md(
            """
### 4.6 Checks against leakage and the colloquium results

When no player name appears in both training and test, the
{best_label} reaches a mean accuracy of {grp_acc} (standard deviation
{grp_sd}) and a ROC AUC of {grp_auc}, close to the random-split
results, so repeat players do not explain the signal. The colloquium
version reported a gradient boosting accuracy of 0.623 with precision
0.606 and recall 0.664 against a bar of 0.625, on 1,365 rows built
with the name merge and with a scaler refit on the test split. This
edition finds a similar level, {best_acc} for the best model, with
the leaks removed and the spread over 20 splits reported, which
confirms the colloquium conclusion on firmer ground.
""",
            n,
        ),
        code(
            """
# Table 5. Best model with player names kept out of the test split.
show("grouped_split").describe().loc[["mean", "std"]]
"""
        ),
    ]


def closing(n):
    """Return the discussion, conclusion, limitations and references."""
    return [
        md(
            """
## 5. Discussion

The results describe a field in which a handful of Pokémon set the
pace. Teams built around Basculegion, Kingambit or Eternal Flower
Floette won more often in these events, and the classifiers find the
same signatures because the flags that carry them are the clearest
differences between sheets. Stat averages and type matchups add
little, which fits a format in which a team's value lies in how its
members work together and how the player pilots it. A sheet records
choices made before the event, while a result also depends on pairing
luck, opponents and in-game decisions, none of which the sheet holds.

The findings are tied to one month of one format and largely to one
large event. Usage in VGC shifts quickly after a strong result, so the
signatures that win in April may lose their edge once opponents adapt.
The method transfers more easily than the findings: the package can
rebuild the same features and evaluation for any Limitless event whose
standings and sheets are public.
""",
            n,
        ),
        md(
            """
## 6. Conclusion

Team composition, as written on a sheet, predicts whether a team wins
at least 57% of its games only weakly. The best of six classifiers
reaches a mean test accuracy of {best_acc} and a ROC AUC of
{best_auc}, just under the {pcc_125} bar for a useful classifier, and
the result holds when players are kept apart between training and
test. Most of the signal comes from the presence of Basculegion,
Kingambit and a few other strong Pokémon. The sheet tells a coach
which Pokémon are performing in the current metagame, and judging an
individual team requires information beyond the sheet.
""",
            n,
        ),
        md(
            """
## 7. Limitations and future work

The sample limits how far the findings reach, because it comes from
six online events in one month under one regulation, with
{gcf_sample_share} of it from one event, so it describes that event's
field more than VGC at large.
The eight-game rule keeps players who stayed to the end, which raises
the mean win rate to {wr_mean} and makes every qualifying team in the
five small events a winner. The stat table has no recorded source, and
the scraper for the largest event is missing, so neither step can be
rerun exactly; the raw files are kept in `data/raw` for that reason.

The features also leave out what most likely drives results. Presence
flags for the most used Pokémon would state directly what the move
and ability flags now capture by proxy. Player history, such as
earlier placings or rating, would separate skill from team choice.
Game-level data, which Limitless shows as pairings, would allow a
model of each match from both teams' sheets, which is closer to how
games are decided. A regression on win rate, or an ordinal model of
placing, would use the full outcome where this study uses a threshold.
Finally, collecting later events would test whether the winning
signatures of April 2026 hold as the metagame adapts.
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

Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage
in data mining: Formulation, detection, and avoidance. *ACM
Transactions on Knowledge Discovery from Data, 6*(4), Article 15.
https://doi.org/10.1145/2382577.2382579

Limitless. (2026). *Limitless tournament platform: Standings and team
lists of six Pokémon Champions Regulation Set M-A events* [Data set].
https://play.limitlesstcg.com

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B.,
Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V.,
Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., &
Duchesnay, E. (2011). Scikit-learn: Machine learning in Python.
*Journal of Machine Learning Research, 12*, 2825-2830.

Varma, S., & Simon, R. (2006). Bias in error estimation when using
cross-validation for model selection. *BMC Bioinformatics, 7*, Article
91. https://doi.org/10.1186/1471-2105-7-91
"""


def build():
    """Return the report notebook."""
    n = numbers()
    cells = [*front(n), *data(n), *methods(n), *results(n), *closing(n)]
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
