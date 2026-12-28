# Predicting winning teams from team sheets in six Pokémon Champions VGC tournaments, April 2026

[![CI](https://github.com/wafvocal/Data-Colloquium-LT-8/actions/workflows/ci.yml/badge.svg)](https://github.com/wafvocal/Data-Colloquium-LT-8/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-1f5fa6)

Players in competitive Pokémon doubles publish their full team sheets
on the Limitless tournament platform, so a whole field's team choices
can be set beside its results. This project scrapes the standings and
sheets of six online Regulation Set M-A events from April 2026 and
asks whether a team's composition predicts whether it wins at least
57% of its games. Of 6,434 scraped entries, 1,302 teams finished their
event with at least eight games, and 95.7% of them come from one
event, the Grand Champions Festival. Each team is described by 84
features covering base stats, common moves and abilities, weather and
speed-control archetypes, and defensive type matchups, and six
classifiers are tuned by cross-validation inside 20 random train and
test splits. The two linear support vector machines lead at a mean
test accuracy of 0.622, a weak signal: the corrected 95% interval of
that mean, 0.587 to 0.658, contains the usefulness bar of 0.625, set
at 1.25 times the proportional chance rate.

The technical report, with methods, tables and references, is
[`main.ipynb`](main.ipynb). This repository restructures a Data Colloquium project by Learning Team 8, whose
original notebooks are kept in [`archive/v0-baseline`](archive/v0-baseline)
and under the tag `v0-baseline`.

## Main findings

| Question | Answer |
|---|---|
| Does the sheet predict winning? | Only weakly: best mean test accuracy 0.622 (corrected 95% interval 0.587 to 0.658) against a 0.625 bar; each linear SVM beats the bar in 10 of 20 splits. |
| What does winning mean here? | For the 1,074 teams that played the main event's nine rounds, a 6-3 record. The 0.57 threshold falls one game above 5-4. |
| Which traits go with winning? | Moves and abilities of Basculegion, Kingambit and Floette-Eternal, each with gaps of 18 to 20 percentage points that survive a Holm correction. |
| What does the model use? | Mostly Aqua Jet (Basculegion) and Unburden (Sneasler), the only two features whose importance stays above zero across splits. |
| Does the result depend on the sample? | Little: on nine-round teams the best model reaches 0.644 against a 0.658 bar; with dropped teams kept, 0.603 against 0.632. |

![Dot plot of six models' test accuracy over 20 splits; the best mean, 0.622, has a corrected interval that contains the 0.625 bar](figures/fig06_models.png)

*Test accuracy of six classifiers over 20 random splits. Each thick line is the corrected 95% interval of a model's mean, and the dashed line is the 0.625 bar.*

## What changed from the colloquium version

The original notebooks are now the `vgcwin` package, and a
regression test confirms that it can still reproduce every column of
the colloquium dataset. Four corrections then change the results.

- Records were joined back on player name, so the 106 names that
  appear in more than one event could take another entry's record.
  Each entry now keeps its own record, which gives 1,302 teams where
  the merge gave 1,365.
- Regional, Rotom and Mega forms took the types and stats of their
  base species, and most Megas are listed under the base name with the
  stone as the held item. Forms are now resolved from the name and the
  held item, which changes at least one feature for 1,290 of the 1,302
  teams.
- The scaler was refit on the test split, and hyperparameters were
  read from test curves. The scaler now sits in a pipeline, and
  five-fold cross-validation on the training part chooses each value.
- Precision and recall came from counts typed by hand, and the section
  labelled as the support vector machine scored the XGBoost model.
  Every metric now comes from the model's own predictions over 20
  splits, with a corrected interval for each mean.

With these fixes, the colloquium's gradient boosting accuracy of 0.623
falls to 0.599.

## Repository layout

```
data/raw/            scraped standings (six events) and the base stat table
data/sources.yaml    tournament IDs, names and dates
src/vgcwin/          the package: scraping, cleaning, features, models, figures
scripts/             the pipeline, run in order
results/             every table the report quotes
figures/             report figures (PNG, SVG, PDF, alt text)
tests/               unit tests and the colloquium regression test
docs/                data notes and the audits of prose, code, methods and charts
main.ipynb           the technical report, built by scripts/build_report.py
archive/v0-baseline/ the colloquium notebooks and data, unchanged
```

## Reproduce

<details>
<summary>Run order</summary>

```bash
pip install -e ".[dev]"
python scripts/build_dataset.py   # clean teams, features, data summaries
python scripts/describe_data.py   # usage, flag gaps and flag owners
python scripts/train_models.py    # 6 models x 20 splits, plus two sensitivity samples
python scripts/make_figures.py    # figures/
python scripts/build_report.py    # main.ipynb
pytest                            # the test suite
```

The analysis reads only the saved files in `data/raw`, and
`vgcwin.scrape` holds the scraper for collecting further events.
</details>

## Data and credits

Standings and team sheets are public pages of the Limitless
tournament platform (play.limitlesstcg.com). The raw files include
the player names shown on those pages, which the analysis uses only to
keep each player's teams on one side of a split; [`docs/DATA.md`](docs/DATA.md)
describes the data and how to ask for a name to be removed. The
original colloquium project was built by Learning Team 8 of the Data
Colloquium. The machine learning notebooks in
`archive/v0-baseline/ML_NTBKS` are course materials by their named
authors and are kept only as part of the archive.
