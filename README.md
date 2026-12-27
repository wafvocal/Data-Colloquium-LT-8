# Predicting winning teams from team sheets in six Pokémon Champions VGC tournaments, April 2026

[![CI](https://github.com/wafvocal/Data-Colloquium-LT-8/actions/workflows/ci.yml/badge.svg)](https://github.com/wafvocal/Data-Colloquium-LT-8/actions/workflows/ci.yml)
![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-1f5fa6)

Players in competitive Pokémon doubles publish their full team sheets
on the Limitless tournament platform, so a whole field's team choices
can be set beside its results. This project scrapes the standings and
sheets of six online Regulation Set M-A events from April 2026 and
asks whether a team's composition predicts whether it wins at least
57% of its games. Of 6,434 scraped entries, 1,302 teams finished their
event with at least eight games; each is described by 86 features
covering base stats, common moves and abilities, weather and
speed-control archetypes, and defensive type matchups. Six classifiers
are tuned by cross-validation inside 20 random train and test splits.
The best, a linear SVM, reaches a mean test accuracy of 0.620 (ROC AUC
0.660), just under the bar of 0.625 set at 1.25 times the
proportional chance rate, so team sheets carry a weak but measurable
signal about results.

The full technical report, with methods, tables and references, is
[`main.ipynb`](main.ipynb). This repository is the restructured
edition of a Data Colloquium project by Learning Team 8, and the
original notebooks are kept in
[`archive/v0-baseline`](archive/v0-baseline) and under the tag
`v0-baseline`.

## Main findings

| Question | Answer |
|---|---|
| Does the sheet predict winning? | Weakly. Best mean test accuracy 0.620 (sd 0.028) against a 0.625 bar, cleared in 7 of 20 splits. |
| Which traits go with winning? | Signatures of Basculegion (Adaptability, Aqua Jet, Last Respects) and Kingambit (Kowtow Cleave, Defiant), about 19 points above teams without them. |
| Do stat averages matter? | Little: correlation with winning is 0.16 for attack and 0.12 for HP. |
| Is the signal an artefact of repeat players? | No. With player names kept out of the test split, accuracy is 0.614. |

![Figure 6](figures/fig06_models.png)

## What changed from the colloquium version

The original notebooks were rebuilt as the `vgcwin` package, and a
regression test confirms that the package reproduces every column of
the colloquium dataset before the corrections below.

- Records were joined back on player name, which matched 106 names
  that appear in more than one event to the wrong record. Each entry
  is now judged on its own record (1,302 teams in place of 1,365).
- Regional, Rotom and some Mega forms took the types of their base
  species. Form names are now resolved first, which changes at least
  one feature for up to 389 modelled teams.
- The scaler was refit on the test split and hyperparameters were
  read from test curves. The scaler now sits in a pipeline, and
  five-fold cross-validation on the training part chooses each value.
- Precision and recall came from counts typed by hand, and the SVM
  section scored the XGBoost model. Metrics now come from each
  model's own predictions over 20 splits.

## Repository layout

```
data/raw/            scraped standings (6 events) and the base stat table
data/sources.yaml    tournament IDs, names and dates
src/vgcwin/          the package: scraping, cleaning, features, models, figures
scripts/             the pipeline, run in order
results/             every table the report quotes
figures/             report figures (PNG, SVG, PDF, alt text)
tests/               unit tests and the v0 regression test
main.ipynb           the technical report, built by scripts/build_report.py
archive/v0-baseline/ the colloquium notebooks and data, unchanged
```

## Reproduce

<details>
<summary>Run order (about five minutes on a laptop)</summary>

```bash
pip install -e ".[dev]"
python scripts/build_dataset.py   # clean teams, features, data summaries
python scripts/describe_data.py   # usage and flag summaries
python scripts/train_models.py    # 6 models x 20 splits
python scripts/make_figures.py    # figures/
python scripts/build_report.py    # main.ipynb
pytest                            # 54 tests
```

The analysis reads the saved files in `data/raw` and makes no network
requests. `vgcwin.scrape` holds the scraper for anyone collecting
further events.
</details>

## Data and credits

Standings and team sheets are public pages of the Limitless
tournament platform (play.limitlesstcg.com). The original colloquium
project was built by Learning Team 8 of the Data Colloquium; the
machine learning notebooks in `archive/v0-baseline/ML_NTBKS` are course
materials by their named authors and are kept only as part of the
archive.
