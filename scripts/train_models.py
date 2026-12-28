"""Evaluate the classifiers and write the model results.

Run from the repository root after ``scripts/build_dataset.py``::

    python scripts/train_models.py

Writes to ``results/``: per-split test metrics (``model_test.csv``),
validation curves (``model_curves.csv``), the summary table
(``model_summary.csv``), the pooled confusion matrix of the best
model (``confusion.csv``), its permutation importances
(``feature_importance.csv``), a check with player names kept out of
the test split (``grouped_split.csv``), the target balance
(``target_balance.csv``) and every model on two other definitions of
the sample (``sensitivity.csv``).
"""

import pandas as pd

from vgcwin import config, models
from vgcwin.dataset import feature_columns, modelling_sample, target


def sensitivity(table):
    """Evaluate every model on two other definitions of the sample.

    ``nine_rounds_main_event`` keeps the main event's teams with
    exactly nine games, where winning means a 6-3 record or better, so
    the label no longer depends on how far an event ran.
    ``with_dropped`` keeps every team with enough games, dropped or
    not, which removes the survivorship of the main sample.

    Parameters
    ----------
    table : pandas.DataFrame
        Full feature table.

    Returns
    -------
    pandas.DataFrame
        One row per population and model with its size, winning share,
        majority-class rate, chance bar, mean test accuracy with the
        corrected 95% interval, and mean ROC AUC.
    """
    finished = modelling_sample(table)
    populations = {
        "nine_rounds_main_event": finished[
            (finished["games"] == config.NINE_ROUNDS)
            & (finished["tournament"] == config.MAIN_EVENT)
        ].reset_index(drop=True),
        "with_dropped": table[table["games"] >= config.MIN_GAMES].reset_index(
            drop=True
        ),
    }
    rows = []
    for name, sample in populations.items():
        x, y = sample[feature_columns(sample)], target(sample)
        _, pcc_125 = models.proportional_chance(y)
        test, _, _ = models.evaluate(x, y)
        for model, group in test.groupby("model"):
            mean, low, high, _ = models.corrected_interval(group["accuracy"])
            rows.append(
                {
                    "population": name,
                    "model": model,
                    "teams": len(y),
                    "share_winning": y.mean(),
                    "majority_rate": max(y.mean(), 1 - y.mean()),
                    "pcc_125": pcc_125,
                    "accuracy_mean": mean,
                    "accuracy_ci_low": low,
                    "accuracy_ci_high": high,
                    "roc_auc_mean": group["roc_auc"].mean(),
                }
            )
    return pd.DataFrame(rows)


def main():
    """Run the evaluation and write every result file."""
    table = pd.read_csv(config.FEATURES_FILE)
    sample = modelling_sample(table)
    x = sample[feature_columns(sample)]
    y = target(sample)

    pcc, pcc_125 = models.proportional_chance(y)
    pd.DataFrame(
        [
            {
                "teams": len(y),
                "winning": int(y.sum()),
                "share_winning": y.mean(),
                "pcc": pcc,
                "pcc_125": pcc_125,
                "majority_rate": max(y.mean(), 1 - y.mean()),
                "threshold": config.WIN_THRESHOLD,
                "min_games": config.MIN_GAMES,
            }
        ]
    ).pipe(config.save_csv, config.RESULTS / "target_balance.csv", index=False)

    test, curves, predictions = models.evaluate(x, y)
    test.pipe(config.save_csv, config.RESULTS / "model_test.csv", index=False)
    curves.pipe(
        config.save_csv, config.RESULTS / "model_curves.csv", index=False
    )
    summary = models.summarise(test)
    summary.pipe(
        config.save_csv, config.RESULTS / "model_summary.csv", index=False
    )

    best = summary.iloc[0]
    spec = models.SPEC_BY_NAME[best["model"]]
    # The chosen column mixes ints and floats; use the grid value.
    value = next(v for v in spec.grid if v == best["chosen_mode"])
    models.pooled_confusion(predictions, spec.name).pipe(
        config.save_csv, config.RESULTS / "confusion.csv"
    )
    models.importance(x, y, spec, value).pipe(
        config.save_csv, config.RESULTS / "feature_importance.csv", index=False
    )
    models.grouped_split_check(x, y, sample["Name"], spec, value).pipe(
        config.save_csv, config.RESULTS / "grouped_split.csv", index=False
    )
    sensitivity(table).pipe(
        config.save_csv, config.RESULTS / "sensitivity.csv", index=False
    )
    print(summary[["label", "accuracy_mean", "roc_auc_mean"]].to_string())
    print(f"1.25 x PCC = {pcc_125:.3f}; best model {spec.label} ({value})")


if __name__ == "__main__":
    main()
