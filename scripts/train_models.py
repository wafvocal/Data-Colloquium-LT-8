"""Evaluate the classifiers and write the model results.

Run from the repository root after ``scripts/build_dataset.py``::

    python scripts/train_models.py

Writes to ``results/``: per-split test metrics (``model_test.csv``),
validation curves (``model_curves.csv``), the summary table
(``model_summary.csv``), the pooled confusion matrix of the best
model (``confusion.csv``), its permutation importances
(``feature_importance.csv``), a check with player names kept out of
the test split (``grouped_split.csv``) and the target balance
(``target_balance.csv``).
"""

import pandas as pd

from vgcwin import config, models
from vgcwin.dataset import feature_columns, modelling_sample, target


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
                "threshold": config.WIN_THRESHOLD,
                "min_games": config.MIN_GAMES,
            }
        ]
    ).to_csv(config.RESULTS / "target_balance.csv", index=False)

    test, curves, predictions = models.evaluate(x, y)
    test.to_csv(config.RESULTS / "model_test.csv", index=False)
    curves.to_csv(config.RESULTS / "model_curves.csv", index=False)
    summary = models.summarise(test)
    summary.to_csv(config.RESULTS / "model_summary.csv", index=False)

    best = summary.iloc[0]
    spec = models.SPEC_BY_NAME[best["model"]]
    value = best["chosen_mode"]
    if isinstance(spec.grid[0], int):
        value = int(value)
    models.pooled_confusion(predictions, spec.name).to_csv(
        config.RESULTS / "confusion.csv"
    )
    models.importance(x, y, spec, value).to_csv(
        config.RESULTS / "feature_importance.csv", index=False
    )
    models.grouped_split_check(x, y, sample["Name"], spec, value).to_csv(
        config.RESULTS / "grouped_split.csv", index=False
    )
    print(summary[["label", "accuracy_mean", "roc_auc_mean"]].to_string())
    print(f"1.25 x PCC = {pcc_125:.3f}; best model {spec.label} ({value})")


if __name__ == "__main__":
    main()
