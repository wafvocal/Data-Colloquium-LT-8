"""Render tests: every figure draws from small inputs and saves."""

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest

from vgcwin import explore, figures, models, viz
from vgcwin.dataset import feature_label

mpl.use("Agg")


@pytest.fixture
def evaluation():
    """Run a two-model evaluation on a small synthetic data set."""
    rng = np.random.default_rng(1)
    x = pd.DataFrame(rng.normal(size=(80, 3)), columns=["a", "b", "c"])
    y = pd.Series((x["a"] > 0).astype(int))
    specs = [models.SPEC_BY_NAME["knn"], models.SPEC_BY_NAME["svm_l2"]]
    test, curves, predictions = models.evaluate(
        x, y, specs=specs, n_splits=2, n_jobs=1
    )
    return x, y, specs, test, curves, predictions


def test_every_figure_renders(tmp_path, evaluation, teams):
    """Each figure function returns a figure that saves to disk."""
    x, y, specs, test, _, predictions = evaluation
    summary = models.summarise(test)
    flags = pd.DataFrame(
        {"move_aqua_jet": (x["a"] > 0).astype(int), "move_x": 1}
    )
    association = explore.feature_association(flags, y, n_boot=20)
    usage = explore.pokemon_usage(teams, teams["games"] >= 0)
    importance = models.importance(x, y, specs[1], 1, n_splits=2, n_jobs=1)
    records = pd.DataFrame(
        {"wins": [4, 5, 6, 7], "losses": [5, 4, 3, 2], "teams": [9, 12, 15, 4]}
    )
    drawn = [
        figures.funnel_figure(
            [("A", 100, ""), ("B", 80, "x"), ("C", 30, "y")],
            [("main", 25), ("small", 5)],
            "t",
            "s",
            "src",
        ),
        figures.records_figure(records, 6, "t", "s", "src"),
        figures.usage_figure(usage, 2, 0.5, "t", "s", "src"),
        figures.association_figure(
            association, ["a", "b"], 0.05, "t", "s", "src"
        ),
        figures.models_figure(test, summary, ["knn"], "t", "s", "src"),
        figures.importance_figure(
            importance, list(importance["feature"]), "t", "s", "src"
        ),
        figures.confusion_figure(
            models.pooled_confusion(predictions, "knn"),
            2,
            ["below", "winning"],
            "t",
            "s",
            "src",
        ),
    ]
    for i, fig in enumerate(drawn):
        viz.save(fig, f"f{i}", folder=tmp_path, alt="alt text")
        assert (tmp_path / f"f{i}.png").stat().st_size > 0
        assert (tmp_path / f"f{i}.alt.txt").read_text().strip() == "alt text"
        # Title, subtitle and source line are drawn on every figure.
        assert {"t", "s", "Source: src"} <= {t.get_text() for t in fig.texts}


def test_curves_figure_has_six_panels():
    """The curve figure draws one panel per model in a 2 by 3 grid."""
    specs = models.SPECS
    full = pd.concat(
        [
            pd.DataFrame(
                {
                    "model": s.name,
                    "split": 0,
                    "value": s.grid,
                    "train_accuracy": 0.7,
                    "validation_accuracy": 0.6,
                }
            )
            for s in specs
        ]
    )
    fig = figures.curves_figure(
        full, specs, {"knn": 5, "svm_l2": 0.01}, 0.62, "t", "s", "src"
    )
    assert len(fig.axes) == 6
    assert fig.axes[0].get_xlabel() == "Neighbours k"


def test_wilson_interval_brackets_the_share():
    """The interval holds the observed share and stays in [0, 1]."""
    low, high = figures.wilson_interval([0, 30, 50], [50, 50, 50])
    assert low[0] == pytest.approx(0, abs=1e-12)
    assert low[1] < 0.6 < high[1]
    assert high[2] == pytest.approx(1)


@pytest.mark.parametrize(
    ("column", "label"),
    [
        ("move_aqua_jet", "Aqua Jet (move)"),
        ("move_will_o_wisp", "Will-O-Wisp (move)"),
        ("ability_flower_veil", "Flower Veil (ability)"),
        ("archetype_trick_room", "Trick Room (archetype)"),
        ("psychic_type_matchup_score", "Psychic matchup score"),
        ("team_avg_sp_attack", "Mean Sp. attack"),
        ("team_avg_hp", "Mean HP"),
        ("Name", "Name"),
    ],
)
def test_feature_label(column, label):
    """Feature columns read as plain labels."""
    assert feature_label(column) == label
