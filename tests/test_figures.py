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
    drawn = [
        figures.pipeline_figure([("A", "a"), ("B", "b")], "t", "s", "src"),
        figures.win_rate_figure(pd.Series([0.2, 0.6]), 0.57, "t", "s", "x"),
        figures.usage_figure(usage, 2, "t", "s", "src"),
        figures.association_figure(association, ["a", "b"], "t", "s", "src"),
        figures.models_figure(test, summary, "t", "s", "src"),
        figures.importance_figure(
            importance, list(importance["feature"]), "t", "s", "src"
        ),
        figures.confusion_figure(
            models.pooled_confusion(predictions, "knn"),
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
    fig = figures.curves_figure(full, specs, "t", "s", "src")
    assert len(fig.axes) == 6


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
