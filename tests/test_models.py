"""Tests for the model evaluation on a small synthetic data set."""

import numpy as np
import pandas as pd
import pytest

from vgcwin import models


@pytest.fixture
def data():
    """Two informative features and one noise feature, 120 rows."""
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(120, 3)), columns=["a", "b", "noise"])
    y = pd.Series(((x["a"] + x["b"]) > 0).astype(int), name="y")
    return x, y


def test_proportional_chance():
    """Equal classes give 0.5 and a 1.25 target of 0.625."""
    pcc, target = models.proportional_chance([0, 1, 0, 1])
    assert pcc == pytest.approx(0.5)
    assert target == pytest.approx(0.625)


def test_pipeline_scales_inside():
    """The scaler is the first step, so it is fit on training rows."""
    pipe = models.pipeline(models.SPEC_BY_NAME["knn"], 0)
    assert list(pipe.named_steps) == ["scale", "model"]


def test_evaluate_and_summarise(data):
    """Every model yields one test row per split and a summary row."""
    x, y = data
    specs = [models.SPEC_BY_NAME["knn"], models.SPEC_BY_NAME["svm_l2"]]
    test, curves, predictions = models.evaluate(
        x, y, specs=specs, n_splits=2, n_jobs=1
    )
    assert len(test) == 4
    assert set(test["model"]) == {"knn", "svm_l2"}
    assert len(curves) == 2 * (30 + 5)
    assert len(predictions) == 2 * 2 * 24
    summary = models.summarise(test)
    assert summary.loc[0, "accuracy_mean"] > 0.8
    # The SVM is scored on its own predictions.
    svm = predictions[predictions["model"] == "svm_l2"]
    assert (svm["y_pred"] == svm["y_true"]).mean() > 0.8


def test_confusion_and_importance(data):
    """Counts add up and the noise feature ranks last."""
    x, y = data
    spec = models.SPEC_BY_NAME["svm_l2"]
    _, _, predictions = models.evaluate(
        x, y, specs=[spec], n_splits=2, n_jobs=1
    )
    matrix = models.pooled_confusion(predictions, "svm_l2")
    assert matrix.to_numpy().sum() == 48
    table = models.importance(x, y, spec, 1, n_splits=2, n_jobs=1)
    assert table.iloc[-1]["feature"] == "noise"


def test_grouped_split_check(data):
    """No group appears on both sides of a grouped split."""
    x, y = data
    groups = pd.Series(np.arange(len(x)) // 2)
    spec = models.SPEC_BY_NAME["svm_l2"]
    table = models.grouped_split_check(x, y, groups, spec, 1, n_splits=3)
    assert len(table) == 3
    assert table["accuracy"].between(0, 1).all()
