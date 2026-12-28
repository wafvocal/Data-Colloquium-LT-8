"""Repeated-split evaluation of the five classifiers of the v0 baseline.

Each model is a pipeline of a standard scaler and a classifier, so the
scaler is fit on training rows only. For every random split the
hyperparameter is chosen by five-fold cross-validation on the training
part, over the grid the v0 notebooks searched, extended downward where
the v0 grid's smallest value was chosen most often, and the chosen
model is scored once on the held-out part.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupShuffleSplit,
    StratifiedKFold,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from vgcwin.config import N_SPLITS, SEED, TEST_SIZE


@dataclass(frozen=True)
class ModelSpec:
    """A classifier, the hyperparameter searched and its grid.

    Attributes
    ----------
    name : str
        Short label used in result files.
    label : str
        Name used in figures and tables.
    make : callable
        Returns a fresh unfitted estimator given a random seed.
    param : str
        Hyperparameter of the estimator that is searched.
    grid : list
        Values searched, as in the v0 notebooks.
    """

    name: str
    label: str
    make: object
    param: str
    grid: list


SPECS = [
    ModelSpec(
        "knn",
        "k-nearest neighbours",
        lambda seed: KNeighborsClassifier(),
        "n_neighbors",
        list(range(1, 31)),
    ),
    ModelSpec(
        "rf",
        "Random forest",
        lambda seed: RandomForestClassifier(random_state=seed, n_jobs=1),
        "n_estimators",
        list(range(10, 101, 10)),
    ),
    ModelSpec(
        "gbm",
        "Gradient boosting",
        lambda seed: GradientBoostingClassifier(random_state=seed),
        "learning_rate",
        [0.002, 0.005, 0.01, 0.05, 0.1, 0.2, 0.3],
    ),
    ModelSpec(
        "xgb",
        "XGBoost",
        lambda seed: XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        ),
        "max_depth",
        list(range(1, 11)),
    ),
    ModelSpec(
        "svm_l1",
        "Linear SVM (L1)",
        lambda seed: LinearSVC(
            penalty="l1", dual=False, max_iter=50_000, random_state=seed
        ),
        "C",
        [0.0001, 0.001, 0.003, 0.01, 0.1, 1, 10, 100],
    ),
    ModelSpec(
        "svm_l2",
        "Linear SVM (L2)",
        lambda seed: LinearSVC(
            penalty="l2", dual=False, max_iter=50_000, random_state=seed
        ),
        "C",
        [0.0001, 0.001, 0.003, 0.01, 0.1, 1, 10, 100],
    ),
]
SPEC_BY_NAME = {spec.name: spec for spec in SPECS}


def pipeline(spec, seed):
    """Wrap a model in a pipeline with a standard scaler.

    Parameters
    ----------
    spec : ModelSpec
        The model to wrap.
    seed : int
        Random seed for the estimator.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Steps ``scale`` and ``model``.
    """
    return Pipeline([("scale", StandardScaler()), ("model", spec.make(seed))])


def proportional_chance(y):
    """Proportional chance criterion and the 1.25 times target.

    Parameters
    ----------
    y : array-like of int
        Class labels.

    Returns
    -------
    tuple of float
        The sum of squared class shares, which is the accuracy of
        guessing labels at their observed rates, and 1.25 times it,
        the bar the v0 course materials set for a useful model.
    """
    shares = pd.Series(y).value_counts(normalize=True)
    pcc = float((shares**2).sum())
    return pcc, 1.25 * pcc


def scores(model, x, y):
    """Classification metrics of a fitted model on one data set.

    Parameters
    ----------
    model : sklearn estimator
        Fitted pipeline.
    x : pandas.DataFrame
        Features.
    y : pandas.Series
        True labels.

    Returns
    -------
    dict
        Accuracy, precision, recall, F1 and ROC AUC.
    """
    predicted = model.predict(x)
    if hasattr(model, "predict_proba"):
        ranking = model.predict_proba(x)[:, 1]
    else:
        ranking = model.decision_function(x)
    return {
        "accuracy": accuracy_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "f1": f1_score(y, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y, ranking),
    }


def tune(spec, x_train, y_train, seed, n_jobs=-1):
    """Choose a hyperparameter by five-fold cross-validation.

    Parameters
    ----------
    spec : ModelSpec
        The model and its grid.
    x_train, y_train : pandas objects
        Training rows.
    seed : int
        Seed for the estimator and the fold split.
    n_jobs : int, optional
        Parallel jobs for the search.

    Returns
    -------
    sklearn.model_selection.GridSearchCV
        The fitted search, refit on all training rows with the value
        of highest mean validation accuracy.
    """
    search = GridSearchCV(
        pipeline(spec, seed),
        {f"model__{spec.param}": spec.grid},
        scoring="accuracy",
        cv=StratifiedKFold(5, shuffle=True, random_state=seed),
        return_train_score=True,
        n_jobs=n_jobs,
    )
    return search.fit(x_train, y_train)


def evaluate(x, y, specs=SPECS, n_splits=N_SPLITS, seed=SEED, n_jobs=-1):
    """Tune and test every model over repeated stratified splits.

    Parameters
    ----------
    x : pandas.DataFrame
        Features of the modelling sample.
    y : pandas.Series
        Binary target.
    specs : list of ModelSpec, optional
        Models to evaluate.
    n_splits : int, optional
        Number of random train and test splits.
    seed : int, optional
        Seed of the first split; split ``i`` uses ``seed + i``.
    n_jobs : int, optional
        Parallel jobs for each grid search.

    Returns
    -------
    test : pandas.DataFrame
        One row per model and split: chosen value, test metrics,
        training accuracy and the chance criterion of the test labels.
    curves : pandas.DataFrame
        Mean training and validation accuracy for every grid value,
        one row per model, split and value.
    predictions : pandas.DataFrame
        Test-set labels and predictions, one row per model, split and
        test entry.
    """
    tests, curves, predictions = [], [], []
    for i in range(n_splits):
        split_seed = seed + i
        x_tr, x_te, y_tr, y_te = train_test_split(
            x,
            y,
            test_size=TEST_SIZE,
            stratify=y,
            random_state=split_seed,
        )
        pcc, target_125 = proportional_chance(y_te)
        for spec in specs:
            search = tune(spec, x_tr, y_tr, split_seed, n_jobs=n_jobs)
            best = search.best_estimator_
            tests.append(
                {
                    "model": spec.name,
                    "split": i,
                    "param": spec.param,
                    "chosen": search.best_params_[f"model__{spec.param}"],
                    "train_accuracy": accuracy_score(y_tr, best.predict(x_tr)),
                    **scores(best, x_te, y_te),
                    "pcc": pcc,
                    "pcc_125": target_125,
                }
            )
            results = search.cv_results_
            curves.append(
                pd.DataFrame(
                    {
                        "model": spec.name,
                        "split": i,
                        "value": spec.grid,
                        "train_accuracy": results["mean_train_score"],
                        "validation_accuracy": results["mean_test_score"],
                    }
                )
            )
            predictions.append(
                pd.DataFrame(
                    {
                        "model": spec.name,
                        "split": i,
                        "row": x_te.index,
                        "y_true": y_te.to_numpy(),
                        "y_pred": best.predict(x_te),
                    }
                )
            )
    return (
        pd.DataFrame(tests),
        pd.concat(curves, ignore_index=True),
        pd.concat(predictions, ignore_index=True),
    )


def corrected_interval(scores, test_share=TEST_SIZE, level=0.95):
    """Confidence interval for a mean over repeated random splits.

    The splits share most of their training rows, so their scores are
    correlated and the plain standard error is too small. The
    corrected resampled t interval of Nadeau and Bengio (2003)
    inflates the variance by ``1/J + n_test/n_train``.

    Parameters
    ----------
    scores : array-like of float
        One score per split.
    test_share : float, optional
        Share of rows in each test split.
    level : float, optional
        Confidence level.

    Returns
    -------
    tuple of float
        Mean, lower bound, upper bound and the corrected standard
        error.
    """
    values = np.asarray(scores, dtype=float)
    j = len(values)
    ratio = test_share / (1 - test_share)
    se = np.sqrt((1 / j + ratio) * values.var(ddof=1))
    half = stats.t.ppf(0.5 + level / 2, j - 1) * se
    mean = values.mean()
    return mean, mean - half, mean + half, se


def summarise(test):
    """Mean and standard deviation of test metrics for each model.

    Parameters
    ----------
    test : pandas.DataFrame
        First output of :func:`evaluate`.

    Returns
    -------
    pandas.DataFrame
        One row per model, sorted by mean test accuracy, with the most
        often chosen hyperparameter value, how often it was chosen, the
        share of splits in which test accuracy beat 1.25 times the
        chance criterion, and the corrected 95% interval of mean
        accuracy (:func:`corrected_interval`).
    """
    metrics = ["train_accuracy", "accuracy", "precision", "recall", "f1"]
    metrics.append("roc_auc")
    grouped = test.groupby("model")
    table = grouped[metrics].agg(["mean", "std"])
    table.columns = [f"{m}_{s}" for m, s in table.columns]
    table["chosen_mode"] = grouped["chosen"].agg(lambda s: s.mode().iloc[0])
    table["chosen_mode_share"] = grouped["chosen"].agg(
        lambda s: (s == s.mode().iloc[0]).mean()
    )
    intervals = grouped["accuracy"].apply(corrected_interval)
    table["accuracy_ci_low"] = intervals.map(lambda r: r[1])
    table["accuracy_ci_high"] = intervals.map(lambda r: r[2])
    table["pcc_125_mean"] = grouped["pcc_125"].mean()
    beats = test["accuracy"] > test["pcc_125"]
    table["share_beating_pcc_125"] = beats.groupby(test["model"]).mean()
    table.insert(0, "label", [SPEC_BY_NAME[m].label for m in table.index])
    table = table.sort_values("accuracy_mean", ascending=False)
    return table.rename_axis("model").reset_index()


def pooled_confusion(predictions, model):
    """Confusion matrix of one model summed over all test splits.

    Parameters
    ----------
    predictions : pandas.DataFrame
        Third output of :func:`evaluate`.
    model : str
        Model name.

    Returns
    -------
    pandas.DataFrame
        Counts with true labels as rows and predicted labels as
        columns, both ordered 0 then 1.
    """
    rows = predictions.loc[predictions["model"] == model]
    matrix = confusion_matrix(rows["y_true"], rows["y_pred"], labels=[0, 1])
    return pd.DataFrame(
        matrix,
        index=pd.Index([0, 1], name="true"),
        columns=pd.Index([0, 1], name="predicted"),
    )


def importance(x, y, spec, value, n_splits=N_SPLITS, seed=SEED, n_jobs=-1):
    """Permutation importance of each feature on held-out rows.

    The model is refit with a fixed hyperparameter on each split, and
    each feature's importance is the mean drop in test accuracy when
    its values are shuffled, averaged over ten shuffles.

    Parameters
    ----------
    x : pandas.DataFrame
        Features.
    y : pandas.Series
        Target.
    spec : ModelSpec
        Model to explain.
    value : object
        Hyperparameter value to use.
    n_splits : int, optional
        Number of random splits.
    seed : int, optional
        Seed of the first split.
    n_jobs : int, optional
        Parallel jobs for the shuffles.

    Returns
    -------
    pandas.DataFrame
        Feature, mean, standard deviation and 2.5 and 97.5 percentiles
        of the accuracy drop over splits, sorted from largest mean
        drop.
    """
    drops = []
    for i in range(n_splits):
        x_tr, x_te, y_tr, y_te = train_test_split(
            x, y, test_size=TEST_SIZE, stratify=y, random_state=seed + i
        )
        model = pipeline(spec, seed + i)
        model.set_params(**{f"model__{spec.param}": value})
        model.fit(x_tr, y_tr)
        result = permutation_importance(
            model,
            x_te,
            y_te,
            scoring="accuracy",
            n_repeats=10,
            random_state=seed + i,
            n_jobs=n_jobs,
        )
        drops.append(result.importances_mean)
    drops = np.vstack(drops)
    table = pd.DataFrame(
        {
            "feature": x.columns,
            "importance_mean": drops.mean(axis=0),
            "importance_std": drops.std(axis=0, ddof=1),
            "importance_p025": np.percentile(drops, 2.5, axis=0),
            "importance_p975": np.percentile(drops, 97.5, axis=0),
        }
    )
    return table.sort_values("importance_mean", ascending=False)


def grouped_split_check(
    x, y, groups, spec, value, n_splits=N_SPLITS, seed=SEED
):
    """Test accuracy when no player name is in both train and test.

    Parameters
    ----------
    x : pandas.DataFrame
        Features.
    y : pandas.Series
        Target.
    groups : pandas.Series
        Player name of each entry.
    spec : ModelSpec
        Model to test.
    value : object
        Hyperparameter value to use.
    n_splits : int, optional
        Number of random group splits.
    seed : int, optional
        Seed of the splitter.

    Returns
    -------
    pandas.DataFrame
        One row per split with the test metrics and the chance
        criterion of the test labels.
    """
    splitter = GroupShuffleSplit(
        n_splits=n_splits, test_size=TEST_SIZE, random_state=seed
    )
    rows = []
    for i, (train, test) in enumerate(splitter.split(x, y, groups)):
        model = pipeline(spec, seed + i)
        model.set_params(**{f"model__{spec.param}": value})
        model.fit(x.iloc[train], y.iloc[train])
        _, target_125 = proportional_chance(y.iloc[test])
        rows.append(
            {
                "split": i,
                **scores(model, x.iloc[test], y.iloc[test]),
                "pcc_125": target_125,
            }
        )
    return pd.DataFrame(rows)
