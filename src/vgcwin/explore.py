"""Descriptive summaries of the modelling sample."""

import warnings

import numpy as np
import pandas as pd

from vgcwin.config import SEED
from vgcwin.dataset import target
from vgcwin.stats import form_name
from vgcwin.teams import team_values


def pokemon_usage(teams, sample_rows):
    """Share of teams using each Pokemon and their mean win rate.

    Parameters
    ----------
    teams : pandas.DataFrame
        Clean teams with the six slot columns.
    sample_rows : pandas.Series of bool
        Marks the teams in the modelling sample.

    Returns
    -------
    pandas.DataFrame
        One row per Pokemon in the sample with the number and share of
        teams using it, their mean win rate and the share of them that
        reach the winning threshold, sorted by use.
    """
    sample = teams.loc[sample_rows].reset_index(drop=True)
    names = sample.apply(
        lambda row: sorted({form_name(n) for n in team_values(row, 0) if n}),
        axis=1,
    )
    long = pd.DataFrame(
        {
            "pokemon": names,
            "win_rate": sample["win_rate_exact"],
            "winning": target(sample),
        }
    ).explode("pokemon")
    table = long.groupby("pokemon").agg(
        teams=("win_rate", "size"),
        mean_win_rate=("win_rate", "mean"),
        share_winning=("winning", "mean"),
    )
    table["share_of_teams"] = table["teams"] / len(sample)
    return table.sort_values("teams", ascending=False).reset_index()


def feature_association(x, y, n_boot=1000, seed=SEED):
    """Winning share of teams with a flag minus those without it.

    Parameters
    ----------
    x : pandas.DataFrame
        0/1 indicator features.
    y : pandas.Series
        Binary target.
    n_boot : int, optional
        Bootstrap resamples for the 95% interval.
    seed : int, optional
        Seed of the bootstrap.

    Returns
    -------
    pandas.DataFrame
        For each feature: share of teams carrying it, winning share
        with and without it, the difference and its 95% percentile
        bootstrap interval, sorted by the difference. A flag that every
        team carries, or none does, gets NaN for the difference and the
        interval.
    """
    rng = np.random.default_rng(seed)
    values, outcome = x.to_numpy(dtype=bool), y.to_numpy()
    n = len(outcome)

    def gaps(flags, wins):
        with np.errstate(invalid="ignore", divide="ignore"):
            on = (flags * wins[:, None]).sum(0) / flags.sum(0)
            off = (~flags * wins[:, None]).sum(0) / (~flags).sum(0)
        return on, off

    on, off = gaps(values, outcome)
    boot = np.empty((n_boot, values.shape[1]))
    for b in range(n_boot):
        pick = rng.integers(0, n, n)
        b_on, b_off = gaps(values[pick], outcome[pick])
        boot[b] = b_on - b_off
    with warnings.catch_warnings():
        # Constant flags leave an all-NaN column; their interval is NaN.
        warnings.simplefilter("ignore", RuntimeWarning)
        low, high = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    table = pd.DataFrame(
        {
            "feature": x.columns,
            "share_with": values.mean(0),
            "winning_with": on,
            "winning_without": off,
            "difference": on - off,
            "ci_low": low,
            "ci_high": high,
        }
    )
    return table.sort_values("difference", ascending=False)


def stat_correlations(table, y):
    """Point-biserial correlation of each stat average with the target.

    Parameters
    ----------
    table : pandas.DataFrame
        Modelling sample with the ``team_avg_`` columns.
    y : pandas.Series
        Binary target.

    Returns
    -------
    pandas.DataFrame
        Stat name and its Pearson correlation with the 0/1 target.
    """
    cols = [c for c in table.columns if c.startswith("team_avg_")]
    return pd.DataFrame(
        {
            "stat": [c.removeprefix("team_avg_") for c in cols],
            "correlation": [table[c].corr(y) for c in cols],
        }
    )
