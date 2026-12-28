"""Descriptive summaries of the modelling sample."""

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from vgcwin.config import SEED, SLOT_COLS
from vgcwin.dataset import target
from vgcwin.stats import form_name
from vgcwin.teams import slot_parts, team_values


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
        bootstrap interval, its bootstrap standard error (``se``),
        sorted by the difference. A flag that every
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
        spread = np.nanstd(boot, axis=0, ddof=1)
    table = pd.DataFrame(
        {
            "feature": x.columns,
            "share_with": values.mean(0),
            "winning_with": on,
            "winning_without": off,
            "difference": on - off,
            "ci_low": low,
            "ci_high": high,
            "se": spread,
        }
    )
    table["p_value"] = two_proportion_p(values, outcome)
    table["p_holm"] = holm(table["p_value"].to_numpy())
    return table.sort_values("difference", ascending=False)


def two_proportion_p(flags, outcome):
    """Two-sided p-value of the winning-share gap for each flag.

    Parameters
    ----------
    flags : numpy.ndarray of bool
        Teams by flags.
    outcome : numpy.ndarray of int
        Binary target.

    Returns
    -------
    numpy.ndarray
        Pooled two-proportion z-test p-values; NaN for a constant flag.
    """
    n_on = flags.sum(0)
    n_off = (~flags).sum(0)
    wins_on = (flags * outcome[:, None]).sum(0)
    wins_off = outcome.sum() - wins_on
    with np.errstate(invalid="ignore", divide="ignore"):
        pooled = (wins_on + wins_off) / (n_on + n_off)
        se = np.sqrt(pooled * (1 - pooled) * (1 / n_on + 1 / n_off))
        z = (wins_on / n_on - wins_off / n_off) / se
    return 2 * stats.norm.sf(np.abs(z))


def holm(p_values):
    """Holm step-down adjustment of a family of p-values.

    Parameters
    ----------
    p_values : numpy.ndarray
        Raw p-values; NaN entries are left out of the family.

    Returns
    -------
    numpy.ndarray
        Adjusted p-values, capped at 1, NaN where the input is NaN.
    """
    adjusted = np.full(len(p_values), np.nan)
    keep = np.flatnonzero(~np.isnan(p_values))
    order = keep[np.argsort(p_values[keep])]
    m = len(order)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * p_values[index])
        adjusted[index] = min(running, 1.0)
    return adjusted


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


def flag_owners(teams, sample_rows, flags):
    """Name the Pokemon that most often carries each move or ability.

    Parameters
    ----------
    teams : pandas.DataFrame
        Clean teams with the six slot columns.
    sample_rows : pandas.Series of bool
        Marks the teams in the modelling sample.
    flags : list of str
        Feature columns such as ``move_aqua_jet`` or
        ``ability_unburden``.

    Returns
    -------
    pandas.DataFrame
        For each flag, the Pokemon (base species) whose slots carry it
        most often in the sample and that Pokemon's share of all slots
        carrying it.
    """
    from vgcwin.features import feature_name

    counts = {}
    for _, row in teams.loc[sample_rows].iterrows():
        for col in SLOT_COLS:
            parts = slot_parts(row[col])
            if parts is None:
                continue
            name, _, ability, moves = parts
            species = form_name(name).split("-Mega")[0]
            keys = [f"ability_{feature_name(ability)}"]
            keys += [f"move_{feature_name(m)}" for m in moves]
            for key in keys:
                counts.setdefault(key, {}).setdefault(species, 0)
                counts[key][species] += 1
    rows = []
    for flag in flags:
        carriers = counts.get(flag, {})
        total = sum(carriers.values())
        top = max(carriers, key=carriers.get) if carriers else None
        rows.append(
            {
                "feature": flag,
                "owner": top,
                "owner_share": carriers[top] / total if top else np.nan,
            }
        )
    return pd.DataFrame(rows)
