"""Build the clean team table, the feature table and the data summaries.

Run from the repository root::

    python scripts/build_dataset.py

Writes ``data/interim/teams.csv``, ``data/processed/features.csv`` and
four summaries in ``results/``: entry counts at each filtering step,
how each Pokemon name was matched to the stat table, the share of
teams carrying each feature, and how many teams each feature changes
for once form names are resolved, compared with the v0 lookups.
"""

import pandas as pd

from vgcwin import config
from vgcwin.clean import clean_teams, invalid_mask, load_tournaments
from vgcwin.dataset import (
    build_features,
    feature_columns,
    in_sample,
    modelling_sample,
    target,
    team_members,
)
from vgcwin.stats import StatLookup, load_stats


def filter_counts(raw, teams, sample):
    """Count entries per tournament at each filtering step.

    Parameters
    ----------
    raw : pandas.DataFrame
        All scraped entries.
    teams : pandas.DataFrame
        Entries left after malformed team sheets are dropped.
    sample : pandas.DataFrame
        The modelling sample.

    Returns
    -------
    pandas.DataFrame
        One row per tournament plus a total row.
    """
    counts = pd.DataFrame(
        {
            "scraped": raw.groupby("tournament").size(),
            "malformed": raw.loc[invalid_mask(raw)]
            .groupby("tournament")
            .size(),
            "clean": teams.groupby("tournament").size(),
            "dropped": teams.loc[teams["dropped"]]
            .groupby("tournament")
            .size(),
            "under_min_games": teams.loc[
                ~teams["dropped"] & (teams["games"] < config.MIN_GAMES)
            ]
            .groupby("tournament")
            .size(),
            "modelling": sample.groupby("tournament").size(),
            "winning": sample.loc[target(sample) == 1]
            .groupby("tournament")
            .size(),
        }
    )
    counts = counts.fillna(0).astype(int)
    order = [t["slug"] for t in config.load_sources()["tournaments"]]
    counts = counts.reindex(order)
    counts.loc["total"] = counts.sum()
    return counts.rename_axis("tournament").reset_index()


def feature_shares(table):
    """Mean of each feature in the clean and modelling tables.

    Parameters
    ----------
    table : pandas.DataFrame
        Full feature table.

    Returns
    -------
    pandas.DataFrame
        Feature name, its mean over all clean teams and over the
        modelling sample.
    """
    sample = modelling_sample(table)
    cols = feature_columns(table, drop_total=False)
    return pd.DataFrame(
        {
            "feature": cols,
            "mean_all": table[cols].mean().to_numpy(),
            "mean_sample": sample[cols].mean().to_numpy(),
        }
    )


def form_fix_changes(table, v0_table):
    """Count teams whose features change when forms are resolved.

    Parameters
    ----------
    table : pandas.DataFrame
        Feature table built with form names resolved.
    v0_table : pandas.DataFrame
        Feature table built with the v0 lookups.

    Returns
    -------
    pandas.DataFrame
        Each feature that differs, with the number of clean teams and
        of modelling-sample teams where it differs, and a last row,
        ``any_feature``, counting teams with at least one change.
    """
    keep = in_sample(table)
    rows = []
    any_diff = pd.Series(False, index=table.index)
    for col in feature_columns(table, drop_total=False):
        diff = (table[col] - v0_table[col]).abs() > 1e-9
        any_diff |= diff
        if diff.any():
            rows.append(
                {
                    "feature": col,
                    "teams_changed": int(diff.sum()),
                    "sample_teams_changed": int((diff & keep).sum()),
                }
            )
    rows.append(
        {
            "feature": "any_feature",
            "teams_changed": int(any_diff.sum()),
            "sample_teams_changed": int((any_diff & keep).sum()),
        }
    )
    return pd.DataFrame(rows)


def main():
    """Run the build and write every output file."""
    for folder in (config.INTERIM, config.PROCESSED, config.RESULTS):
        folder.mkdir(parents=True, exist_ok=True)

    raw = load_tournaments()
    teams = clean_teams(raw)
    teams.pipe(config.save_csv, config.TEAMS_FILE, index=False)

    stats = load_stats()
    table = build_features(teams, stats)
    table.pipe(config.save_csv, config.FEATURES_FILE, index=False)
    sample = modelling_sample(table)

    filter_counts(raw, teams, sample).pipe(
        config.save_csv, config.RESULTS / "filter_counts.csv", index=False
    )
    lookup = StatLookup(stats)
    names = teams.apply(lambda row: team_members(row, lookup), axis=1)
    lookup.audit(names.explode()).pipe(
        config.save_csv, config.RESULTS / "name_matches.csv", index=False
    )
    feature_shares(table).pipe(
        config.save_csv, config.RESULTS / "feature_shares.csv", index=False
    )
    v0_table = build_features(teams, stats, v0=True)
    form_fix_changes(table, v0_table).pipe(
        config.save_csv, config.RESULTS / "form_fix_changes.csv", index=False
    )
    print(
        f"{len(raw)} scraped, {len(teams)} clean, "
        f"{len(sample)} in the modelling sample"
    )


if __name__ == "__main__":
    main()
