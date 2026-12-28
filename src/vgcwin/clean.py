"""Load the scraped tournament files and drop malformed team sheets."""

import pandas as pd

from vgcwin.config import SLOT_COLS, TOURNAMENT_DIR, load_sources
from vgcwin.teams import records_frame, slot_is_invalid


def load_tournaments(directory=TOURNAMENT_DIR, sources=None):
    """Read and stack the raw standings of every tournament.

    Files are read in the order listed in ``data/sources.yaml``, which
    is the order the v0 baseline concatenated them in, so row
    positions match the archived datasets.

    Parameters
    ----------
    directory : pathlib.Path, optional
        Folder holding one ``<slug>.csv`` file per tournament.
    sources : dict, optional
        Parsed ``sources.yaml``; read from disk when omitted.

    Returns
    -------
    pandas.DataFrame
        All entries, with a ``tournament`` column holding the slug and
        ``Win Rate`` converted from a percentage string to a fraction.
    """
    sources = sources or load_sources()
    frames = []
    for event in sources["tournaments"]:
        frame = pd.read_csv(directory / f"{event['slug']}.csv")
        frame.insert(0, "tournament", event["slug"])
        frames.append(frame)
    teams = pd.concat(frames, ignore_index=True)
    # Players with no games carry "N/A", which becomes NaN.
    percent = teams["Win Rate"].astype(str).str.rstrip("%")
    teams["Win Rate"] = pd.to_numeric(percent, errors="coerce") / 100
    return teams


def invalid_mask(teams):
    """Mark teams with at least one malformed slot.

    Parameters
    ----------
    teams : pandas.DataFrame
        Stacked standings with the six ``Pokemon i`` columns.

    Returns
    -------
    pandas.Series of bool
        ``True`` for each team to drop.
    """
    return teams[SLOT_COLS].map(slot_is_invalid).any(axis=1)


def clean_teams(teams):
    """Drop malformed teams and add parsed record columns.

    Parameters
    ----------
    teams : pandas.DataFrame
        Output of :func:`load_tournaments`.

    Returns
    -------
    pandas.DataFrame
        Valid teams with a fresh index and the columns of
        :func:`vgcwin.teams.records_frame` appended.
    """
    kept = teams.loc[~invalid_mask(teams)].reset_index(drop=True)
    return pd.concat([kept, records_frame(kept["Record"])], axis=1)
