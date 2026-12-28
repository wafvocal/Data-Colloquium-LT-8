"""Tests for loading the scraped tournament files."""

import pandas as pd

from vgcwin.clean import load_tournaments
from vgcwin.config import SLOT_COLS


def test_load_tournaments_reads_missing_win_rate(tmp_path):
    """A player with no games ('N/A') loads with a NaN win rate."""
    frame = pd.DataFrame(
        {
            "Place": [1, 2],
            "Name": ["a", "b"],
            "Points": [3, 0],
            "Record": ["1 - 0 - 0", "0 - 0 - 0"],
            "Win Rate": ["100%", "N/A"],
            **{col: ["[]", "[]"] for col in SLOT_COLS},
        }
    )
    frame.to_csv(tmp_path / "event.csv", index=False)
    sources = {"tournaments": [{"slug": "event"}]}
    teams = load_tournaments(tmp_path, sources)
    assert teams.loc[0, "Win Rate"] == 1.0
    assert pd.isna(teams.loc[1, "Win Rate"])
    assert (teams["tournament"] == "event").all()
