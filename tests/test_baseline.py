"""Check the package against the archived v0 baseline dataset.

The v0 notebooks wrote ``Final_Tournament_Dataset.csv``; rebuilding the
features from the raw files must give the same values in every row.
"""

import numpy as np
import pandas as pd
import pytest

from vgcwin.clean import clean_teams, load_tournaments
from vgcwin.config import ROOT
from vgcwin.dataset import build_features
from vgcwin.stats import load_stats

ARCHIVE = ROOT / "archive" / "v0-baseline" / "Final Data"
RENAME = {
    "AVG HP": "team_avg_hp",
    "AVG ATK": "team_avg_attack",
    "AVG DEF": "team_avg_defense",
    "AVG SPATK": "team_avg_sp_attack",
    "AVG SPDEF": "team_avg_sp_defense",
    "AVG SPD": "team_avg_speed",
    "AVG TOTAL": "team_avg_base_stat_total",
}


def v0_name(column, new_columns):
    """Map a v0 column name to its name in the rebuilt table."""
    if column in RENAME:
        return RENAME[column]
    if column.endswith("team"):
        stem = column.removesuffix("team").strip(" _").replace(" ", "_")
        return f"archetype_{stem}"
    if column.startswith("has_"):
        stem = column.removeprefix("has_").replace("-", "_")
        move = f"move_{stem}"
        return move if move in new_columns else f"ability_{stem}"
    return column


@pytest.fixture(scope="module")
def rebuilt():
    """Feature table rebuilt from data/raw."""
    teams = clean_teams(load_tournaments())
    return build_features(teams, load_stats(), v0=True)


@pytest.mark.skipif(not ARCHIVE.exists(), reason="v0 archive not present")
def test_matches_v0_final_dataset(rebuilt):
    """Every v0 feature column is reproduced exactly."""
    v0 = pd.read_csv(ARCHIVE / "Final_Tournament_Dataset.csv")
    assert len(v0) == len(rebuilt)
    assert (v0["Win Rate"].to_numpy() == rebuilt["Win Rate"].to_numpy()).all()
    for column in v0.columns[3:]:
        new = v0_name(column, rebuilt.columns)
        assert np.allclose(
            v0[column].astype(float), rebuilt[new].astype(float)
        ), column
