"""Paths, column names and analysis constants for the package."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
TOURNAMENT_DIR = RAW / "tournaments"
STATS_FILE = RAW / "pokemon_stat_data.csv"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SOURCES_FILE = DATA / "sources.yaml"

TEAMS_FILE = INTERIM / "teams.csv"
FEATURES_FILE = PROCESSED / "features.csv"

SLOT_COLS = [f"Pokemon {i}" for i in range(1, 7)]
STAT_COLS = [
    "hp",
    "attack",
    "defense",
    "sp_attack",
    "sp_defense",
    "speed",
    "base_stat_total",
]

# Feature counts kept from the v0 baseline.
TOP_MOVES = 40
TOP_ABILITIES = 15
FUZZY_MIN_SCORE = 85

# Modelling sample and target, as set in the v0 baseline: players who
# finished the event with at least eight games, and a team counts as
# winning when its win rate is at least 0.57.
MIN_GAMES = 8
WIN_THRESHOLD = 0.57

# The large event supplies most teams; nine rounds was its day-one
# Swiss length, so its nine-game teams form the cleanest subgroup.
MAIN_EVENT = "grand-champions-festival"
NINE_ROUNDS = 9

# Repeated random splits for model evaluation.
TEST_SIZE = 0.2
N_SPLITS = 20
SEED = 2026


def load_sources(path=SOURCES_FILE):
    """Read the tournament list from ``data/sources.yaml``.

    Parameters
    ----------
    path : pathlib.Path, optional
        Location of the YAML file.

    Returns
    -------
    dict
        The parsed file, with keys ``base_url``, ``tournaments`` and
        ``pokemon_stats``.
    """
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def save_csv(frame, path, **kwargs):
    """Write a table with LF line endings and fixed float precision.

    Fixed endings and ten significant digits keep reruns on any
    operating system or pandas version byte for byte identical.

    Parameters
    ----------
    frame : pandas.DataFrame
        Table to write.
    path : pathlib.Path
        Destination file.
    **kwargs
        Passed on to :meth:`pandas.DataFrame.to_csv`.
    """
    frame.to_csv(path, lineterminator="\n", float_format="%.10g", **kwargs)
