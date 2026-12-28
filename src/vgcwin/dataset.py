"""Assemble the team feature table and the modelling sample."""

import pandas as pd

from vgcwin import features
from vgcwin.config import (
    MIN_GAMES,
    TOP_ABILITIES,
    TOP_MOVES,
    WIN_THRESHOLD,
)
from vgcwin.stats import StatLookup
from vgcwin.teams import team_values
from vgcwin.typechart import defensive_scores, effectiveness_matrix

ID_COLS = [
    "tournament",
    "Place",
    "Name",
    "Points",
    "Record",
    "Win Rate",
    "wins",
    "losses",
    "ties",
    "games",
    "dropped",
    "win_rate_exact",
]
FEATURE_PREFIXES = (
    "team_avg_",
    "move_",
    "ability_",
    "archetype_",
)
FEATURE_SUFFIX = "_type_matchup_score"
# Archetype flags set by one move only, which copy that move's flag.
DUPLICATE_FLAGS = ("archetype_tailwind", "archetype_trick_room")


def team_members(row, lookup):
    """Battle-form names of a team's six members.

    Parameters
    ----------
    row : pandas.Series
        One team.
    lookup : vgcwin.stats.StatLookup
        Resolves Mega and Primal forms from held items.

    Returns
    -------
    list
        One name per slot, ``None`` where the slot is empty.
    """
    return [
        lookup.resolve(name, item)
        for name, item in zip(
            team_values(row, 0), team_values(row, 1), strict=True
        )
    ]


def stat_features(teams, lookup):
    """Average base stats of each team.

    Parameters
    ----------
    teams : pandas.DataFrame
        Clean teams.
    lookup : vgcwin.stats.StatLookup
        Base stat lookup.

    Returns
    -------
    pandas.DataFrame
        The ``team_avg_<stat>`` columns.
    """
    names = teams.apply(lambda row: team_members(row, lookup), axis=1)
    return pd.DataFrame(
        names.map(lookup.team_average).tolist(), index=teams.index
    )


def matchup_features(teams, lookup):
    """Defensive matchup score of each team against each type.

    Parameters
    ----------
    teams : pandas.DataFrame
        Clean teams.
    lookup : vgcwin.stats.StatLookup
        Supplies each member's types.

    Returns
    -------
    pandas.DataFrame
        The 18 ``<type>_type_matchup_score`` columns.
    """
    matrix = effectiveness_matrix()
    rows = []
    for _, row in teams.iterrows():
        types = [
            lookup.types(name) if name is not None else ("Unknown", None)
            for name in team_members(row, lookup)
        ]
        rows.append(defensive_scores(types, matrix))
    return pd.DataFrame(rows, index=teams.index)


def build_features(teams, stats, v0=False):
    """Build the full feature table from clean teams.

    Parameters
    ----------
    teams : pandas.DataFrame
        Output of :func:`vgcwin.clean.clean_teams`.
    stats : pandas.DataFrame
        Output of :func:`vgcwin.stats.load_stats`.
    v0 : bool, optional
        Reproduce the v0 baseline's name lookups, which give regional,
        Rotom and some Mega forms the types and stats of the base
        species.

    Returns
    -------
    pandas.DataFrame
        The identifier columns in ``ID_COLS`` followed by 7 stat
        averages, 40 move flags, 15 ability flags, 7 archetype flags
        and 18 matchup scores.
    """
    lookup = StatLookup(stats, v0=v0)
    moves = features.top_moves(teams, TOP_MOVES)
    abilities = features.top_abilities(teams, TOP_ABILITIES)
    return pd.concat(
        [
            teams[ID_COLS],
            stat_features(teams, lookup),
            features.move_features(teams, moves),
            features.ability_features(teams, abilities),
            features.archetype_features(teams, v0=v0),
            matchup_features(teams, lookup),
        ],
        axis=1,
    )


def feature_columns(table, drop_total=True):
    """List the model input columns of a feature table.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :func:`build_features`.
    drop_total : bool, optional
        Leave out ``team_avg_base_stat_total``, which is the sum of the
        six stat averages and so adds no information, as the v0 final
        model did, and the Tailwind and Trick Room archetype flags,
        which equal the Tailwind and Trick Room move flags.

    Returns
    -------
    list of str
        Feature column names in table order.
    """
    cols = [
        c
        for c in table.columns
        if c.startswith(FEATURE_PREFIXES) or c.endswith(FEATURE_SUFFIX)
    ]
    if drop_total:
        drop = {"team_avg_base_stat_total", *DUPLICATE_FLAGS}
        cols = [c for c in cols if c not in drop]
    return cols


def in_sample(table, min_games=MIN_GAMES):
    """Mark entries that finished the event with enough games.

    Parameters
    ----------
    table : pandas.DataFrame
        Clean teams or the feature table, with ``dropped`` and
        ``games`` columns.
    min_games : int, optional
        Fewest games an entry must have played.

    Returns
    -------
    pandas.Series of bool
        ``True`` for entries in the modelling sample.
    """
    return ~table["dropped"].astype(bool) & (table["games"] >= min_games)


def modelling_sample(table, min_games=MIN_GAMES):
    """Keep entries that finished the event with enough games.

    Each entry is judged on its own record. The v0 baseline joined
    records back on player name, which matched players who share a
    name across events to the wrong record.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :func:`build_features`.
    min_games : int, optional
        Fewest games an entry must have played.

    Returns
    -------
    pandas.DataFrame
        Entries that did not drop and played at least ``min_games``.
    """
    return table.loc[in_sample(table, min_games)].reset_index(drop=True)


def target(table, threshold=WIN_THRESHOLD):
    """Binary target: whether a team's win rate reaches the threshold.

    Parameters
    ----------
    table : pandas.DataFrame
        Feature table or modelling sample.
    threshold : float, optional
        Win rate at or above which a team counts as winning.

    Returns
    -------
    pandas.Series of int
        1 for winning teams, 0 otherwise.
    """
    return (table["win_rate_exact"] >= threshold).astype(int)


def feature_label(column):
    """Readable label of a feature column for tables and figures.

    Parameters
    ----------
    column : str
        Feature column name, such as ``move_aqua_jet``.

    Returns
    -------
    str
        For example ``Aqua Jet (move)``, ``Psychic matchup score`` or
        ``Mean attack``.
    """
    words = {"sp": "Sp.", "o": "O", "hp": "HP"}
    if column.endswith(FEATURE_SUFFIX):
        return f"{column.removesuffix(FEATURE_SUFFIX).title()} matchup score"
    if column.startswith("team_avg_"):
        stat = column.removeprefix("team_avg_").replace("_", " ")
        stat = " ".join(words.get(w, w) for w in stat.split())
        return f"Mean {stat}"
    for prefix in ("move_", "ability_", "archetype_"):
        if column.startswith(prefix):
            stem = column.removeprefix(prefix).split("_")
            name = " ".join(words.get(w, w.title()) for w in stem)
            if prefix == "move_" and name == "Will O Wisp":
                name = "Will-O-Wisp"
            return f"{name} ({prefix.rstrip('_')})"
    return column
