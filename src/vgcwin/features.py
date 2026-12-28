"""Move, ability and archetype indicator features for each team."""

from collections import Counter

import pandas as pd

from vgcwin.config import SLOT_COLS
from vgcwin.teams import slot_parts, team_moves, team_values

# Mega Stones and Primal Orbs whose form gains an archetype ability.
MEGA_ABILITIES = {
    "Charizardite Y": "Drought",
    "Tyranitarite": "Sand Stream",
    "Blue Orb": "Primordial Sea",
    "Red Orb": "Desolate Land",
    "Gengarite": "Shadow Tag",
    "Abomasite": "Snow Warning",
    "Pinsirite": "Aerilate",
    "Froslassite": "Snow Warning",
}

# A team belongs to an archetype when any member has one of the
# listed abilities or moves; a team can belong to several.
ARCHETYPES = {
    "sun": {
        "abilities": ["Drought", "Orichalcum Pulse", "Desolate Land"],
        "moves": ["Sunny Day"],
    },
    "rain": {
        "abilities": ["Drizzle", "Primordial Sea"],
        "moves": ["Rain Dance"],
    },
    "sand": {
        "abilities": ["Sand Stream", "Sand Spit"],
        "moves": ["Sandstorm"],
    },
    "snow": {
        "abilities": ["Snow Warning"],
        "moves": ["Snowscape", "Chilly Reception"],
    },
    "trick_room": {"abilities": [], "moves": ["Trick Room"]},
    "tailwind": {"abilities": [], "moves": ["Tailwind"]},
    "perish_trap": {"abilities": ["Shadow Tag"], "moves": ["Perish Song"]},
}


def feature_name(text):
    """Turn a move or ability name into a column suffix.

    Parameters
    ----------
    text : str
        Move or ability name.

    Returns
    -------
    str
        Lower case with spaces and hyphens as underscores and full
        stops and apostrophes removed.
    """
    return (
        str(text)
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace(".", "")
        .replace("'", "")
    )


def top_moves(teams, k):
    """Find the ``k`` moves used most often across all team slots.

    Parameters
    ----------
    teams : pandas.DataFrame
        Clean teams.
    k : int
        Number of moves to keep.

    Returns
    -------
    list of str
        Moves in decreasing order of use; ties keep the order in
        which the moves first appear.
    """
    counts = Counter()
    for _, row in teams.iterrows():
        counts.update(team_moves(row))
    return [move for move, _ in counts.most_common(k)]


def top_abilities(teams, k):
    """Find the ``k`` abilities held by the most team members.

    Parameters
    ----------
    teams : pandas.DataFrame
        Clean teams.
    k : int
        Number of abilities to keep.

    Returns
    -------
    list of str
        Abilities in decreasing order of use.
    """
    abilities = teams.apply(lambda row: team_values(row, 2), axis=1)
    return abilities.explode().value_counts().head(k).index.tolist()


def move_features(teams, moves):
    """Flag whether each team carries each listed move.

    Parameters
    ----------
    teams : pandas.DataFrame
        Clean teams.
    moves : list of str
        Moves to flag, usually from :func:`top_moves`.

    Returns
    -------
    pandas.DataFrame
        One 0/1 column ``move_<name>`` per move.
    """
    sets = teams.apply(lambda row: set(team_moves(row)), axis=1)
    return pd.DataFrame(
        {
            f"move_{feature_name(m)}": sets.map(lambda s, m=m: int(m in s))
            for m in moves
        },
        index=teams.index,
    )


def ability_features(teams, abilities):
    """Flag whether any team member has each listed ability.

    Parameters
    ----------
    teams : pandas.DataFrame
        Clean teams.
    abilities : list of str
        Abilities to flag, usually from :func:`top_abilities`.

    Returns
    -------
    pandas.DataFrame
        One 0/1 column ``ability_<name>`` per ability.
    """
    sets = teams.apply(lambda row: set(team_values(row, 2)), axis=1)
    return pd.DataFrame(
        {
            f"ability_{feature_name(a)}": sets.map(lambda s, a=a: int(a in s))
            for a in abilities
        },
        index=teams.index,
    )


# The same gains keyed by the form name a sheet may use instead.
FORM_ABILITIES = {
    "Mega Charizard Y": "Drought",
    "Mega Tyranitar": "Sand Stream",
    "Primal Kyogre": "Primordial Sea",
    "Primal Groudon": "Desolate Land",
    "Mega Gengar": "Shadow Tag",
    "Mega Abomasnow": "Snow Warning",
    "Mega Pinsir": "Aerilate",
    "Mega Froslass": "Snow Warning",
}
_STONES = {stone.lower(): gained for stone, gained in MEGA_ABILITIES.items()}


def _team_abilities_with_megas(row, v0=False):
    """List a team's abilities plus those its Mega forms gain.

    The v0 rule matched any Mega whose name contained the stone's
    species, so Mega Charizard X gained Charizard Y's Drought, and it
    compared item names case by case; ``v0=True`` keeps that rule.
    """
    abilities = []
    for col in SLOT_COLS:
        parts = slot_parts(row[col])
        if parts is None:
            continue
        name, item, ability, _ = parts
        abilities.append(ability)
        if not v0:
            held = str(item).strip().lower()
            gained = _STONES.get(held) or FORM_ABILITIES.get(str(name).strip())
            if gained:
                abilities.append(gained)
            continue
        if item in MEGA_ABILITIES:
            abilities.append(MEGA_ABILITIES[item])
        for stone, gained in MEGA_ABILITIES.items():
            base = stone.replace("ite", "").replace(" Y", "").replace(" X", "")
            if base in name and ("Mega" in name or "Primal" in name):
                abilities.append(gained)
    return abilities


def archetype_features(teams, v0=False):
    """Flag the seven team archetypes of the v0 baseline.

    Parameters
    ----------
    teams : pandas.DataFrame
        Clean teams.
    v0 : bool, optional
        Use the v0 rule for abilities gained by Mega forms.

    Returns
    -------
    pandas.DataFrame
        One 0/1 column ``archetype_<name>`` per archetype.
    """
    rows = []
    for _, row in teams.iterrows():
        abilities = set(_team_abilities_with_megas(row, v0=v0))
        moves = set(team_moves(row))
        rows.append(
            {
                f"archetype_{name}": int(
                    bool(abilities & set(rule["abilities"]))
                    or bool(moves & set(rule["moves"]))
                )
                for name, rule in ARCHETYPES.items()
            }
        )
    return pd.DataFrame(rows, index=teams.index)
