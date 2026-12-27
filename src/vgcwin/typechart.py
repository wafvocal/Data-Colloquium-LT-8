"""Type effectiveness and team defensive matchup scores."""

import pandas as pd

TYPES = [
    "Normal",
    "Fire",
    "Water",
    "Electric",
    "Grass",
    "Ice",
    "Fighting",
    "Poison",
    "Ground",
    "Flying",
    "Psychic",
    "Bug",
    "Rock",
    "Ghost",
    "Dragon",
    "Dark",
    "Steel",
    "Fairy",
]

# Non-neutral multipliers of the generation 6+ chart, attacker first.
_CHART = {
    "Normal": {"Rock": 0.5, "Ghost": 0.0, "Steel": 0.5},
    "Fire": {
        "Fire": 0.5,
        "Water": 0.5,
        "Grass": 2.0,
        "Ice": 2.0,
        "Bug": 2.0,
        "Rock": 0.5,
        "Dragon": 0.5,
        "Steel": 2.0,
    },
    "Water": {
        "Fire": 2.0,
        "Water": 0.5,
        "Grass": 0.5,
        "Ground": 2.0,
        "Rock": 2.0,
        "Dragon": 0.5,
    },
    "Electric": {
        "Water": 2.0,
        "Electric": 0.5,
        "Grass": 0.5,
        "Ground": 0.0,
        "Flying": 2.0,
        "Dragon": 0.5,
    },
    "Grass": {
        "Fire": 0.5,
        "Water": 2.0,
        "Grass": 0.5,
        "Poison": 0.5,
        "Ground": 2.0,
        "Flying": 0.5,
        "Bug": 0.5,
        "Rock": 2.0,
        "Dragon": 0.5,
        "Steel": 0.5,
    },
    "Ice": {
        "Fire": 0.5,
        "Water": 0.5,
        "Grass": 2.0,
        "Ice": 0.5,
        "Ground": 2.0,
        "Flying": 2.0,
        "Dragon": 2.0,
        "Steel": 0.5,
    },
    "Fighting": {
        "Normal": 2.0,
        "Ice": 2.0,
        "Poison": 0.5,
        "Flying": 0.5,
        "Psychic": 0.5,
        "Bug": 0.5,
        "Rock": 2.0,
        "Ghost": 0.0,
        "Dark": 2.0,
        "Steel": 2.0,
        "Fairy": 0.5,
    },
    "Poison": {
        "Grass": 2.0,
        "Poison": 0.5,
        "Ground": 0.5,
        "Rock": 0.5,
        "Ghost": 0.5,
        "Steel": 0.0,
        "Fairy": 2.0,
    },
    "Ground": {
        "Fire": 2.0,
        "Electric": 2.0,
        "Grass": 0.5,
        "Poison": 2.0,
        "Flying": 0.0,
        "Bug": 0.5,
        "Rock": 2.0,
        "Steel": 2.0,
    },
    "Flying": {
        "Electric": 0.5,
        "Grass": 2.0,
        "Fighting": 2.0,
        "Bug": 2.0,
        "Rock": 0.5,
        "Steel": 0.5,
    },
    "Psychic": {
        "Fighting": 2.0,
        "Poison": 2.0,
        "Psychic": 0.5,
        "Dark": 0.0,
        "Steel": 0.5,
    },
    "Bug": {
        "Fire": 0.5,
        "Grass": 2.0,
        "Fighting": 0.5,
        "Poison": 0.5,
        "Flying": 0.5,
        "Psychic": 2.0,
        "Ghost": 0.5,
        "Dark": 2.0,
        "Steel": 0.5,
        "Fairy": 0.5,
    },
    "Rock": {
        "Fire": 2.0,
        "Ice": 2.0,
        "Fighting": 0.5,
        "Ground": 0.5,
        "Flying": 2.0,
        "Bug": 2.0,
        "Steel": 0.5,
    },
    "Ghost": {"Normal": 0.0, "Psychic": 2.0, "Ghost": 2.0, "Dark": 0.5},
    "Dragon": {"Dragon": 2.0, "Steel": 0.5, "Fairy": 0.0},
    "Dark": {
        "Fighting": 0.5,
        "Psychic": 2.0,
        "Ghost": 2.0,
        "Dark": 0.5,
        "Fairy": 0.5,
    },
    "Steel": {
        "Fire": 0.5,
        "Water": 0.5,
        "Electric": 0.5,
        "Ice": 2.0,
        "Rock": 2.0,
        "Steel": 0.5,
        "Fairy": 2.0,
    },
    "Fairy": {
        "Fire": 0.5,
        "Fighting": 2.0,
        "Poison": 0.5,
        "Dragon": 2.0,
        "Dark": 2.0,
        "Steel": 0.5,
    },
}


def effectiveness_matrix():
    """Build the 18 by 18 type effectiveness table.

    Returns
    -------
    pandas.DataFrame
        Multipliers with attacking types as rows and defending types
        as columns: 0 immune, 0.5 resisted, 1 neutral, 2 effective.
    """
    matrix = pd.DataFrame(1.0, index=TYPES, columns=TYPES)
    for attacker, defenders in _CHART.items():
        for defender, multiplier in defenders.items():
            matrix.loc[attacker, defender] = multiplier
    return matrix


def multiplier(attacking, type_1, type_2, matrix):
    """Damage multiplier of one attacking type against a Pokemon.

    Parameters
    ----------
    attacking : str
        Attacking type.
    type_1 : str
        Primary type of the defender.
    type_2 : str or None
        Secondary type, or ``None``, NaN, ``"None"`` or ``"Unknown"``
        for a single-typed defender.
    matrix : pandas.DataFrame or dict
        Output of :func:`effectiveness_matrix`, or its ``to_dict()``
        form keyed by defender, then attacker.

    Returns
    -------
    float
        Product of the two single-type multipliers.
    """
    table = matrix.to_dict() if isinstance(matrix, pd.DataFrame) else matrix
    value = table[type_1][attacking]
    if isinstance(type_2, str) and type_2 not in ("None", "Unknown"):
        value *= table[type_2][attacking]
    return value


def defensive_scores(team_types, matrix):
    """Score how well a team stands up to each attacking type.

    Each team member adds one point when it resists or is immune to
    the attacking type and loses one point when it is weak to it, as
    in the v0 baseline. Members whose type is unknown are skipped.

    Parameters
    ----------
    team_types : list of tuple
        ``(type_1, type_2)`` for each team member.
    matrix : pandas.DataFrame
        Output of :func:`effectiveness_matrix`.

    Returns
    -------
    dict
        ``"<type>_type_matchup_score"`` for each of the 18 types, from
        -6 to 6.
    """
    known = [
        (t1, t2)
        for t1, t2 in team_types
        if isinstance(t1, str) and t1 != "Unknown"
    ]
    table = matrix.to_dict()
    scores = {}
    for attacking in TYPES:
        net = 0
        for t1, t2 in known:
            value = multiplier(attacking, t1, t2, table)
            net += int(value < 1) - int(value > 1)
        scores[f"{attacking.lower()}_type_matchup_score"] = net
    return scores
