"""Tests for the type chart and defensive matchup scores."""

from vgcwin.typechart import (
    TYPES,
    defensive_scores,
    effectiveness_matrix,
    multiplier,
)


def test_matrix_shape_and_known_cells():
    """The chart is 18 by 18 with the standard immunities."""
    matrix = effectiveness_matrix()
    assert matrix.shape == (18, 18)
    assert matrix.loc["Ground", "Flying"] == 0.0
    assert matrix.loc["Fire", "Grass"] == 2.0
    assert matrix.loc["Water", "Water"] == 0.5


def test_dual_type_multiplier():
    """Dual types multiply: Ice on Dragon/Flying is four times."""
    matrix = effectiveness_matrix()
    assert multiplier("Ice", "Dragon", "Flying", matrix) == 4.0
    assert multiplier("Fire", "Grass", "Poison", matrix) == 2.0
    assert multiplier("Fire", "Grass", None, matrix) == 2.0
    assert multiplier("Fire", "Grass", "None", matrix) == 2.0


def test_defensive_scores_count_resists_and_weaknesses():
    """A resistance adds one point and a weakness takes one away."""
    matrix = effectiveness_matrix()
    scores = defensive_scores([("Water", None), ("Fire", "Flying")], matrix)
    assert len(scores) == len(TYPES)
    # Water resists Fire; Fire/Flying resists Fire too.
    assert scores["fire_type_matchup_score"] == 2
    # Electric hits both Water and Flying.
    assert scores["electric_type_matchup_score"] == -2
    # Ground: neutral on Water, Fire/Flying is immune.
    assert scores["ground_type_matchup_score"] == 1


def test_unknown_members_are_skipped():
    """A member with an unknown type adds nothing."""
    matrix = effectiveness_matrix()
    scores = defensive_scores([("Unknown", "None")], matrix)
    assert set(scores.values()) == {0}
