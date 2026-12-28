"""Tests for slot and record parsing."""

import math

import pandas as pd
import pytest

from vgcwin.teams import (
    parse_record,
    parse_slot,
    records_frame,
    slot_is_invalid,
    slot_parts,
)


def test_parse_slot_reads_list():
    """A well-formed cell parses to its four parts."""
    cell = "['Pelipper', 'Sitrus Berry', 'Drizzle', ['Protect']]"
    assert parse_slot(cell) == [
        "Pelipper",
        "Sitrus Berry",
        "Drizzle",
        ["Protect"],
    ]
    assert slot_parts(cell)[3] == ["Protect"]


@pytest.mark.parametrize("cell", [None, float("nan"), "not a list", "[]", "3"])
def test_parse_slot_rejects_bad_cells(cell):
    """Empty, malformed and non-list cells give None."""
    assert parse_slot(cell) is None


@pytest.mark.parametrize(
    ("cell", "invalid"),
    [
        ("['Pelipper', 'Sitrus Berry', 'Drizzle', ['Protect']]", False),
        ("['Kommo-o', 'Leftovers', 'Soundproof', ['Protect']]", False),
        ("['Farfetch\u2019d', 'Leek', 'Scrappy', ['Protect']]", True),
        ("['Pelipper', 'Ability: Drizzle', 'x', []]", True),
        ("['Pelipper', 'Tera Type: Water', 'x', []]", True),
        ("broken", True),
    ],
)
def test_slot_is_invalid(cell, invalid):
    """Symbols in names and unsplit labels mark a slot invalid."""
    assert slot_is_invalid(cell) is invalid


def test_parse_record_counts_and_drop():
    """Wins, losses, ties and the drop flag are read from the string."""
    record = parse_record("6 - 2 - 1drop")
    assert (record.wins, record.losses, record.ties) == (6, 2, 1)
    assert record.dropped
    assert record.games == 9
    assert record.win_rate == pytest.approx(6 / 9)


def test_parse_record_zero_games():
    """A record with no games has an undefined win rate."""
    assert math.isnan(parse_record("0 - 0 - 0").win_rate)


def test_parse_record_rejects_garbage():
    """A string without three counts raises ValueError."""
    with pytest.raises(ValueError, match="cannot parse"):
        parse_record("9 - 1")


def test_records_frame_columns():
    """The record columns line up with the input index."""
    frame = records_frame(
        pd.Series(["9 - 1 - 0", "2 - 2 - 0drop"], index=[5, 7])
    )
    assert list(frame.index) == [5, 7]
    assert frame.loc[7, "dropped"]
    assert frame.loc[5, "win_rate_exact"] == pytest.approx(0.9)


def test_parse_slot_returns_a_copy():
    """Changing a parsed slot leaves later parses of the cell intact."""
    cell = "['Pelipper', 'Sitrus Berry', 'Drizzle', ['Protect']]"
    parse_slot(cell)[3].append("Hurricane")
    assert parse_slot(cell)[3] == ["Protect"]
