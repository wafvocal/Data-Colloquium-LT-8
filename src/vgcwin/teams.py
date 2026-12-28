"""Parse team-sheet cells and match records from the scraped standings.

Each of the six ``Pokemon i`` columns in a scraped file holds the text
form of a Python list, ``[name, item, ability, [move, ...]]``. Records
are strings such as ``"7 - 2 - 0"`` or ``"2 - 2 - 0drop"``, giving
wins, losses and ties, with ``drop`` marking a player who left the
event before it ended.
"""

import ast
import copy
import re
from dataclasses import dataclass
from functools import cache

import pandas as pd

from vgcwin.config import SLOT_COLS

# Any character other than a letter, a hyphen or white space.
_BAD_NAME = re.compile(r"[^a-zA-Z\-\s]")


@cache
def _literal(text):
    """Parse and cache the text of one cell; ``None`` if malformed."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return None


def parse_slot(cell):
    """Turn one team-slot cell into a list.

    Parsed cells are cached, since the same team sheet is read by
    several feature builders, and each call returns a fresh copy.

    Parameters
    ----------
    cell : str or float
        The text of a list ``[name, item, ability, moves]``, or NaN.

    Returns
    -------
    list or None
        The parsed list, or ``None`` when the cell is empty, cannot be
        parsed, or does not hold a list.
    """
    if not isinstance(cell, str):
        return None
    value = _literal(cell)
    # Copy, so callers cannot change the cached parse.
    return copy.deepcopy(value) if isinstance(value, list) and value else None


def slot_is_invalid(cell):
    """Flag a team-slot cell that the v0 cleaning step removed.

    A slot is invalid when it cannot be parsed, when the Pokemon name
    holds a character other than a letter, hyphen or space, or when
    the text still holds an unsplit ``Tera Type:`` or ``Ability:``
    label, which marks a team sheet the scraper failed to split.

    Parameters
    ----------
    cell : str or float
        One ``Pokemon i`` cell.

    Returns
    -------
    bool
        ``True`` when the slot should cause its team to be dropped.
    """
    slot = parse_slot(cell)
    if slot is None:
        return True
    if _BAD_NAME.search(str(slot[0])):
        return True
    text = " ".join(map(str, slot))
    return "Tera Type:" in text or "Ability:" in text


def slot_parts(cell):
    """Split a slot into name, item, ability and moves.

    Parameters
    ----------
    cell : str or float
        One ``Pokemon i`` cell.

    Returns
    -------
    tuple of (str, str, str, list) or None
        The four parts, or ``None`` when the slot has fewer than four.
    """
    slot = parse_slot(cell)
    if slot is None or len(slot) < 4:
        return None
    name, item, ability, moves = slot[:4]
    return name, item, ability, list(moves)


def team_values(row, index):
    """Collect one field from all six slots of a team.

    Parameters
    ----------
    row : pandas.Series
        One team, holding the six ``Pokemon i`` columns.
    index : int
        Position in the slot list: 0 name, 1 item, 2 ability, 3 moves.

    Returns
    -------
    list
        One value per slot, ``None`` where the slot is missing or too
        short.
    """
    values = []
    for col in SLOT_COLS:
        slot = parse_slot(row[col])
        values.append(slot[index] if slot and len(slot) > index else None)
    return values


def team_moves(row):
    """List every move on a team, with repeats across slots.

    Parameters
    ----------
    row : pandas.Series
        One team.

    Returns
    -------
    list of str
        The moves of all slots in order.
    """
    moves = []
    for slot_moves in team_values(row, 3):
        if isinstance(slot_moves, list):
            moves.extend(slot_moves)
    return moves


@dataclass(frozen=True)
class Record:
    """A player's match record at one event.

    Attributes
    ----------
    wins, losses, ties : int
        Match counts.
    dropped : bool
        Whether the player left the event before it ended.
    """

    wins: int
    losses: int
    ties: int
    dropped: bool

    @property
    def games(self):
        """int: Matches played, ties included."""
        return self.wins + self.losses + self.ties

    @property
    def win_rate(self):
        """float: Wins over matches played, or NaN with no matches."""
        return self.wins / self.games if self.games else float("nan")


def parse_record(text):
    """Parse a record string such as ``"6 - 2 - 0drop"``.

    Parameters
    ----------
    text : str
        Wins, losses and ties separated by hyphens, optionally
        followed by ``drop``.

    Returns
    -------
    Record
        The parsed record.

    Raises
    ------
    ValueError
        If the string does not hold three counts.
    """
    counts = [int(n) for n in re.findall(r"\d+", str(text))]
    if len(counts) != 3:
        raise ValueError(f"cannot parse record {text!r}")
    return Record(*counts, dropped="drop" in str(text).lower())


def records_frame(records):
    """Parse a column of record strings into numeric columns.

    Parameters
    ----------
    records : pandas.Series
        Record strings.

    Returns
    -------
    pandas.DataFrame
        Columns ``wins``, ``losses``, ``ties``, ``games``, ``dropped``
        and ``win_rate_exact``, on the same index.
    """
    parsed = records.map(parse_record)
    return pd.DataFrame(
        {
            "wins": parsed.map(lambda r: r.wins),
            "losses": parsed.map(lambda r: r.losses),
            "ties": parsed.map(lambda r: r.ties),
            "games": parsed.map(lambda r: r.games),
            "dropped": parsed.map(lambda r: r.dropped),
            "win_rate_exact": parsed.map(lambda r: r.win_rate),
        },
        index=records.index,
    )
