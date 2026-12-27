"""Shared fixtures: a small team table and a small stat table."""

import pandas as pd
import pytest

from vgcwin.config import SLOT_COLS
from vgcwin.teams import records_frame


def slot(name, item, ability, moves):
    """Write one team slot the way the scraper stored it."""
    return str([name, item, ability, moves])


@pytest.fixture
def stats():
    """Five Pokemon forms with types and base stats."""
    return pd.DataFrame(
        {
            "name": ["Charizard", "Pelipper", "Rotom-Wash", "Gengar", "Mew"],
            "type_1": ["Fire", "Water", "Electric", "Ghost", "Psychic"],
            "type_2": ["Flying", "Flying", "Water", "Poison", None],
            "hp": [78, 60, 50, 60, 100],
            "attack": [84, 50, 65, 65, 100],
            "defense": [78, 100, 107, 60, 100],
            "sp_attack": [109, 95, 105, 130, 100],
            "sp_defense": [85, 70, 107, 75, 100],
            "speed": [100, 65, 86, 110, 100],
            "base_stat_total": [534, 440, 520, 500, 600],
        }
    )


@pytest.fixture
def teams():
    """Three teams: sun, rain with Trick Room, and Mega Gengar."""
    rows = [
        [
            slot("Charizard", "Charizardite Y", "Blaze", ["Heat Wave"]),
            slot("Pelipper", "Focus Sash", "Drizzle", ["Tailwind"]),
        ],
        [
            slot("Pelipper", "Sitrus Berry", "Drizzle", ["Protect"]),
            slot("Mew", "Leftovers", "Synchronize", ["Trick Room"]),
        ],
        [
            slot("Gengar", "Gengarite", "Cursed Body", ["Perish Song"]),
            slot("Mew", "Leftovers", "Synchronize", ["Protect"]),
        ],
    ]
    frame = pd.DataFrame(
        {col: [row[i % 2] for row in rows] for i, col in enumerate(SLOT_COLS)}
    )
    frame.insert(0, "Record", ["9 - 1 - 0", "4 - 4 - 0", "2 - 2 - 0drop"])
    frame.insert(0, "Win Rate", [0.9, 0.5, 0.5])
    frame.insert(0, "Points", [27, 12, 6])
    frame.insert(0, "Name", ["a", "b", "c"])
    frame.insert(0, "Place", [1.0, 2.0, 3.0])
    frame.insert(0, "tournament", "test")
    return pd.concat([frame, records_frame(frame["Record"])], axis=1)
