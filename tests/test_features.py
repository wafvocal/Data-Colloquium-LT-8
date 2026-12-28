"""Tests for stat lookups, indicator features and the dataset."""

import pandas as pd
import pytest

from vgcwin import features
from vgcwin.dataset import (
    build_features,
    feature_columns,
    modelling_sample,
    target,
)
from vgcwin.stats import (
    StatLookup,
    base_species,
    form_name,
    normalise_name,
)


def test_name_helpers():
    """Form prefixes and punctuation are removed for lookups."""
    assert base_species("Mega Charizard (Y)") == "charizard"
    assert normalise_name("Nidoran\u2640") == "nidoran f"
    assert normalise_name("Rotom-Wash") == "rotom wash"


@pytest.mark.parametrize(
    ("sheet", "table"),
    [
        ("Wash Rotom", "Rotom-Wash"),
        ("Galarian Slowbro", "Slowbro-Galar"),
        ("Alolan Ninetales", "Ninetales-Alola"),
        ("Paldean Tauros", "Tauros-Paldea-Combat-Breed"),
        ("Paldean Tauros Aqua Breed", "Tauros-Paldea-Aqua-Breed"),
        ("Mega Charizard X", "Charizard-Mega-X"),
        ("Mega Gengar", "Gengar-Mega"),
        ("Eternal Flower Floette", "Floette-Eternal"),
        ("Pelipper", "Pelipper"),
    ],
)
def test_form_name(sheet, table):
    """Team-sheet form names are rewritten in the stat table style."""
    assert form_name(sheet) == table


def test_stat_lookup_exact_and_fuzzy(stats):
    """Exact names match at 100; near names pass the fuzzy threshold."""
    lookup = StatLookup(stats)
    assert lookup.match("Pelipper")[2] == "exact"
    assert lookup.match("Wash Rotom")[2] == "exact"
    assert lookup.match("Charizrd")[2] == "fuzzy"
    assert lookup.match("Zzzzzz")[2] == "unmatched"
    assert lookup.types("Zzzzzz") == ("Unknown", "None")


def test_form_types_differ_from_v0(stats):
    """Forms take their own types; the v0 lookup gave base types."""
    assert StatLookup(stats).types("Wash Rotom") == ("Electric", "Water")
    v0 = StatLookup(stats, v0=True)
    assert v0.types("Mega Charizard") == ("Fire", "Flying")


def test_team_average(stats):
    """Team averages ignore missing and unmatched members."""
    lookup = StatLookup(stats)
    average = lookup.team_average(["Charizard", "Pelipper", None, "Zzzzzz"])
    assert average["team_avg_hp"] == pytest.approx(69.0)
    empty = lookup.team_average([None])
    assert pd.isna(empty["team_avg_speed"])


def test_top_moves_and_abilities(teams):
    """Counts run over every slot; ties keep first appearance."""
    assert features.top_moves(teams, 2) == ["Protect", "Heat Wave"]
    abilities = features.top_abilities(teams, 2)
    assert set(abilities) == {"Drizzle", "Synchronize"}


def test_archetypes(teams):
    """Mega Stones and moves set the archetype flags."""
    flags = features.archetype_features(teams)
    assert flags.loc[0, "archetype_sun"] == 1
    assert flags.loc[0, "archetype_rain"] == 1
    assert flags.loc[0, "archetype_tailwind"] == 1
    assert flags.loc[1, "archetype_trick_room"] == 1
    assert flags.loc[2, "archetype_perish_trap"] == 1
    assert flags.loc[2, "archetype_sun"] == 0


def test_build_features_and_sample(teams, stats):
    """The table has one row per team and the sample drops entries."""
    table = build_features(teams, stats)
    assert len(table) == len(teams)
    cols = feature_columns(table)
    assert "team_avg_base_stat_total" not in cols
    assert "fire_type_matchup_score" in cols
    sample = modelling_sample(table, min_games=8)
    # Team 2 dropped out; teams 0 and 1 played ten and eight games.
    assert list(sample["Name"]) == ["a", "b"]
    assert list(target(sample, threshold=0.57)) == [1, 0]


def test_resolve_mega_and_primal_forms():
    """A held Mega Stone or Primal Orb gives the battle form."""
    stats = pd.DataFrame(
        {
            "name": [
                "Charizard",
                "Charizard-Mega-X",
                "Charizard-Mega-Y",
                "Kyogre",
                "Kyogre-Primal",
                "Pelipper",
            ],
            "type_1": ["Fire", "Fire", "Fire", "Water", "Water", "Water"],
            "type_2": ["Flying", "Dragon", "Flying", None, None, "Flying"],
            **{
                c: [1] * 6
                for c in [
                    "hp",
                    "attack",
                    "defense",
                    "sp_attack",
                    "sp_defense",
                    "speed",
                    "base_stat_total",
                ]
            },
        }
    )
    lookup = StatLookup(stats)
    assert lookup.resolve("Charizard", "charizardite x") == "Charizard-Mega-X"
    assert lookup.resolve("Mega Charizard Y", "Charizardite Y") == (
        "Charizard-Mega-Y"
    )
    assert lookup.resolve("Kyogre", "Blue Orb") == "Kyogre-Primal"
    assert lookup.resolve("Pelipper", "White Herb") == "Pelipper"
    assert lookup.resolve("Pelipper", "Eviolite") == "Pelipper"
    assert StatLookup(stats, v0=True).resolve(
        "Charizard", "Charizardite X"
    ) == ("Charizard")


def test_mega_charizard_x_is_not_sun(teams):
    """Only the Y stone gives Drought; v0 also gave it to Mega X."""
    row = teams.iloc[[0]].copy()
    row["Pokemon 1"] = str(
        ["Mega Charizard X", "Charizardite X", "Tough Claws", []]
    )
    row["Pokemon 2"] = str(["Pelipper", "Leftovers", "Keen Eye", []])
    for col in [f"Pokemon {i}" for i in range(3, 7)]:
        row[col] = row["Pokemon 2"]
    assert features.archetype_features(row).iloc[0]["archetype_sun"] == 0
    old = features.archetype_features(row, v0=True)
    assert old.iloc[0]["archetype_sun"] == 1
