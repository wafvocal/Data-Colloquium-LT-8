"""Tests for the standings and team-list parsers on saved HTML."""

import pandas as pd

from vgcwin.scrape import parse_standings, parse_teamlist, scrape_tournament

STANDINGS = """
<table><tbody>
<tr><th>Place</th><th>Name</th></tr>
<tr><td>1</td><td><a href="/p/a">Ash</a></td><td></td><td>9</td>
<td>9 - 1 - 0</td><td></td><td></td><td></td>
<td><a href="/tournament/x/player/ash/teamlist">list</a></td></tr>
<tr><td>2</td><td>Misty</td><td></td><td>2</td>
<td>2 - 2 - 0drop</td><td></td><td></td><td></td><td></td></tr>
</tbody></table>
"""

TEAMLIST = """
<div class="pkmn"><div class="name">Pelipper</div>
<div class="details">Sitrus BerryAbility: Drizzle</div>
<ul class="attacks"><li>Weather Ball</li><li>Protect</li><li></li></ul>
</div>
<div class="pkmn"><div class="name">Ditto</div>
<div class="details">Choice Scarf</div><ul class="attacks"></ul></div>
"""


def test_parse_standings():
    """Header rows are skipped and records give the win rate."""
    table = parse_standings(STANDINGS)
    assert list(table["Name"]) == ["Ash", "Misty"]
    assert list(table["Win Rate"]) == ["90%", "50%"]
    assert table.loc[0, "teamlist"].endswith("/teamlist")
    assert pd.isna(table.loc[1, "teamlist"])


def test_parse_teamlist():
    """Item and ability are split on the 'Ability:' label."""
    team = parse_teamlist(TEAMLIST)
    assert team[0] == [
        "Pelipper",
        "Sitrus Berry",
        "Drizzle",
        ["Weather Ball", "Protect"],
    ]
    assert team[1] == ["Ditto", "Choice Scarf", "", []]


def test_scrape_tournament_without_network(monkeypatch):
    """Players without a team list get six empty slots."""
    pages = {"standings": STANDINGS, "teamlist": TEAMLIST}

    def fake_fetch(url, session=None, pause=1.0):
        return pages["standings" if url.endswith("standings") else "teamlist"]

    monkeypatch.setattr("vgcwin.scrape.fetch", fake_fetch)
    table = scrape_tournament("x")
    assert list(table.columns[-6:]) == [f"Pokemon {i}" for i in range(1, 7)]
    assert table.loc[0, "Pokemon 1"].startswith("['Pelipper'")
    assert table.loc[1, ["Pokemon 1", "Pokemon 6"]].isna().all()
    assert "teamlist" not in table.columns
