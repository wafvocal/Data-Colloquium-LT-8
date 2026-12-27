"""Tests for the standings and team-list parsers on saved HTML."""

from vgcwin.scrape import parse_standings, parse_teamlist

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
    assert table.loc[1, "teamlist"] is None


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
