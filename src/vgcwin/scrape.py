"""Download standings and team lists from the Limitless platform.

This replaces the six near-identical scraper notebooks of the v0
baseline. A standings page lists every player with place, points and
record; each player's team-list page gives the six Pokemon with item,
ability and moves. The output has the same columns as the files in
``data/raw/tournaments``.

The functions are kept for reproducibility; the analysis reads the
saved files and makes no network requests.
"""

import re
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://play.limitlesstcg.com"
HEADERS = {"User-Agent": "vgcwin-research-scraper/0.2"}


def fetch(url, session=None, pause=1.0):
    """Download a page and wait before the next request.

    Parameters
    ----------
    url : str
        Page address.
    session : requests.Session, optional
        Session to reuse; a new one is made when omitted.
    pause : float, optional
        Seconds to wait after the request, to stay polite to the
        server.

    Returns
    -------
    str
        The page HTML.

    Raises
    ------
    requests.HTTPError
        If the server answers with an error status.
    """
    session = session or requests.Session()
    response = session.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()
    time.sleep(pause)
    return response.text


def parse_standings(html):
    """Read the standings table of a tournament page.

    Parameters
    ----------
    html : str
        HTML of ``/tournament/<id>/standings``.

    Returns
    -------
    pandas.DataFrame
        ``Place``, ``Name``, ``Points``, ``Record``, ``Win Rate`` (a
        percentage string, as the v0 files store it) and
        ``teamlist`` (the relative link to the player's team list, or
        ``None``).
    """
    soup = BeautifulSoup(html, "html5lib")
    rows = []
    for row in soup.select("tbody tr"):
        cells = row.find_all("td")
        if not cells:
            continue
        record = cells[4].get_text(strip=True)
        counts = [int(n) for n in re.findall(r"\d+", record)[:3]]
        games = sum(counts)
        link = row.find("a", href=re.compile(r"/teamlist$"))
        rows.append(
            {
                "Place": cells[0].get_text(strip=True),
                "Name": cells[1].get_text(strip=True),
                "Points": cells[3].get_text(strip=True),
                "Record": record,
                "Win Rate": (
                    f"{round(counts[0] / games * 100)}%" if games else "N/A"
                ),
                "teamlist": link["href"] if link else None,
            }
        )
    return pd.DataFrame(rows)


def parse_teamlist(html):
    """Read the six Pokemon of a team-list page.

    Parameters
    ----------
    html : str
        HTML of ``/tournament/<id>/player/<name>/teamlist``.

    Returns
    -------
    list of list
        One ``[name, item, ability, moves]`` entry per Pokemon.
    """
    soup = BeautifulSoup(html, "html.parser")
    team = []
    for card in soup.select("div.pkmn"):
        name = card.select_one("div.name").get_text(strip=True)
        details = card.select_one("div.details").get_text(strip=True)
        match = re.match(r"(.+?)Ability:\s*(.+)", details)
        item, ability = (
            (match[1].strip(), match[2].strip()) if match else (details, "")
        )
        moves = [
            li.get_text(strip=True)
            for li in card.select("ul.attacks li")
            if li.get_text(strip=True)
        ]
        team.append([name, item, ability, moves])
    return team


def scrape_tournament(tournament_id, pause=1.0):
    """Download one tournament's standings and every team list.

    Parameters
    ----------
    tournament_id : str
        Limitless tournament ID, as listed in ``data/sources.yaml``.
    pause : float, optional
        Seconds to wait between requests.

    Returns
    -------
    pandas.DataFrame
        The columns of :func:`parse_standings` without ``teamlist``,
        plus ``Pokemon 1`` to ``Pokemon 6`` holding the text of each
        slot list.
    """
    session = requests.Session()
    url = f"{BASE_URL}/tournament/{tournament_id}/standings"
    standings = parse_standings(fetch(url, session, pause))
    slots = []
    for link in standings["teamlist"]:
        # A missing link is None or NaN, by pandas version.
        has_list = isinstance(link, str)
        html = fetch(BASE_URL + link, session, pause) if has_list else ""
        team = parse_teamlist(html) if has_list else []
        team = [str(member) for member in team] + [None] * (6 - len(team))
        slots.append(team[:6])
    slot_frame = pd.DataFrame(
        slots, columns=[f"Pokemon {i}" for i in range(1, 7)]
    )
    return pd.concat([standings.drop(columns="teamlist"), slot_frame], axis=1)
