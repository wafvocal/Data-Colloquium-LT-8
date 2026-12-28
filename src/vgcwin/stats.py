"""Match team members to the base stat table.

Team sheets write forms as ``Galarian Slowbro``, ``Wash Rotom`` or
``Mega Charizard X``, while the stat table writes ``Slowbro-Galar``,
``Rotom-Wash`` and ``Charizard-Mega-X``. :func:`form_name` rewrites
the first style into the second, and both types and base stats are
then read from the one matched entry, by exact name or by a fuzzy
WRatio match of at least 85.

The v0 baseline used two separate lookups, which can be switched on
with ``v0=True`` to reproduce its dataset. Its type lookup removed
``Mega``, ``Primal`` and ``Eternal Flower`` and fell back to the
first entry whose name contained the team-sheet name, so regional
forms, Rotom forms and Megas that change type took the types of the
base species.
"""

import re
from functools import cache

import pandas as pd
from rapidfuzz import fuzz, process

from vgcwin.config import FUZZY_MIN_SCORE, STAT_COLS, STATS_FILE


def load_stats(path=STATS_FILE):
    """Read the base stat table.

    Parameters
    ----------
    path : pathlib.Path, optional
        CSV with ``name``, ``type_1``, ``type_2`` and the stat columns.

    Returns
    -------
    pandas.DataFrame
        One row per Pokemon form.
    """
    return pd.read_csv(path, index_col=0)


def base_species(name):
    """Strip form prefixes used to look up a Pokemon's types.

    Parameters
    ----------
    name : str
        Name as written on the team sheet.

    Returns
    -------
    str
        Lower-cased name without ``Mega``, ``Primal``, ``Eternal
        Flower`` or text in parentheses.
    """
    name = re.sub(
        r"(Eternal Flower|Mega|Primal)\s+", "", str(name), flags=re.I
    )
    name = re.sub(r"\(.*?\)", "", name)
    return name.strip().lower()


# Endings of Mega Stone names, lower case ("charizardite y").
_STONE_ENDINGS = ("ite", "ite x", "ite y")

_REGIONS = {
    "Alolan": "Alola",
    "Galarian": "Galar",
    "Hisuian": "Hisui",
    "Paldean": "Paldea",
}
_ROTOM = re.compile(r"^(Heat|Wash|Frost|Fan|Mow) Rotom$")
_REGIONAL = re.compile(rf"^({'|'.join(_REGIONS)}) (.+)$")
_MEGA = re.compile(r"^Mega (.+?)(?: ([XY]))?$")


def form_name(name):
    """Rewrite a team-sheet form name in the stat table's style.

    Parameters
    ----------
    name : str
        Name as written on the team sheet.

    Returns
    -------
    str
        For example ``Rotom-Wash`` for ``Wash Rotom``,
        ``Slowbro-Galar`` for ``Galarian Slowbro``,
        ``Tauros-Paldea-Aqua-Breed`` for ``Paldean Tauros Aqua Breed``
        and ``Charizard-Mega-X`` for ``Mega Charizard X``; other names
        are returned unchanged.
    """
    name = str(name).strip()
    if name == "Eternal Flower Floette":
        return "Floette-Eternal"
    if match := _ROTOM.match(name):
        return f"Rotom-{match[1]}"
    if match := _REGIONAL.match(name):
        region, species = _REGIONS[match[1]], match[2]
        if species.startswith("Tauros"):
            breed = species.removeprefix("Tauros").strip() or "Combat Breed"
            return f"Tauros-{region}-{breed.replace(' ', '-')}"
        return f"{species}-{region}"
    if match := _MEGA.match(name):
        suffix = f"-{match[2]}" if match[2] else ""
        return f"{match[1]}-Mega{suffix}"
    return name


def normalise_name(name):
    """Normalise a Pokemon name for the base stat lookup.

    Parameters
    ----------
    name : str
        Name as written on the team sheet or in the stat table.

    Returns
    -------
    str
        Lower-case letters and digits separated by single spaces,
        with gender symbols spelled as ``f`` and ``m``.
    """
    name = str(name).lower().strip()
    name = name.replace("\u2640", " f").replace("\u2642", " m")
    name = re.sub(r"[^a-z0-9]+", " ", name)
    return re.sub(r"\s+", " ", name).strip()


class StatLookup:
    """Type and base stat lookups built from the stat table.

    Parameters
    ----------
    stats : pandas.DataFrame
        Output of :func:`load_stats`.
    min_score : int, optional
        Smallest fuzzy score accepted for a base stat match.
    v0 : bool, optional
        Use the v0 baseline's two lookups, which ignore form names.
    """

    def __init__(self, stats, min_score=FUZZY_MIN_SCORE, v0=False):
        self.v0 = v0
        keyed = stats.set_index(stats["name"].str.lower())
        keyed = keyed[~keyed.index.duplicated(keep="last")]
        self._types = keyed[["type_1", "type_2"]].to_dict("index")
        table = stats[["name", "type_1", "type_2", *STAT_COLS]].copy()
        table["key"] = table["name"].map(normalise_name)
        table = table.drop_duplicates("key", keep="first")
        self._stats = table.set_index("key")
        self._values = self._stats[STAT_COLS].astype(float)
        self._keys = table["key"].tolist()
        self._key_set = set(self._keys)
        self.min_score = min_score
        self.types = cache(self._find_types)
        self.match = cache(self._match)

    def _find_types(self, name):
        if not self.v0:
            key, _, _ = self.match(name)
            if key is None:
                return "Unknown", "None"
            row = self._stats.loc[key]
            return row["type_1"], row["type_2"]
        cleaned = base_species(name)
        if cleaned in self._types:
            found = self._types[cleaned]
        else:
            found = next(
                (
                    types
                    for species, types in self._types.items()
                    if species in cleaned or cleaned in species
                ),
                {"type_1": "Unknown", "type_2": "None"},
            )
        return found["type_1"], found["type_2"]

    def _match(self, name):
        key = normalise_name(name if self.v0 else form_name(name))
        if key in self._key_set:
            return key, 100.0, "exact"
        best = process.extractOne(key, self._keys, scorer=fuzz.WRatio)
        if best is None or best[1] < self.min_score:
            return None, best[1] if best else None, "unmatched"
        return best[0], best[1], "fuzzy"

    def resolve(self, name, item):
        """Name the form a team member takes in battle.

        A Pokemon holding its Mega Stone, or Kyogre and Groudon holding
        their Primal Orb, fight in that form, so the stat table entry
        for the form is used when it exists. Sheets write such members
        either as ``Mega Charizard Y`` or as ``Charizard`` holding
        Charizardite Y; both resolve to ``Charizard-Mega-Y``.

        Parameters
        ----------
        name : str or None
            Name as written on the team sheet.
        item : str or None
            Held item as written on the team sheet.

        Returns
        -------
        str or None
            The table-style form name, or ``name`` unchanged in v0 mode
            and when the item changes no form.
        """
        if self.v0 or name is None or not isinstance(item, str):
            return name
        base = form_name(name)
        species = base.split("-")[0]
        held = item.strip().lower()
        if held in ("red orb", "blue orb"):
            candidate = f"{species}-Primal"
        elif held.endswith(_STONE_ENDINGS) and held != "eviolite":
            suffix = (
                f"-{held[-1].upper()}" if held[-2:] in (" x", " y") else ""
            )
            candidate = f"{species}-Mega{suffix}"
        else:
            return name
        return (
            candidate if normalise_name(candidate) in self._key_set else name
        )

    def stat_row(self, name):
        """Return the base stats of the entry matched to ``name``.

        Parameters
        ----------
        name : str
            Pokemon name from a team sheet.

        Returns
        -------
        pandas.Series or None
            The stat columns of the match, or ``None`` when no entry
            reaches the minimum score.
        """
        key, _, _ = self.match(name)
        return None if key is None else self._stats.loc[key, STAT_COLS]

    def team_average(self, names):
        """Average base stats over the matched members of a team.

        Parameters
        ----------
        names : list of str
            Team member names; ``None`` entries are skipped.

        Returns
        -------
        dict
            ``"team_avg_<stat>"`` for each stat, NaN when no member
            matches.
        """
        keys = [self.match(n)[0] for n in names if n is not None]
        keys = [k for k in keys if k is not None]
        if not keys:
            return {f"team_avg_{col}": float("nan") for col in STAT_COLS}
        mean = self._values.loc[keys].mean()
        return {f"team_avg_{col}": mean[col] for col in STAT_COLS}

    def audit(self, names):
        """Report how each distinct name was matched.

        Parameters
        ----------
        names : iterable of str
            Pokemon names, repeats allowed.

        Returns
        -------
        pandas.DataFrame
            One row per distinct name with the matched table name, the
            score, the match status and the types found.
        """
        rows = []
        for name in sorted({n for n in names if n is not None}):
            key, score, status = self.match(name)
            type_1, type_2 = self.types(name)
            rows.append(
                {
                    "pokemon": name,
                    "stat_match": (
                        None if key is None else self._stats.loc[key, "name"]
                    ),
                    "score": score,
                    "status": status,
                    "type_1": type_1,
                    "type_2": type_2,
                }
            )
        return pd.DataFrame(rows)
