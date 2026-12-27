"""Match team members to the base stat table.

Two lookups are kept from the v0 baseline because they produce
different matches for some forms. Types use an exact match on the
lower-cased name with ``Mega``, ``Primal`` and ``Eternal Flower``
removed, and fall back to the first table entry that contains the
name or is contained in it. Base stats use a normalised name and a
fuzzy WRatio match of at least 85.
"""

import re
from functools import lru_cache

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
    """

    def __init__(self, stats, min_score=FUZZY_MIN_SCORE):
        keyed = stats.set_index(stats["name"].str.lower())
        keyed = keyed[~keyed.index.duplicated(keep="last")]
        self._types = keyed[["type_1", "type_2"]].to_dict("index")
        table = stats[["name", *STAT_COLS]].copy()
        table["key"] = table["name"].map(normalise_name)
        table = table.drop_duplicates("key", keep="first")
        self._stats = table.set_index("key")
        self._values = self._stats[STAT_COLS].astype(float)
        self._keys = table["key"].tolist()
        self._key_set = set(self._keys)
        self.min_score = min_score
        self.types = lru_cache(maxsize=None)(self._find_types)
        self.match = lru_cache(maxsize=None)(self._match)

    def _find_types(self, name):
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
        key = normalise_name(name)
        if key in self._key_set:
            return key, 100.0, "exact"
        best = process.extractOne(key, self._keys, scorer=fuzz.WRatio)
        if best is None or best[1] < self.min_score:
            return None, best[1] if best else None, "unmatched"
        return best[0], best[1], "fuzzy"

    def stat_row(self, name):
        """Base stats of the table entry matched to ``name``.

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
