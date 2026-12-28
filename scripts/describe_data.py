"""Write descriptive summaries of the modelling sample.

Run from the repository root after ``scripts/build_dataset.py``::

    python scripts/describe_data.py

Writes to ``results/``: use and winning share of each Pokemon
(``pokemon_usage.csv``), the winning-share difference of each move,
ability and archetype flag with a bootstrap interval
(``feature_association.csv``; the same for nine-round teams of the
main event in ``feature_association_nine_rounds.csv``) and the
correlation of each stat
average with the target (``stat_correlations.csv``).
"""

import pandas as pd

from vgcwin import config
from vgcwin.dataset import (
    feature_columns,
    in_sample,
    modelling_sample,
    target,
)
from vgcwin.explore import (
    feature_association,
    flag_owners,
    pokemon_usage,
    stat_correlations,
)

FLAGS = ("move_", "ability_", "archetype_")


def main():
    """Compute the summaries and write them to ``results/``."""
    teams = pd.read_csv(config.TEAMS_FILE)
    table = pd.read_csv(config.FEATURES_FILE)
    pokemon_usage(teams, in_sample(teams)).pipe(
        config.save_csv, config.RESULTS / "pokemon_usage.csv", index=False
    )
    sample = modelling_sample(table)
    y = target(sample)
    flags = [c for c in feature_columns(sample) if c.startswith(FLAGS)]
    feature_association(sample[flags], y).pipe(
        config.save_csv,
        config.RESULTS / "feature_association.csv",
        index=False,
    )
    nine = sample[
        (sample["games"] == config.NINE_ROUNDS)
        & (sample["tournament"] == config.MAIN_EVENT)
    ]
    feature_association(nine[flags], target(nine)).pipe(
        config.save_csv,
        config.RESULTS / "feature_association_nine_rounds.csv",
        index=False,
    )
    flag_owners(teams, in_sample(teams), flags).pipe(
        config.save_csv, config.RESULTS / "flag_owners.csv", index=False
    )
    stat_correlations(sample, y).pipe(
        config.save_csv, config.RESULTS / "stat_correlations.csv", index=False
    )


if __name__ == "__main__":
    main()
