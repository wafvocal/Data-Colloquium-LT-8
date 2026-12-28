# Data

The six files in `data/raw/tournaments` hold the public standings and
team sheets of six Pokémon Champions Regulation Set M-A events on the
Limitless tournament platform, as the colloquium team scraped them in
late April and early May 2026. `data/sources.yaml` lists each event's
Limitless ID and date; the Grand Champions Festival, which supplies
5,721 of the 6,016 clean entries, has no recorded ID or date because
its scraper is missing from the colloquium notebooks.

Each row holds a player's display name as shown on the public
standings page. The analysis uses names only to keep each player's
teams on one side of a train and test split, and no result, table or
figure in this repository reports an individual player. A player who
wants their handle removed can open an issue, and the name will be
replaced by a salted hash in the raw files.

`data/raw/pokemon_stat_data.csv` holds base stats and types for 1,350
Pokémon forms, copied from the colloquium version, which did not
record its source. Generated tables (`data/interim`,
`data/processed`) are rebuilt by `scripts/build_dataset.py` and are
not committed.
