"""Team composition and win rate in Pokemon Champions VGC tournaments.

The package turns scraped Limitless tournament standings into one row
of team features per player entry and evaluates classifiers that
predict whether a team reaches the winning-rate threshold.

Modules
-------
config
    Paths, column names and analysis constants.
scrape
    Download standings and team lists from the Limitless platform.
teams
    Parse team cells and match records.
clean
    Load the raw tournament files and drop malformed team sheets.
typechart
    Type effectiveness and team defensive matchup scores.
stats
    Match Pokemon names to base stats and average them per team.
features
    Move, ability and archetype indicator features.
dataset
    Assemble the feature table and the modelling sample.
models
    Repeated-split evaluation of the six classifiers.
explore
    Descriptive summaries of the modelling sample.
viz
    House chart style.
figures
    Report figures.
"""

__version__ = "0.2.0"
