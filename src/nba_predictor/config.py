"""Project-wide settings.

A season is named by the year it ends in, so 2025 means 2024-25.
"""

from pathlib import Path

RAW_DIR = Path("data/raw")

TARGETS = ["points", "rebounds", "assists"]

# The models see the average of each of these over the player's previous games.
FEATURE_STATS = [*TARGETS, "minutes", "shot_attempts", "three_point_attempts"]

# Complete seasons only, in time order. The current season (2027) is downloaded for
# making predictions, but never used for evaluation: its results would change daily.
SPLITS = {
    "train": [2022, 2023, 2024],
    "validation": [2025],
    "test": [2026],
}
CURRENT_SEASON = 2027
ALL_SEASONS = [2022, 2023, 2024, 2025, 2026, CURRENT_SEASON]

BASELINE_WINDOW = 10

# Lowest points error on the validation season so far.
PREDICTION_MODEL = "Linear regression"

# A "rotation player" averaged at least this many minutes over his previous games.
ROTATION_MINUTES = 20

# How many teammates count as the expected rotation, besides the player himself.
ROTATION_SIZE = 8
