"""Features: what the models know about a player before the game starts."""

import pandas as pd

from nba_predictor.baseline import rolling_average
from nba_predictor.config import FEATURE_STATS


def playing_style(games: pd.DataFrame) -> pd.DataFrame:
    """Does he shoot threes or attack the basket? Based on his previous games only.

    Players who drive into the paint get fouled more, so free throws are used as a sign
    of driving. Both numbers are per shot attempt, which separates style from volume.
    """
    shots = rolling_average(games, "shot_attempts")
    style = pd.DataFrame(
        {
            "three_point_share": rolling_average(games, "three_point_attempts") / shots,
            "free_throw_rate": rolling_average(games, "free_throw_attempts") / shots,
        }
    )
    # A player without a single recent shot has no style to measure: use 0, not infinity.
    # A first game stays missing, because there is no history at all.
    return style.where(shots != 0, 0.0)


def field_goals(games: pd.DataFrame) -> pd.DataFrame:
    """How many shots does he make, and what share of his attempts is that?

    Based on his previous games only. The number of attempts is already one of the
    player's averages, so it is not repeated here.
    """
    made = rolling_average(games, "shots_made")
    attempts = rolling_average(games, "shot_attempts")
    share = (made / attempts).where(attempts != 0, 0.0)
    return pd.DataFrame({"avg_shots_made": made, "shooting_percentage": share})


def rebounding_teammates(games: pd.DataFrame) -> pd.DataFrame:
    """How many rebounds do the teammates in the expected rotation usually take?"""
    return games[["teammate_rebounds"]]


def teammates_finishing(games: pd.DataFrame) -> pd.DataFrame:
    """How many baskets do the teammates in the expected rotation usually score from a pass?

    Only made baskets are known: the data does not say who passed before a missed shot.
    """
    return games[["teammate_assisted_baskets"]]


# Every idea that has been built. The results are in docs/experiments.md.
IDEAS = {
    "playing_style": playing_style,
    "field_goals": field_goals,
    "rebounding_teammates": rebounding_teammates,
    "teammates_finishing": teammates_finishing,
}

# The ideas that proved their value. All models use these by default.
KEPT_IDEAS = ("rebounding_teammates", "teammates_finishing")


def build_features(games: pd.DataFrame, ideas: tuple[str, ...] = KEPT_IDEAS) -> pd.DataFrame:
    """The player's recent averages, plus the features of the chosen ideas."""
    averages = pd.DataFrame({f"avg_{stat}": rolling_average(games, stat) for stat in FEATURE_STATS})
    return pd.concat([averages, *(IDEAS[idea](games) for idea in ideas)], axis=1)
