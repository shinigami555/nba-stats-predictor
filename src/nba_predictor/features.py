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


# Ideas to test. An idea is only used by the models when it is asked for by name.
IDEAS = {
    "playing_style": playing_style,
}


def build_features(games: pd.DataFrame, ideas: tuple[str, ...] = ()) -> pd.DataFrame:
    """The player's recent averages, plus the features of the chosen ideas."""
    averages = pd.DataFrame({f"avg_{stat}": rolling_average(games, stat) for stat in FEATURE_STATS})
    return pd.concat([averages, *(IDEAS[idea](games) for idea in ideas)], axis=1)
