"""Score predictions against what really happened."""

import pandas as pd

from nba_predictor.baseline import rolling_average
from nba_predictor.config import ROTATION_MINUTES, TARGETS


def score(actual: pd.DataFrame, predicted: pd.DataFrame) -> pd.DataFrame:
    """MAE, RMSE and bias for each target. Both inputs must cover the same games."""
    if not actual.index.equals(predicted.index):
        raise ValueError("Actual and predicted rows do not line up")
    if predicted[TARGETS].isna().any().any():
        raise ValueError("Predictions contain missing values")

    error = predicted[TARGETS] - actual[TARGETS]
    return pd.DataFrame(
        {
            "MAE": error.abs().mean(),
            "RMSE": (error**2).mean() ** 0.5,
            "bias": error.mean(),
        }
    )


def evaluate(
    games: pd.DataFrame, predictions: pd.DataFrame, seasons: list[int]
) -> tuple[dict[str, tuple[int, pd.DataFrame]], int]:
    """Score `predictions` on `seasons`, for all players and for rotation players.

    `games` should include earlier seasons too, because they supply the history.
    Returns the number of games and the scores per group, plus how many games were
    skipped because the player had no earlier game.
    """
    in_seasons = games["season"].isin(seasons)
    has_history = games.groupby("player_id").cumcount() > 0
    scored = in_seasons & has_history

    # Pick rotation players by their minutes BEFORE the game. Using the minutes of the
    # game itself would select rows with information we do not have at prediction time.
    is_rotation = rolling_average(games, "minutes") >= ROTATION_MINUTES

    groups = {
        "All players": scored,
        f"Rotation players ({ROTATION_MINUTES}+ min)": scored & is_rotation,
    }
    results = {
        name: (int(rows.sum()), score(games[rows], predictions[rows]))
        for name, rows in groups.items()
    }
    return results, int((in_seasons & ~has_history).sum())
