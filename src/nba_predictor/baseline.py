"""Baseline: predict a player's average over his previous games."""

import unicodedata

import pandas as pd

from nba_predictor.config import BASELINE_WINDOW, TARGETS


def rolling_average(games: pd.DataFrame, column: str, window: int = BASELINE_WINDOW) -> pd.Series:
    """Average of `column` over each player's previous `window` games.

    shift(1) moves every value one game later, so a game never sees its own result.
    Players with fewer than `window` previous games use the games they have. A player's
    first game has no history, so its value is missing. `games` must be sorted by time.
    """
    return games.groupby("player_id")[column].transform(
        lambda values: values.shift(1).rolling(window, min_periods=1).mean()
    )


def predict_past_games(games: pd.DataFrame, window: int = BASELINE_WINDOW) -> pd.DataFrame:
    """What the baseline would have predicted before each game in `games`."""
    return pd.DataFrame({target: rolling_average(games, target, window) for target in TARGETS})


def _normalise(name: str) -> str:
    """Ignore case and accents, so that 'jokić' matches 'Jokic'."""
    decomposed = unicodedata.normalize("NFKD", name)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold().strip()


def find_player(games: pd.DataFrame, name: str) -> int:
    """Return the id of the one player matching `name`; a full match beats a partial one."""
    players = games.drop_duplicates("player_id", keep="last")
    names = players["player"].map(_normalise)
    query = _normalise(name)
    matches = players[names == query]
    if matches.empty and query:
        matches = players[names.str.contains(query, regex=False)]

    if matches.empty:
        raise ValueError(f"No player found for '{name}'")
    if len(matches) > 1:
        options = ", ".join(sorted(f"{r.player} ({r.team})" for r in matches.itertuples())[:10])
        raise ValueError(f"'{name}' matches several players: {options}")
    return int(matches["player_id"].iloc[0])


def predict_next_game(
    games: pd.DataFrame, player_id: int, window: int = BASELINE_WINDOW
) -> pd.Series:
    """Predict the player's next, not yet played, game."""
    return games.loc[games["player_id"] == player_id, TARGETS].tail(window).mean()
