"""What we know before a game about the teammates a player will have next to him."""

import pandas as pd

from nba_predictor.config import BASELINE_WINDOW, ROTATION_SIZE


def average_before_game(squads: pd.DataFrame, column: str) -> pd.Series:
    """Each player's average over his previous games played, also for games he sat out.

    `squads` must be sorted by time, and has one row for every available player,
    whether he played or not.
    """
    played = squads["minutes"] > 0
    after_game = (
        squads[played]
        .groupby("player_id")[column]
        .transform(lambda values: values.rolling(BASELINE_WINDOW, min_periods=1).mean())
    )
    # A game he sat out keeps his latest average. shift(1) then moves everything one
    # game later, so that no row can see its own game.
    known = after_game.reindex(squads.index).groupby(squads["player_id"]).ffill()
    return known.groupby(squads["player_id"]).shift(1)


def teammate_total(squads: pd.DataFrame, column: str) -> pd.Series:
    """Sum of the averages of a player's teammates in the expected rotation.

    The expected rotation is the available teammates with the most average minutes.
    Who really played, and for how long, is only known after the game, so it is not used.
    """
    team = [squads["game_id"], squads["team_id"]]
    minutes = average_before_game(squads, "minutes").fillna(0.0)
    values = average_before_game(squads, column).fillna(0.0)
    rank = minutes.groupby(team).rank(method="first", ascending=False)

    def total_of_top(size: int) -> pd.Series:
        return values.where(rank <= size, 0.0).groupby(team).transform("sum")

    # A rotation player is one of the top ROTATION_SIZE + 1, so remove himself.
    in_rotation = rank <= ROTATION_SIZE + 1
    without_himself = total_of_top(ROTATION_SIZE + 1) - values
    return without_himself.where(in_rotation, total_of_top(ROTATION_SIZE))
