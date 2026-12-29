"""Prepare a game that has not been played yet, so that the models can predict it."""

import pandas as pd

from nba_predictor.baseline import find_player
from nba_predictor.config import CURRENT_SEASON
from nba_predictor.games import BENCHED

UPCOMING_GAME_ID = -1


def _find(players: pd.DataFrame, name: str) -> int:
    columns = {
        "athlete_id": "player_id",
        "athlete_display_name": "player",
        "team_abbreviation": "team",
    }
    return find_player(players.rename(columns=columns), name)


def add_upcoming_game(
    box_scores: pd.DataFrame, player: str, out: list[str], back: list[str]
) -> tuple[pd.DataFrame, int]:
    """Add the next game of `player`'s team as extra rows. Also returns the player's id.

    The squad is everyone who was available in the team's latest game, without the
    players in `out` and with those in `back`. The player himself is always included.
    """
    box_scores = box_scores.dropna(subset=["athlete_id"]).sort_values("game_date_time")
    latest = box_scores.drop_duplicates("athlete_id", keep="last")
    player_id = _find(latest, player)
    team_id = latest.loc[latest["athlete_id"] == player_id, "team_id"].iloc[0]

    team = box_scores[box_scores["team_id"] == team_id]
    last_game = team[team["game_id"] == team["game_id"].iloc[-1]]
    available = (last_game["minutes"] > 0) | (last_game["reason"] == BENCHED)
    squad = set(last_game.loc[available, "athlete_id"]) | {player_id}

    teammates = latest[latest["team_id"] == team_id]
    squad |= {_find(teammates, name) for name in back}
    for name in out:
        absent = _find(teammates, name)
        if absent == player_id:
            raise ValueError(f"'{name}' is the player to predict, so he cannot be out")
        squad.discard(absent)

    # Only the squad matters here. The features never use a game's own results, so the
    # placeholder stats below cannot change the prediction.
    upcoming = latest[latest["athlete_id"].isin(squad)].assign(
        game_id=UPCOMING_GAME_ID,
        season=CURRENT_SEASON,
        game_date_time=box_scores["game_date_time"].max() + pd.Timedelta(days=1),
        minutes=1.0,
        reason=BENCHED,
    )
    return pd.concat([box_scores, upcoming], ignore_index=True), player_id
