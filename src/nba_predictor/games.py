"""Turn raw box scores into one clean row per player per game played."""

from pathlib import Path

import pandas as pd

from nba_predictor.config import FEATURE_STATS
from nba_predictor.download import raw_path

COLUMNS = {
    "game_id": "game_id",
    "season": "season",
    "season_type": "season_type",
    "game_date_time": "tipoff",
    "athlete_id": "player_id",
    "athlete_display_name": "player",
    "team_id": "team_id",
    "team_abbreviation": "team",
    "opponent_team_abbreviation": "opponent",
    "home_away": "home_away",
    "starter": "starter",
    "minutes": "minutes",
    "points": "points",
    "rebounds": "rebounds",
    "assists": "assists",
    "field_goals_attempted": "shot_attempts",
    "three_point_field_goals_attempted": "three_point_attempts",
    "free_throws_attempted": "free_throw_attempts",
}

# ESPN gives the 30 NBA franchises the ids 1-30. All-Star teams have other ids, but
# their games are labelled "regular season", so season_type cannot filter them out.
NBA_TEAM_IDS = range(1, 31)


def clean_games(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep real appearances in real NBA games, sorted by time."""
    missing = set(COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"Raw data is missing columns: {sorted(missing)}")

    games = raw[list(COLUMNS)].rename(columns=COLUMNS)
    games = games[games["team_id"].isin(NBA_TEAM_IDS)]
    games = games.dropna(subset=["player_id", *FEATURE_STATS])

    # Benched players can appear with 0 minutes and 0 points. That is not a bad game,
    # it is no game, and it would wrongly drag down their averages. A comparison with
    # missing minutes is False, so this also drops players who did not play.
    games = games[games["minutes"] > 0]

    if games.duplicated(["player_id", "game_id"]).any():
        raise ValueError("Found more than one row for the same player and game")

    # Every later step relies on this order.
    return games.sort_values(["tipoff", "game_id", "player_id"]).reset_index(drop=True)


def load_games(seasons: list[int], raw_dir: Path) -> pd.DataFrame:
    paths = [raw_path(raw_dir, season) for season in seasons]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run 'python -m nba_predictor download' first."
            )
    columns = list(COLUMNS)
    return clean_games(pd.concat([pd.read_parquet(p, columns=columns) for p in paths]))
