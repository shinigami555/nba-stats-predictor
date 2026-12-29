"""Turn raw box scores into one clean row per player per game played."""

from pathlib import Path

import pandas as pd

from nba_predictor.config import FEATURE_STATS
from nba_predictor.download import assisted_path, raw_path
from nba_predictor.teammates import teammate_total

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
    "reason": "reason",
    "assisted_baskets": "assisted_baskets",
    "minutes": "minutes",
    "points": "points",
    "rebounds": "rebounds",
    "assists": "assists",
    "field_goals_made": "shots_made",
    "field_goals_attempted": "shot_attempts",
    "three_point_field_goals_attempted": "three_point_attempts",
    "free_throws_attempted": "free_throw_attempts",
}

# ESPN gives the 30 NBA franchises the ids 1-30. All-Star teams have other ids, but
# their games are labelled "regular season", so season_type cannot filter them out.
NBA_TEAM_IDS = range(1, 31)

# The reason given for a healthy player who stayed on the bench. Injured players have
# another reason, or are not listed at all.
BENCHED = "COACH'S DECISION"


def clean_games(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep real appearances in real NBA games, sorted by time.

    Every later step relies on this order.
    """
    missing = set(COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"Raw data is missing columns: {sorted(missing)}")

    games = raw[list(COLUMNS)].rename(columns=COLUMNS)
    games = games[games["team_id"].isin(NBA_TEAM_IDS)]
    games = games.dropna(subset=["player_id"])
    games = games.sort_values(["tipoff", "game_id", "player_id"]).reset_index(drop=True)

    # Facts about teammates need everyone who could have played, so they are added
    # before the benched players are removed.
    available = (games["minutes"] > 0) | (games["reason"] == BENCHED)
    games = games[available]
    games = games.assign(
        teammate_rebounds=teammate_total(games, "rebounds"),
        teammate_assisted_baskets=teammate_total(games, "assisted_baskets"),
    )
    games = games.drop(columns="reason").dropna(subset=FEATURE_STATS)

    # Benched players can appear with 0 minutes and 0 points. That is not a bad game,
    # it is no game, and it would wrongly drag down their averages. A comparison with
    # missing minutes is False, so this also drops players who did not play.
    games = games[games["minutes"] > 0]

    if games.duplicated(["player_id", "game_id"]).any():
        raise ValueError("Found more than one row for the same player and game")

    return games.reset_index(drop=True)


def add_assisted_baskets(box_scores: pd.DataFrame, assisted: pd.DataFrame) -> pd.DataFrame:
    """Add each player's number of assisted baskets to his box score rows."""
    keys = ["game_id", "athlete_id"]
    scorers = assisted.dropna(subset=["athlete_id"])
    merged = box_scores.merge(scorers, on=keys, how="left", validate="m:1")
    # Not in the table means zero, but only for games that have play-by-play data.
    known = merged["game_id"].isin(assisted["game_id"])
    merged["assisted_baskets"] = merged["assisted_baskets"].fillna(0.0).where(known)
    return merged


def load_box_scores(seasons: list[int], raw_dir: Path) -> pd.DataFrame:
    """Raw box scores with assisted baskets, including players who did not play."""
    box_paths = [raw_path(raw_dir, season) for season in seasons]
    assisted_paths = [assisted_path(raw_dir, season) for season in seasons]
    for path in [*box_paths, *assisted_paths]:
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run 'python -m nba_predictor download' first."
            )
    columns = [column for column in COLUMNS if column != "assisted_baskets"]
    box_scores = pd.concat([pd.read_parquet(path, columns=columns) for path in box_paths])
    assisted = pd.concat([pd.read_parquet(path) for path in assisted_paths])
    return add_assisted_baskets(box_scores, assisted)


def load_games(seasons: list[int], raw_dir: Path) -> pd.DataFrame:
    return clean_games(load_box_scores(seasons, raw_dir))
