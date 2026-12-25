"""Download player box scores published by the SportsDataverse project."""

from pathlib import Path

import requests

from nba_predictor.config import CURRENT_SEASON

BASE_URL = (
    "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
    "espn_nba_player_boxscores/player_box_{season}.parquet"
)


def raw_path(raw_dir: Path, season: int) -> Path:
    return raw_dir / f"player_box_{season}.parquet"


def download_season(season: int, raw_dir: Path, force: bool = False) -> Path:
    """Download one season and return its path.

    Finished seasons are cached. The current season is always downloaded again,
    because new games are added to it.
    """
    path = raw_path(raw_dir, season)
    if path.exists() and not force and season != CURRENT_SEASON:
        return path

    response = requests.get(BASE_URL.format(season=season), timeout=60)
    response.raise_for_status()

    # Write to a temporary file first, so an interrupted run cannot leave a
    # half-written file that later looks like a valid cache entry.
    raw_dir.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(response.content)
    temporary.replace(path)
    return path
