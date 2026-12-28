"""Download the data published by the SportsDataverse project."""

from collections.abc import Callable
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests

from nba_predictor.config import CURRENT_SEASON

RELEASES = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
BOX_SCORE_URL = RELEASES + "espn_nba_player_boxscores/player_box_{season}.parquet"
PLAY_BY_PLAY_URL = RELEASES + "espn_nba_pbp/play_by_play_{season}.parquet"


def raw_path(raw_dir: Path, season: int) -> Path:
    return raw_dir / f"player_box_{season}.parquet"


def assisted_path(raw_dir: Path, season: int) -> Path:
    return raw_dir / f"assisted_baskets_{season}.parquet"


def _download(
    url: str, path: Path, season: int, force: bool, convert: Callable[[bytes], bytes] | None = None
) -> Path:
    """Download `url` to `path`, optionally converting it before it is saved.

    Finished seasons are cached. The current season is always downloaded again,
    because new games are added to it.
    """
    if path.exists() and not force and season != CURRENT_SEASON:
        return path

    response = requests.get(url, timeout=60)
    response.raise_for_status()
    content = convert(response.content) if convert else response.content

    # Write to a temporary file first, so an interrupted run cannot leave a
    # half-written file that later looks like a valid cache entry.
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)
    return path


def download_season(season: int, raw_dir: Path, force: bool = False) -> Path:
    """Download the box scores of one season."""
    return _download(BOX_SCORE_URL.format(season=season), raw_path(raw_dir, season), season, force)


def count_assisted_baskets(plays: pd.DataFrame) -> pd.DataFrame:
    """Per game and player: how many baskets he scored directly from a teammate's pass.

    Every game keeps at least one row, with a missing player if nobody had such a basket.
    That makes "no assisted baskets" different from "no play-by-play for this game".
    """
    assisted = plays["scoring_play"] & plays["text"].str.contains("assists)", regex=False, na=False)
    scorers = plays["athlete_id_1"].where(assisted)
    counts = scorers.groupby([plays["game_id"], scorers], dropna=False).size()
    counts = counts.rename_axis(["game_id", "athlete_id"]).rename("assisted_baskets")
    return counts.reset_index()


def download_assisted_baskets(season: int, raw_dir: Path, force: bool = False) -> Path:
    """Download the play-by-play of one season, but keep only the small table we need."""

    def convert(content: bytes) -> bytes:
        columns = ["game_id", "text", "scoring_play", "athlete_id_1"]
        plays = pd.read_parquet(BytesIO(content), columns=columns)
        return count_assisted_baskets(plays).to_parquet(index=False)

    url = PLAY_BY_PLAY_URL.format(season=season)
    return _download(url, assisted_path(raw_dir, season), season, force, convert)
