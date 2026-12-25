import pandas as pd
import pytest

from nba_predictor.games import clean_games, load_games


def test_drops_all_star_teams(make_raw):
    raw = make_raw({}, {"team_id": 132374, "team_abbreviation": "STARS"})
    assert clean_games(raw)["team"].tolist() == ["DEN"]


@pytest.mark.parametrize("minutes", [0.0, None])
def test_drops_players_who_did_not_play(make_raw, minutes):
    raw = make_raw({"minutes": 30.0}, {"minutes": minutes, "points": 0.0})
    assert clean_games(raw)["points"].tolist() == [20.0]


def test_keeps_a_scoreless_game_that_was_really_played(make_raw):
    assert len(clean_games(make_raw({"minutes": 12.0, "points": 0.0}))) == 1


def test_drops_rows_without_player_id(make_raw):
    assert len(clean_games(make_raw({}, {"athlete_id": None}))) == 1


def test_sorts_by_time(make_raw):
    raw = make_raw({"points": 1.0}, {"points": 2.0}, {"points": 3.0})
    assert clean_games(raw.iloc[::-1])["points"].tolist() == [1.0, 2.0, 3.0]


def test_rejects_duplicate_player_games(make_raw):
    with pytest.raises(ValueError, match="more than one row"):
        clean_games(make_raw({"game_id": 1}, {"game_id": 1}))


def test_rejects_changed_schema(make_raw):
    with pytest.raises(ValueError, match="minutes"):
        clean_games(make_raw({}).drop(columns="minutes"))


def test_load_games_joins_seasons_and_reports_missing_files(make_raw, tmp_path):
    make_raw({"season": 2024}).to_parquet(tmp_path / "player_box_2024.parquet")
    later = {"season": 2025, "game_id": 9, "game_date_time": pd.Timestamp("2025-06-01", tz="UTC")}
    make_raw(later).to_parquet(tmp_path / "player_box_2025.parquet")

    assert load_games([2024, 2025], tmp_path)["season"].tolist() == [2024, 2025]
    with pytest.raises(FileNotFoundError, match="nba_predictor download"):
        load_games([2023], tmp_path)
