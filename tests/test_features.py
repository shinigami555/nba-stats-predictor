import pandas as pd

from nba_predictor.features import playing_style
from nba_predictor.games import clean_games


def shots(attempts, threes, free_throws):
    return {
        "field_goals_attempted": float(attempts),
        "three_point_field_goals_attempted": float(threes),
        "free_throws_attempted": float(free_throws),
    }


def test_playing_style_uses_previous_games_only(make_raw):
    raw = make_raw(shots(20, 2, 10), shots(10, 7, 2), shots(10, 10, 0))
    style = playing_style(clean_games(raw))
    assert style.loc[0].isna().all()
    assert style.loc[1].tolist() == [0.1, 0.5]  # 2 of 20 shots were threes
    assert style.loc[2].tolist() == [0.3, 0.4]  # 9 of 30 shots; 12 free throws


def test_playing_style_without_any_shots_is_zero(make_raw):
    style = playing_style(clean_games(make_raw(shots(0, 0, 2), shots(5, 5, 0))))
    assert pd.isna(style.loc[0, "three_point_share"])
    assert style.loc[1].tolist() == [0, 0]
