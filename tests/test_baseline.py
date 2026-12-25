import pandas as pd
import pytest

from nba_predictor.baseline import find_player, predict_next_game, predict_past_games
from nba_predictor.games import clean_games


def games_with_points(make_raw, *points):
    return clean_games(make_raw(*({"points": float(p)} for p in points)))


def test_averages_only_the_previous_games(make_raw):
    games = games_with_points(make_raw, 10, 20, 60, 0)
    predicted = predict_past_games(games, window=2)["points"]
    assert pd.isna(predicted[0])  # no history yet
    assert predicted[1:].tolist() == [10, 15, 40]


def test_no_leakage_from_the_game_itself_or_the_future(make_raw):
    """Changing game 5 and everything after it must not change predictions up to game 5."""
    before = predict_past_games(games_with_points(make_raw, *range(10)))
    after = predict_past_games(games_with_points(make_raw, *range(5), 99, 99, 99, 99, 99))
    pd.testing.assert_frame_equal(before.loc[:5], after.loc[:5])
    assert before.loc[6, "points"] != after.loc[6, "points"]


def test_players_do_not_share_history(make_raw):
    raw = make_raw(
        {"athlete_id": 1, "points": 10.0},
        {"athlete_id": 2, "points": 50.0},
        {"athlete_id": 1},
        {"athlete_id": 2},
    )
    assert predict_past_games(clean_games(raw))["points"][2:].tolist() == [10, 50]


def test_history_follows_a_player_to_a_new_team(make_raw):
    raw = make_raw({"team_id": 7, "points": 10.0}, {"team_id": 2})
    assert predict_past_games(clean_games(raw))["points"][1] == 10


def test_next_game_uses_the_same_rule_as_past_games(make_raw):
    """Evaluation and real use have separate code, so check that they agree."""
    games = games_with_points(make_raw, *range(13))
    evaluated = predict_past_games(games).iloc[-1]
    live = predict_next_game(games.iloc[:-1], player_id=1)
    pd.testing.assert_series_equal(evaluated, live, check_names=False)


def test_find_player(make_raw):
    games = clean_games(
        make_raw(
            {"athlete_id": 1, "athlete_display_name": "Nikola Jokic"},
            {"athlete_id": 2, "athlete_display_name": "Nikola Jovic"},
        )
    )
    assert find_player(games, "nikola jokić") == 1
    assert find_player(games, "jovic") == 2
    with pytest.raises(ValueError, match="several players"):
        find_player(games, "Nikola")
    with pytest.raises(ValueError, match="No player found"):
        find_player(games, "Nobody")
