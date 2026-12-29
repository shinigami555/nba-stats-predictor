import pandas as pd
import pytest

from nba_predictor.baseline import predict_past_games
from nba_predictor.features import IDEAS, build_features
from nba_predictor.games import clean_games
from nba_predictor.upcoming import UPCOMING_GAME_ID, add_upcoming_game

NAMES = {1: "Star Player", 2: "Big Man", 3: "Sixth Man"}


@pytest.fixture
def box_scores(make_raw):
    """Three games for three teammates, with different stats in every row."""
    return make_raw(
        *(
            {
                "game_id": game,
                "game_date_time": pd.Timestamp(f"2025-01-0{game}", tz="America/New_York"),
                "athlete_id": player,
                "athlete_display_name": name,
                "points": float(10 * player + game),
                "rebounds": float(player + game),
                "assisted_baskets": float(player * game),
                "minutes": float(30 - player - game),
            }
            for game in (1, 2, 3)
            for player, name in NAMES.items()
        )
    )


def upcoming_features(box_scores, **changes):
    rows, player_id = add_upcoming_game(
        box_scores, "star player", out=changes.get("out", []), back=changes.get("back", [])
    )
    games = clean_games(rows)
    row = (games["game_id"] == UPCOMING_GAME_ID) & (games["player_id"] == player_id)
    return build_features(games, tuple(IDEAS))[row].iloc[0], predict_past_games(games)[row].iloc[0]


def test_next_game_gets_the_same_features_as_in_the_evaluation(box_scores):
    """Real use and evaluation must agree: pretend that game 3 has not been played."""
    games = clean_games(box_scores)
    row = (games["game_id"] == 3) & (games["player_id"] == 1)
    features, baseline = upcoming_features(box_scores[box_scores["game_id"] < 3])
    pd.testing.assert_series_equal(
        features, build_features(games, tuple(IDEAS))[row].iloc[0], check_names=False
    )
    pd.testing.assert_series_equal(
        baseline, predict_past_games(games)[row].iloc[0], check_names=False
    )


def test_out_and_back_change_the_teammates(box_scores):
    everyone = upcoming_features(box_scores)[0]["teammate_rebounds"]
    without = upcoming_features(box_scores, out=["Big Man"])[0]["teammate_rebounds"]
    assert everyone - without == 4  # his average of 3, 4 and 5 rebounds

    missed_last = box_scores[~((box_scores["game_id"] == 3) & (box_scores["athlete_id"] == 2))]
    still_out = upcoming_features(missed_last)[0]["teammate_rebounds"]
    returned = upcoming_features(missed_last, back=["Big Man"])[0]["teammate_rebounds"]
    assert returned - still_out == 3.5


def test_player_who_missed_the_last_game_can_be_predicted(box_scores):
    missed = box_scores[~((box_scores["game_id"] == 3) & (box_scores["athlete_id"] == 1))]
    assert upcoming_features(missed)[1]["points"] == 11.5


def test_unknown_or_impossible_names_are_rejected(box_scores):
    with pytest.raises(ValueError, match="No player found"):
        upcoming_features(box_scores, out=["Nobody"])
    with pytest.raises(ValueError, match="cannot be out"):
        upcoming_features(box_scores, out=["Star Player"])
