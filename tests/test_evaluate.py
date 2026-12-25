import pandas as pd
import pytest

from nba_predictor.baseline import predict_past_games
from nba_predictor.config import SPLITS, TARGETS
from nba_predictor.evaluate import evaluate, score
from nba_predictor.games import clean_games


def test_splits_are_in_time_order_without_overlap():
    assert max(SPLITS["train"]) < min(SPLITS["validation"])
    assert max(SPLITS["validation"]) < min(SPLITS["test"])


def test_score_matches_a_hand_calculation():
    actual = pd.DataFrame({target: [10.0, 10.0] for target in TARGETS})
    predicted = pd.DataFrame({target: [11.0, 17.0] for target in TARGETS})  # errors 1 and 7
    points = score(actual, predicted).loc["points"]
    assert points["MAE"] == 4
    assert points["RMSE"] == 5
    assert points["bias"] == 4


def test_score_rejects_misaligned_or_missing_predictions():
    actual = pd.DataFrame({target: [1.0, 2.0] for target in TARGETS})
    with pytest.raises(ValueError, match="line up"):
        score(actual, actual.iloc[::-1])
    with pytest.raises(ValueError, match="missing values"):
        score(actual, actual.where(actual > 1))


def test_evaluate_scores_only_the_chosen_season_and_uses_earlier_history(make_raw):
    raw = make_raw(
        {"season": 2024, "points": 10.0},
        {"season": 2025, "points": 14.0},
        {"season": 2025, "athlete_id": 2},  # first ever game, so it is skipped
    )
    games = clean_games(raw)
    results, skipped = evaluate(games, predict_past_games(games), [2025])
    count, scores = results["All players"]
    assert (count, skipped) == (1, 1)
    assert scores.loc["points", "MAE"] == 4


def test_rotation_group_ignores_minutes_of_the_game_being_predicted(make_raw):
    raw = make_raw(
        {"athlete_id": 1, "minutes": 30.0},
        {"athlete_id": 2, "minutes": 5.0},
        {"athlete_id": 1, "minutes": 2.0},  # usually plays a lot, injured early
        {"athlete_id": 2, "minutes": 40.0},  # bench player who suddenly played a lot
    )
    games = clean_games(raw)
    results, _ = evaluate(games, predict_past_games(games), [2025])
    assert results["All players"][0] == 2
    assert results["Rotation players (20+ min)"][0] == 1
