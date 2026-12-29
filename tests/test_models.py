import pandas as pd
import pytest

from nba_predictor.config import TARGETS
from nba_predictor.features import IDEAS, build_features
from nba_predictor.games import clean_games
from nba_predictor.models import MODELS, train_and_predict


@pytest.fixture
def games(make_raw):
    """200 games in a train season and 20 in the next one, for two players."""
    rows = [
        {
            "athlete_id": n % 2,
            "season": 2024 if n < 200 else 2025,
            "points": float(10 + 10 * (n % 2) + n % 7),
            "minutes": float(20 + n % 5),
        }
        for n in range(220)
    ]
    return clean_games(make_raw(*rows))


def test_features_do_not_see_the_game_itself_or_the_future(games):
    ideas = tuple(IDEAS)
    changed = games.copy()
    changed.loc[
        100:, ["points", "minutes", "shot_attempts", "free_throw_attempts", "shots_made"]
    ] = 99.0
    before, after = build_features(games, ideas), build_features(changed, ideas)
    # Games 100 and 101 are the first changed game of each player.
    pd.testing.assert_frame_equal(before.loc[:101], after.loc[:101])
    assert not before.loc[102:].equals(after.loc[102:])


@pytest.mark.parametrize("name", MODELS)
def test_predicts_exactly_the_games_with_history(games, name):
    predictions = train_and_predict(games, name, [2024])
    assert predictions.index.equals(games.index)
    assert predictions.loc[:1].isna().all().all()
    assert predictions.loc[2:, TARGETS].notna().all().all()


@pytest.mark.parametrize("name", MODELS)
def test_training_ignores_results_from_later_seasons(games, name):
    changed = games.copy()
    changed.loc[changed["season"] == 2025, TARGETS] = 99.0
    before = train_and_predict(games, name, [2024])
    after = train_and_predict(changed, name, [2024])
    # Up to the first 2025 game of each player, the features are the same, so a
    # difference would mean that the model learned from 2025 results.
    pd.testing.assert_frame_equal(before.loc[:201], after.loc[:201])
