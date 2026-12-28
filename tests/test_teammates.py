import pandas as pd
import pytest

from nba_predictor.config import ROTATION_SIZE
from nba_predictor.games import clean_games


def game(number, rebounds, minutes=None, reason=None):
    """One team's game: rebounds per player id. None means that he stayed on the bench."""
    day = f"2025-01-{number + 1:02d}"
    return [
        {
            "game_id": number,
            "game_date_time": pd.Timestamp(day, tz="America/New_York"),
            "athlete_id": player,
            "rebounds": value,
            "minutes": None if value is None else (minutes or {}).get(player, 30.0),
            "reason": (reason or {}).get(player, "COACH'S DECISION"),
        }
        for player, value in rebounds.items()
    ]


def teammate_rebounds(make_raw, *games):
    clean = clean_games(make_raw(*(row for rows in games for row in rows)))
    return clean.set_index(["game_id", "player_id"])["teammate_rebounds"]


def test_sums_the_teammates_averages_without_himself(make_raw):
    result = teammate_rebounds(
        make_raw, game(0, {1: 10.0, 2: 4.0, 3: 1.0}), game(1, {1: 0.0, 2: 0.0, 3: 0.0})
    )
    assert result[1].to_dict() == {1: 5, 2: 11, 3: 14}


def test_result_of_the_game_itself_is_not_used(make_raw):
    first = game(0, {1: 10.0, 2: 4.0})
    quiet = teammate_rebounds(make_raw, first, game(1, {1: 1.0, 2: 1.0}))
    busy = teammate_rebounds(make_raw, first, game(1, {1: 20.0, 2: 20.0}, minutes={2: 5.0}))
    assert quiet.to_dict() == busy.to_dict()


def test_available_teammate_counts_even_if_he_stays_on_the_bench(make_raw):
    first = game(0, {1: 10.0, 2: 4.0})
    assert teammate_rebounds(make_raw, first, game(1, {1: 1.0, 2: None}))[1, 1] == 4


def test_injured_teammate_does_not_count(make_raw):
    second = game(1, {1: 1.0, 2: None}, reason={2: "LEFT ANKLE SPRAIN"})
    assert teammate_rebounds(make_raw, game(0, {1: 10.0, 2: 4.0}), second)[1, 1] == 0


def test_average_survives_a_game_on_the_bench(make_raw):
    result = teammate_rebounds(
        make_raw,
        game(0, {1: 10.0, 2: 4.0}),
        game(1, {1: 1.0, 2: None}),
        game(2, {1: 1.0, 2: 1.0}),
    )
    assert result[2, 1] == 4


@pytest.mark.parametrize("player", [0, ROTATION_SIZE + 1])
def test_only_the_expected_rotation_counts(make_raw, player):
    """Ten players: the one with the fewest minutes is outside everyone's rotation."""
    players = range(ROTATION_SIZE + 2)
    minutes = {p: 30.0 - p for p in players}
    result = teammate_rebounds(
        make_raw,
        game(0, dict.fromkeys(players, 1.0), minutes),
        game(1, dict.fromkeys(players, 0.0)),
    )
    assert result[1, player] == ROTATION_SIZE


def test_assisted_baskets_of_teammates_come_from_earlier_games(make_raw):
    rows = game(0, {1: 0.0, 2: 0.0}) + game(1, {1: 0.0, 2: 0.0})
    for row, baskets in zip(rows, [1.0, 5.0, 9.0, 9.0], strict=True):
        row["assisted_baskets"] = baskets
    clean = clean_games(make_raw(*rows))
    assert clean["teammate_assisted_baskets"].tolist() == [0, 0, 5, 1]
