import pandas as pd
import pytest


@pytest.fixture
def make_raw():
    """Build raw box score rows; each dict overrides the default values."""

    def _make_raw(*rows: dict) -> pd.DataFrame:
        records = []
        for number, row in enumerate(rows):
            record = {
                "game_id": number,
                "season": 2025,
                "season_type": 2,
                "game_date_time": pd.Timestamp("2025-01-01", tz="America/New_York")
                + pd.Timedelta(days=number),
                "athlete_id": 1,
                "athlete_display_name": "Player One",
                "team_id": 7,
                "team_abbreviation": "DEN",
                "opponent_team_abbreviation": "BOS",
                "home_away": "home",
                "starter": True,
                "reason": "COACH'S DECISION",
                "assisted_baskets": 4.0,
                "minutes": 30.0,
                "points": 20.0,
                "rebounds": 10.0,
                "assists": 5.0,
                "field_goals_made": 8.0,
                "field_goals_attempted": 15.0,
                "three_point_field_goals_attempted": 6.0,
                "free_throws_attempted": 3.0,
            }
            records.append(record | row)
        return pd.DataFrame(records)

    return _make_raw
