import pandas as pd
import pytest
import requests

from nba_predictor import download
from nba_predictor.config import CURRENT_SEASON


class FakeResponse:
    def __init__(self, content=b"new", ok=True):
        self.content = content
        self.ok = ok

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError("404")


@pytest.fixture
def calls(monkeypatch):
    urls = []

    def fake_get(url, timeout):
        urls.append(url)
        return FakeResponse()

    monkeypatch.setattr(download.requests, "get", fake_get)
    return urls


def test_finished_season_is_cached(calls, tmp_path):
    download.download_season(2024, tmp_path)
    path = download.download_season(2024, tmp_path)
    assert len(calls) == 1
    assert path.read_bytes() == b"new"


def test_current_season_is_refreshed(calls, tmp_path):
    download.download_season(CURRENT_SEASON, tmp_path)
    download.download_season(CURRENT_SEASON, tmp_path)
    assert len(calls) == 2


def test_failed_download_keeps_the_old_file(monkeypatch, tmp_path):
    path = download.raw_path(tmp_path, 2024)
    path.write_bytes(b"old")
    monkeypatch.setattr(download.requests, "get", lambda url, timeout: FakeResponse(ok=False))
    with pytest.raises(requests.HTTPError):
        download.download_season(2024, tmp_path, force=True)
    assert path.read_bytes() == b"old"


def test_counts_only_baskets_scored_from_a_pass():
    plays = pd.DataFrame(
        [
            (1, "A makes layup (B assists)", True, 10.0),
            (1, "A makes 25-foot three point jumper (C assists)", True, 10.0),
            (1, "A makes driving layup", True, 10.0),
            (1, "B misses jumper", False, 20.0),
            (2, "B makes free throw 1 of 2", True, 20.0),
        ],
        columns=["game_id", "text", "scoring_play", "athlete_id_1"],
    )
    counts = download.count_assisted_baskets(plays)
    assert counts.dropna().values.tolist() == [[1, 10, 2]]
    assert set(counts["game_id"]) == {1, 2}  # game 2 is known, but had no such basket
