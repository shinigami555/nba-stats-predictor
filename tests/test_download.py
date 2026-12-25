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
