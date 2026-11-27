import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from spotdl.console.api_server import (
    Job,
    JobCancelled,
    _resolve_delete_scope,
    _track_downloads,
    api_server,
)
from spotdl.download.downloader import Downloader
from spotdl.utils.config import DOWNLOADER_OPTIONS, WEB_OPTIONS
from spotdl.utils.spotify import SpotifyClient


@pytest.mark.asyncio
async def test_job_tracks_results_from_actual_download_pool():
    downloader = Downloader.__new__(Downloader)
    downloader.semaphore = asyncio.Semaphore(1)
    good, bad = Mock(), Mock(display_name="Unavailable track")
    output = Path("downloaded.mp3")
    worker = AsyncMock(side_effect=[(good, output), (bad, None)])
    downloader.async_search_and_download = worker
    job = Job(id="test", url="playlist", skipped=13)
    _track_downloads(downloader, job)

    assert await downloader.pool_download(good) == (good, output)
    assert await downloader.pool_download(bad) == (bad, None)
    assert (job.downloaded, job.errored, job.skipped) == (1, 1, 13)
    assert job.errored_tracks == ["Unavailable track"]

    job.cancelled = True
    with pytest.raises(JobCancelled):
        await downloader.pool_download(Mock())
    assert worker.await_count == 2


@pytest.mark.parametrize("track_key", ["track", "item"])
def test_delete_playlist_scope_supports_spotify_backends(monkeypatch, track_key):
    urls = [f"https://open.spotify.com/track/{index}" for index in range(2)]
    client = Mock()
    client.playlist_items.return_value = {
        "items": [
            None,
            {track_key: None},
            {track_key: {"external_urls": {"spotify": urls[0]}}},
        ],
        "next": "next-page",
    }
    client.next.return_value = {
        "items": [{track_key: {"external_urls": {"spotify": urls[1]}}}],
        "next": None,
    }
    monkeypatch.setattr(SpotifyClient, "_instance", client)

    assert (
        _resolve_delete_scope("https://open.spotify.com/playlist/test", "playlist")
        == urls
    )


def test_api_server_registers_routes_with_updated_fastapi(monkeypatch):
    run = Mock()
    monkeypatch.setattr("spotdl.console.api_server.uvicorn.run", run)

    api_server(DOWNLOADER_OPTIONS.copy(), WEB_OPTIONS.copy())

    app = run.call_args.args[0]
    paths = app.openapi()["paths"]
    assert {
        "/download",
        "/sync",
        "/enrich",
        "/youtube",
        "/jobs/{job_id}/cancel",
    } <= paths.keys()
