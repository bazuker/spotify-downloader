from unittest.mock import Mock

import pytest

from spotdl.console.api_server import _resolve_delete_scope, api_server
from spotdl.utils.config import DOWNLOADER_OPTIONS, WEB_OPTIONS
from spotdl.utils.spotify import SpotifyClient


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
