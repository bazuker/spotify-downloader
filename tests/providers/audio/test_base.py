from unittest.mock import Mock

import pytest

from spotdl.providers.audio.base import AudioProvider, AudioProviderError


@pytest.mark.parametrize("download", [False, True])
def test_download_failure_preserves_details_and_deno_warning(monkeypatch, download):
    provider = AudioProvider()
    error = RuntimeError("Requested format is not available")
    provider.audio_handler = Mock()
    provider.audio_handler.extract_info.side_effect = error
    warn = Mock()
    monkeypatch.setattr("spotdl.providers.audio.base.warn_if_deno_missing", warn)

    with pytest.raises(AudioProviderError, match=str(error)) as caught:
        provider.get_download_metadata("https://example.com/audio", download=download)

    assert caught.value.__cause__ is error
    assert warn.call_count == int(download)
