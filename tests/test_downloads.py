"""Downloads of programs and model weights (`cellacdc.myutils.downloads`)."""
import pytest
import requests

from cellacdc.myutils import downloads

pytestmark = pytest.mark.models


class _ErrorPage:
    def raise_for_status(self):
        raise requests.HTTPError('404 Client Error: Not Found')

    def iter_content(self, chunk_size):
        return iter([b'<html>Not Found</html>'])


def test_download_url_checks_certificate_and_status(tmp_path, monkeypatch):
    """No `verify=False`, and an error page is not saved as the file
    (#1350 item 3)."""
    calls = []

    def fake_get(url, **kwargs):
        calls.append(kwargs)
        return _ErrorPage()

    monkeypatch.setattr(downloads.requests, 'get', fake_get)
    dst = tmp_path / 'ffmpeg.zip'

    with pytest.raises(requests.HTTPError):
        downloads.download_url(
            'https://example.org/ffmpeg.zip', str(dst), verbose=False
        )
    assert calls[0].get('verify', True) is True
    assert not dst.exists()
