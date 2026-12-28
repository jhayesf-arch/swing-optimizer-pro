"""The upload script survives a dropped connection without saving anything twice."""
import http.client
import io
import os
import sys
import urllib.error

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import upload_history as U  # noqa: E402


@pytest.fixture
def net(monkeypatch):
    calls, script = [], []

    def urlopen(req, timeout=None):
        calls.append(req)
        r = script.pop(0)
        if isinstance(r, Exception):
            raise r
        return io.BytesIO(r)
    monkeypatch.setattr(U.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(U, 'RETRY_WAIT_S', 0)
    return calls, script


def test_a_drop_while_sending_is_retried(net):
    calls, script = net
    script += [urllib.error.URLError(BrokenPipeError(32, 'Broken pipe'))] * 2 + [b'{"ok": true}']
    assert U.Api('http://x').multipart('/a', {'k': 1}, []) == {'ok': True}
    assert len(calls) == 3 and calls[0].data == calls[2].data


def test_gives_up_with_advice(net):
    calls, script = net
    script += [urllib.error.URLError(BrokenPipeError(32, 'Broken pipe'))] * 4
    with pytest.raises(SystemExit, match='only the others'):
        U.Api('http://x').multipart('/a', {}, [])
    assert len(calls) == 4


def test_a_drop_while_waiting_is_never_retried(net):
    calls, script = net
    script += [http.client.RemoteDisconnected('gone')]
    with pytest.raises(SystemExit, match='Check History'):
        U.Api('http://x').multipart('/a', {}, [])
    assert len(calls) == 1
