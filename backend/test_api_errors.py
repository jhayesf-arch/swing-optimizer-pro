"""Upload errors are plain language and leave nothing behind in tmp/.

Run: python test_api_errors.py   (or python -m pytest test_api_errors.py)
"""
import os

from fastapi.testclient import TestClient

import main

client = TestClient(main.app)
LEAKS = ('Traceback', '.py', 'Error:', 'Exception', 'OPENSIM', 'COACH_', 'HTTP ')


def _tmp_files():
    return {f for f in os.listdir(main.TMP_DIR) if not f.endswith('.log')}


def _assert_friendly(msg):
    assert msg and isinstance(msg, str)
    for bad in LEAKS:
        assert bad not in msg, f'{bad!r} leaked into user message: {msg!r}'


def test_wrong_file_type_is_friendly():
    r = client.post('/api/analyze/upload', files={'file': ('swing.txt', b'hello')})
    assert r.status_code == 400
    _assert_friendly(r.json()['error'])


def test_garbage_mot_is_friendly_and_cleaned_up():
    before = _tmp_files()
    r = client.post('/api/analyze/upload',
                    files={'file': ('../../evil.mot', b'not a motion file at all')})
    assert r.status_code in (400, 500)
    _assert_friendly(r.json()['error'])
    assert _tmp_files() == before, 'upload left files in tmp/'
    assert not os.path.exists(os.path.join(main.TMP_DIR, '..', '..', 'evil.mot'))


def test_batch_garbage_is_friendly_and_cleaned_up():
    before = _tmp_files()
    r = client.post('/api/analyze/batch', files=[
        ('files', ('a.mot', b'junk')), ('trc_files', ('a.trc', b'junk'))])
    assert r.status_code in (400, 500)
    body = r.json()
    _assert_friendly(body['error'])
    for e in body.get('errors', []):
        _assert_friendly(e['error'])
    assert _tmp_files() == before


def test_coach_status_has_no_setup_detail():
    s = client.get('/api/coach/status').json()
    assert set(s) == {'enabled', 'reason'}
    if not s['enabled']:
        _assert_friendly(s['reason'])


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(f'✓ {name}')
