"""Accounts: sign up / in / out, ownership, and saved reports round-trip.

Runs against a throwaway SQLite file, never the real database.
Run: python test_auth.py   (or python -m pytest test_auth.py)
"""
import os
import tempfile

import db as dbm

_TMP = tempfile.mkdtemp()
dbm.init_db("sqlite:///" + os.path.join(_TMP, "test.db"))

from fastapi.testclient import TestClient  # noqa: E402

import accounts  # noqa: E402
import auth  # noqa: E402
import main  # noqa: E402

H = {"X-Requested-With": "biostrike"}
_n = [0]


def _client():
    return TestClient(main.app)


def _signup(c, password="correct horse 1"):
    _n[0] += 1
    email = f"user{_n[0]}@example.com"
    r = c.post("/api/auth/register", json={"email": email, "password": password,
                                           "display_name": f"Player {_n[0]}"}, headers=H)
    assert r.status_code == 200, r.text
    return email


def test_register_login_me_logout():
    c = _client()
    email = _signup(c)
    assert c.get("/api/auth/me").json()["user"]["email"] == email
    athletes = c.get("/api/athletes").json()["athletes"]
    assert len(athletes) == 1, "sign-up creates the user's own player profile"

    assert c.post("/api/auth/logout", headers=H).status_code == 200
    assert c.get("/api/auth/me").json()["user"] is None
    assert c.get("/api/athletes").status_code == 401

    bad = c.post("/api/auth/login", json={"email": email, "password": "wrong password"}, headers=H)
    assert bad.status_code == 401
    ok = c.post("/api/auth/login", json={"email": email.upper(), "password": "correct horse 1"}, headers=H)
    assert ok.status_code == 200 and c.get("/api/auth/me").json()["user"]["email"] == email


def test_password_is_not_stored_in_plain_text():
    c = _client()
    email = _signup(c, password="plaintext-check-99")
    s = dbm.SessionLocal()
    try:
        u = s.query(dbm.User).filter_by(email=email).one()
        assert "plaintext-check-99" not in u.password_hash and u.password_hash.startswith("$argon2")
        tokens = [x.token_hash for x in s.query(dbm.AuthSession).filter_by(user_id=u.id)]
        assert tokens and c.cookies.get(auth.COOKIE) not in tokens, "only the token's hash is stored"
    finally:
        s.close()


def test_duplicate_email_and_short_password_rejected():
    c = _client()
    email = _signup(c)
    dup = c.post("/api/auth/register", json={"email": email, "password": "another pass"}, headers=H)
    assert dup.status_code == 409
    short = c.post("/api/auth/register", json={"email": "new@example.com", "password": "short"}, headers=H)
    assert short.status_code == 400


def test_writes_need_the_csrf_header():
    c = _client()
    _signup(c)
    r = c.post("/api/athletes", json={"name": "No header"})
    assert r.status_code == 403


def test_users_cannot_see_each_others_data():
    a, b = _client(), _client()
    _signup(a); _signup(b)
    a_ath = a.get("/api/athletes").json()["athletes"][0]
    s = dbm.SessionLocal()
    try:
        ua = s.get(dbm.User, s.get(dbm.Athlete, a_ath["id"]).user_id)
        rid = accounts.save_report(s, ua, a_ath["id"], "single", {"phase_report": {}}, {}, "x")
    finally:
        s.close()
    assert a.get(f"/api/reports/{rid}").status_code == 200
    assert b.get(f"/api/reports/{rid}").status_code == 404
    assert b.delete(f"/api/reports/{rid}", headers=H).status_code == 404
    assert b.put(f"/api/athletes/{a_ath['id']}", json={"name": "hijack"}, headers=H).status_code == 404
    assert all(r["id"] != rid for r in b.get("/api/reports").json()["reports"])


def test_profile_edit_and_validation():
    c = _client()
    _signup(c)
    aid = c.get("/api/athletes").json()["athletes"][0]["id"]
    body = {"name": "Sam", "height_m": 1.80, "weight_kg": 77, "handedness": "left",
            "skill_level": "college", "bat_mass_kg": 0.88, "bat_length_m": 0.86, "birth_year": 2008}
    r = c.put(f"/api/athletes/{aid}", json=body, headers=H)
    assert r.status_code == 200 and r.json()["handedness"] == "left" and r.json()["height_m"] == 1.80
    assert c.put(f"/api/athletes/{aid}", json={**body, "weight_kg": 900}, headers=H).status_code == 422
    assert c.put(f"/api/athletes/{aid}", json={**body, "skill_level": "mlb"}, headers=H).status_code == 400
    # Can't delete the last profile; can delete a second one.
    assert c.delete(f"/api/athletes/{aid}", headers=H).status_code == 400
    second = c.post("/api/athletes", json={"name": "Second"}, headers=H).json()["id"]
    assert c.delete(f"/api/athletes/{second}", headers=H).status_code == 200


def test_saved_report_round_trips_unchanged():
    """Trust flags must survive storage: a NOT MEASURED dimension reopens as one."""
    c = _client()
    _signup(c)
    aid = c.get("/api/athletes").json()["athletes"][0]["id"]
    payload = {
        "swing_score": 61.5,
        "metrics": {"estimated_hand_speed_mph": 20.1},
        "mechanics_score": {"score": None, "note": "Not enough reliable measurements."},
        "phase_report": {"swing_score": 61.5, "skill_level": "high_school", "dimensions": {
            "stride_length": {"available": False, "unavailable_reason": "no foot markers"},
            "torso_speed": {"available": True, "value": 880, "low_confidence": True}}},
    }
    s = dbm.SessionLocal()
    try:
        user = s.get(dbm.User, s.get(dbm.Athlete, aid).user_id)
        rid = accounts.save_report(s, user, aid, "single", payload, {"height_m": 1.8}, "trial")
    finally:
        s.close()
    got = c.get(f"/api/reports/{rid}").json()
    assert got["payload"] == payload
    assert got["summary"]["swing_score"] == 61.5 and got["summary"]["mechanics"] is None
    listed = c.get(f"/api/reports?athlete_id={aid}").json()["reports"]
    assert listed[0]["id"] == rid and "payload" not in listed[0]
    p = c.patch(f"/api/reports/{rid}", json={"has_local_video": True}, headers=H)
    assert p.status_code == 200 and p.json()["has_local_video"] is True


def test_guest_upload_saves_nothing():
    c = _client()
    r = c.post("/api/analyze/upload", files={"file": ("x.mot", b"junk")},
               data={"athlete_id": "1"}, headers=H)
    assert r.status_code in (400, 500) and "report_id" not in r.json()


def test_login_rate_limit():
    c = _client()
    email = _signup(c)
    auth._FAILS.clear()
    codes = [c.post("/api/auth/login", json={"email": email, "password": "nope nope"},
                    headers=H).status_code for _ in range(auth.FAIL_LIMIT + 1)]
    assert codes[-1] == 429 and set(codes[:-1]) == {401}
    auth._FAILS.clear()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"✓ {name}")


def test_token_mode_for_the_github_pages_copy():
    """Cross-site page: token in the body (no cookie), then Authorization: Bearer."""
    c = _client()
    _n[0] += 1
    email = f"user{_n[0]}@example.com"
    TH = {**H, "X-Auth-Mode": "token"}
    r = c.post("/api/auth/register", json={"email": email, "password": "correct horse 1"}, headers=TH)
    assert r.status_code == 200, r.text
    tok = r.json().get("token")
    assert tok and auth.COOKIE not in r.cookies, "token mode returns the token, sets no cookie"
    assert c.get("/api/auth/me").json()["user"] is None, "no cookie was set"
    B = {**TH, "Authorization": f"Bearer {tok}"}
    assert c.get("/api/auth/me", headers=B).json()["user"]["email"] == email
    assert c.get("/api/athletes", headers=B).status_code == 200
    assert c.get("/api/athletes", headers={"Authorization": "Bearer nope"}).status_code == 401

    assert c.post("/api/auth/logout", headers=B).status_code == 200
    assert c.get("/api/auth/me", headers=B).json()["user"] is None, "logout ends the token"

    r = c.post("/api/auth/login", json={"email": email, "password": "correct horse 1"}, headers=TH)
    assert r.json().get("token"), "login in token mode returns a token too"
    # Same-origin sign-in is unchanged: a cookie, no token in the body.
    r = c.post("/api/auth/login", json={"email": email, "password": "correct horse 1"}, headers=H)
    assert "token" not in r.json() and r.cookies.get(auth.COOKIE)


def test_cors_allows_the_bearer_header_from_pages():
    c = _client()
    r = c.options("/api/auth/me", headers={
        "Origin": "https://jhayesf-arch.github.io",
        "Access-Control-Request-Method": "GET",
        "Access-Control-Request-Headers": "authorization,x-auth-mode,x-requested-with"})
    assert r.status_code == 200, r.text


def test_batch_summary_averages_mechanics_and_keeps_consistency():
    def swing(a, b, b_status="scored"):
        return {"mechanics_score": {"score": 99, "components": [
            {"key": "a", "weight": 0.6, "status": "scored", "score": a},
            {"key": "b", "weight": 0.4, "status": b_status, "score": b}]}}
    s = accounts._summary("batch", {"average": {"swing_score": 60, "overall_consistency": 81.5},
                                    "swings": [swing(80, 50), swing(40, None, "skipped")]})
    assert s["mechanics"] == 56, "60*0.6 + 50*0.4, not the first swing's score"
    assert s["consistency"] == 81.5
    assert accounts._summary("batch", {"swings": []})["mechanics"] is None
