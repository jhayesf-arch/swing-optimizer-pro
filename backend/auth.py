"""Sign up, sign in, sign out.

- Passwords: argon2id (argon2-cffi). Never stored or logged in plain text.
- Sessions: a random token in an HttpOnly cookie; the database keeps only its
  SHA-256, so a leaked database can't be replayed as live logins.
- Cookie is SameSite=Lax (browsers don't attach it to cross-site POSTs) and
  Secure whenever the request came in over https (Render terminates TLS and
  sets X-Forwarded-Proto).
- Writes also require an X-Requested-With header, which a plain cross-site
  form can't set: a second CSRF guard on top of SameSite.
- The GitHub Pages copy of the site is on another domain, where Safari and
  other browsers block the API's cookie. It asks for the token in the response
  instead (X-Auth-Mode: token) and sends it back as Authorization: Bearer. A
  header the page sets itself can't be forged by another site, so these
  requests need no CSRF guard beyond it.
- Sign-in failures are rate-limited per IP and per email, in memory. Fine for
  one server process; move it to the database or Redis when scaling out.
"""
import datetime as dt
import hashlib
import re
import secrets
import time
from collections import defaultdict, deque

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from db import Athlete, AuthSession, User, get_db, utcnow

router = APIRouter(prefix="/api/auth", tags=["auth"])

COOKIE = "bs_session"
SESSION_DAYS = 30
CSRF_HEADER = "x-requested-with"
TOKEN_MODE_HEADER = "x-auth-mode"
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD = 8

_hasher = PasswordHasher()
# A real hash to verify against when the email doesn't exist, so a wrong email
# takes as long as a wrong password and can't be used to find accounts.
_DUMMY_HASH = _hasher.hash("not-a-real-password")

_FAILS = defaultdict(deque)          # key -> timestamps of recent failures
FAIL_WINDOW_S = 15 * 60
FAIL_LIMIT = 8


# ── helpers ──────────────────────────────────────────────────────────────────
def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _is_https(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto", request.url.scheme)
    return proto.split(",")[0].strip() == "https"


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "?")


def _too_many(keys) -> bool:
    now = time.monotonic()
    for k in keys:
        q = _FAILS[k]
        while q and now - q[0] > FAIL_WINDOW_S:
            q.popleft()
        if len(q) >= FAIL_LIMIT:
            return True
    return False


def _note_failure(keys):
    now = time.monotonic()
    for k in keys:
        _FAILS[k].append(now)


def require_csrf_header(request: Request):
    """Dependency for every write: the page's own fetch() sets this header."""
    if not request.headers.get(CSRF_HEADER):
        raise HTTPException(status_code=403, detail="Please reload the page and try again.")


def _start_session(db: Session, user: User, request: Request, response: Response):
    token = secrets.token_urlsafe(32)
    db.add(AuthSession(token_hash=_hash_token(token), user_id=user.id,
                       expires_at=utcnow() + dt.timedelta(days=SESSION_DAYS)))
    db.commit()
    if request.headers.get(TOKEN_MODE_HEADER) == "token":
        return token          # cross-site page: it keeps the token itself
    response.set_cookie(COOKIE, token, max_age=SESSION_DAYS * 86400, httponly=True,
                        samesite="lax", secure=_is_https(request), path="/")
    return None


def _request_token(request: Request):
    """The session token from Authorization: Bearer, else the cookie."""
    h = request.headers.get("authorization", "")
    if h[:7].lower() == "bearer " and h[7:].strip():
        return h[7:].strip()
    return request.cookies.get(COOKIE)


def _login_response(user: User, token):
    out = {"user": user_json(user)}
    if token:
        out["token"] = token
    return out


def user_json(user: User):
    return {"id": user.id, "email": user.email, "display_name": user.display_name}


# ── dependencies used by other routers ───────────────────────────────────────
def optional_user(request: Request, db: Session = Depends(get_db)):
    token = _request_token(request)
    if not token:
        return None
    sess = db.get(AuthSession, _hash_token(token))
    if not sess:
        return None
    if sess.expires_at < utcnow():
        db.delete(sess)
        db.commit()
        return None
    return db.get(User, sess.user_id)


def require_user(user=Depends(optional_user)):
    if user is None:
        raise HTTPException(status_code=401, detail="Please sign in.")
    return user


# ── routes ───────────────────────────────────────────────────────────────────
class RegisterIn(BaseModel):
    email: str
    password: str
    display_name: str = ""


class LoginIn(BaseModel):
    email: str
    password: str


@router.post("/register", dependencies=[Depends(require_csrf_header)])
def register(body: RegisterIn, request: Request, response: Response,
             db: Session = Depends(get_db)):
    email = body.email.strip().lower()
    name = body.display_name.strip()[:80]
    if not EMAIL_RE.match(email) or len(email) > 254:
        raise HTTPException(status_code=400, detail="Enter a valid email address.")
    if len(body.password) < MIN_PASSWORD:
        raise HTTPException(status_code=400,
                            detail=f"Use a password of at least {MIN_PASSWORD} characters.")
    if len(body.password) > 1024:
        raise HTTPException(status_code=400, detail="That password is too long.")
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(status_code=409, detail="An account with that email already exists. Sign in instead.")
    user = User(email=email, password_hash=_hasher.hash(body.password),
                display_name=name or email.split("@")[0])
    db.add(user)
    db.flush()
    # Every account starts with one player profile: the person who signed up.
    # Coaches and parents add more from the Profile page.
    db.add(Athlete(user_id=user.id, name=user.display_name))
    db.commit()
    return _login_response(user, _start_session(db, user, request, response))


@router.post("/login", dependencies=[Depends(require_csrf_header)])
def login(body: LoginIn, request: Request, response: Response, db: Session = Depends(get_db)):
    email = body.email.strip().lower()
    keys = ("ip:" + _client_ip(request), "email:" + email)
    if _too_many(keys):
        raise HTTPException(status_code=429,
                            detail="Too many sign-in attempts. Wait a few minutes and try again.")
    user = db.scalar(select(User).where(User.email == email))
    try:
        _hasher.verify(user.password_hash if user else _DUMMY_HASH, body.password)
        ok = user is not None
    except (VerificationError, InvalidHashError):
        ok = False
    if not ok:
        _note_failure(keys)
        raise HTTPException(status_code=401, detail="Email or password is incorrect.")
    if _hasher.check_needs_rehash(user.password_hash):
        user.password_hash = _hasher.hash(body.password)
        db.commit()
    return _login_response(user, _start_session(db, user, request, response))


@router.post("/logout", dependencies=[Depends(require_csrf_header)])
def logout(request: Request, response: Response, db: Session = Depends(get_db)):
    token = _request_token(request)
    if token:
        db.execute(delete(AuthSession).where(AuthSession.token_hash == _hash_token(token)))
        db.commit()
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}


@router.get("/me")
def me(user=Depends(optional_user)):
    return {"user": user_json(user) if user else None}
