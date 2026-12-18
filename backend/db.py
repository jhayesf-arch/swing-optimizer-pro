"""Accounts database: users, login sessions, athlete profiles, saved reports.

DATABASE_URL picks the database. Unset, it is a SQLite file in backend/data/
(gitignored: it holds athlete data). On Render, point it at a hosted Postgres:
Render's free disk is wiped on every deploy, so SQLite there loses every account.

Tables are created on startup (create_all). Schema changes after real users
exist need a migration tool (Alembic); until then, add columns only.
"""
import datetime as dt
import os

from sqlalchemy import (JSON, Boolean, DateTime, Float, ForeignKey, Integer, String,
                        Text, create_engine, event)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def utcnow():
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(254), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    display_name: Mapped[str] = mapped_column(String(80), default="")
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)


class AuthSession(Base):
    """One signed-in browser. Only a hash of the cookie token is stored, so a
    leaked database can't be replayed as live sessions."""
    __tablename__ = "sessions"
    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)
    expires_at: Mapped[dt.datetime] = mapped_column(DateTime)


class Athlete(Base):
    """A player profile. Units are SI, as the analysis takes them; the UI
    converts to ft/in, lb, oz."""
    __tablename__ = "athletes"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(80))
    height_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    weight_kg: Mapped[float | None] = mapped_column(Float, nullable=True)
    handedness: Mapped[str | None] = mapped_column(String(8), nullable=True)
    skill_level: Mapped[str] = mapped_column(String(20), default="high_school")
    bat_mass_kg: Mapped[float | None] = mapped_column(Float, nullable=True)
    bat_length_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    birth_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    position: Mapped[str | None] = mapped_column(String(40), nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


class Report(Base):
    """A finished analysis, stored exactly as the API returned it, so trust
    flags (available: False, low confidence) reopen unchanged."""
    __tablename__ = "reports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    athlete_id: Mapped[int] = mapped_column(ForeignKey("athletes.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=utcnow, index=True)
    kind: Mapped[str] = mapped_column(String(10))            # 'single' | 'batch'
    label: Mapped[str] = mapped_column(String(120), default="")
    summary: Mapped[dict] = mapped_column(JSON, default=dict)  # scores for the history list
    inputs: Mapped[dict] = mapped_column(JSON, default=dict)   # height, weight, bat... used
    payload: Mapped[dict] = mapped_column(JSON)
    has_local_video: Mapped[bool] = mapped_column(Boolean, default=False)


engine = None
SessionLocal = sessionmaker(expire_on_commit=False)


def database_url():
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        os.makedirs(DATA_DIR, exist_ok=True)
        return "sqlite:///" + os.path.join(DATA_DIR, "biostrike.db")
    # Hosted Postgres hands out postgres:// URLs; SQLAlchemy wants the driver named.
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


def init_db(url=None):
    """Connect (DATABASE_URL by default) and create any missing tables."""
    global engine
    url = url or database_url()
    kwargs = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_engine(url, **kwargs)
    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _fk_on(conn, _):
            conn.execute("PRAGMA foreign_keys=ON")
    SessionLocal.configure(bind=engine)
    Base.metadata.create_all(engine)
    return engine


def get_db():
    """FastAPI dependency: one session per request."""
    if engine is None:
        init_db()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
