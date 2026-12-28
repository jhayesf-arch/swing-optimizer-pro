"""Player profiles and saved reports, always scoped to the signed-in user.

Every lookup filters by user_id, so one account can never read or change
another's athletes or reports. A missing or foreign id is the same 404.
"""
import datetime as dt
import math
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from auth import require_csrf_header, require_user, user_json
from db import Athlete, Report, User, get_db

router = APIRouter(prefix="/api", tags=["accounts"])

SKILL_LEVELS = ("youth", "high_school", "college", "professional")
_write = [Depends(require_csrf_header)]


# ── athletes ─────────────────────────────────────────────────────────────────
class AthleteIn(BaseModel):
    # Ranges are sanity bounds for typos (a weight entered in kg as lb), not
    # judgments about the athlete.
    name: str = Field(min_length=1, max_length=80)
    height_m: Optional[float] = Field(None, ge=1.0, le=2.3)
    weight_kg: Optional[float] = Field(None, ge=20, le=200)
    handedness: Optional[str] = None
    skill_level: str = "high_school"
    bat_mass_kg: Optional[float] = Field(None, ge=0.3, le=1.5)
    bat_length_m: Optional[float] = Field(None, ge=0.5, le=1.0)
    birth_year: Optional[int] = Field(None, ge=1940, le=dt.date.today().year)
    position: Optional[str] = Field(None, max_length=40)
    notes: Optional[str] = Field(None, max_length=2000)


def athlete_json(a: Athlete):
    return {"id": a.id, "name": a.name, "height_m": a.height_m, "weight_kg": a.weight_kg,
            "handedness": a.handedness, "skill_level": a.skill_level,
            "bat_mass_kg": a.bat_mass_kg, "bat_length_m": a.bat_length_m,
            "birth_year": a.birth_year, "position": a.position, "notes": a.notes,
            "updated_at": a.updated_at.isoformat() + "Z" if a.updated_at else None}


def _apply(a: Athlete, body: AthleteIn):
    if body.handedness not in (None, "", "right", "left"):
        raise HTTPException(status_code=400, detail="Bats must be right or left.")
    if body.skill_level not in SKILL_LEVELS:
        raise HTTPException(status_code=400, detail="Choose a skill level.")
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Enter the player's name.")
    for k, v in body.model_dump().items():
        if isinstance(v, str):
            v = v.strip() or None
        setattr(a, k, v)
    a.name = name


def get_athlete(db: Session, user: User, athlete_id: int) -> Athlete:
    a = db.scalar(select(Athlete).where(Athlete.id == athlete_id, Athlete.user_id == user.id))
    if not a:
        raise HTTPException(status_code=404, detail="That player profile wasn't found.")
    return a


@router.get("/athletes")
def list_athletes(user=Depends(require_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(Athlete).where(Athlete.user_id == user.id).order_by(Athlete.id))
    return {"user": user_json(user), "athletes": [athlete_json(a) for a in rows]}


@router.post("/athletes", dependencies=_write)
def create_athlete(body: AthleteIn, user=Depends(require_user), db: Session = Depends(get_db)):
    a = Athlete(user_id=user.id, name=body.name)
    _apply(a, body)
    db.add(a)
    db.commit()
    return athlete_json(a)


@router.put("/athletes/{athlete_id}", dependencies=_write)
def update_athlete(athlete_id: int, body: AthleteIn, user=Depends(require_user),
                   db: Session = Depends(get_db)):
    a = get_athlete(db, user, athlete_id)
    _apply(a, body)
    db.commit()
    return athlete_json(a)


@router.delete("/athletes/{athlete_id}", dependencies=_write)
def delete_athlete(athlete_id: int, user=Depends(require_user), db: Session = Depends(get_db)):
    a = get_athlete(db, user, athlete_id)
    if db.scalar(select(Athlete.id).where(Athlete.user_id == user.id, Athlete.id != a.id)) is None:
        raise HTTPException(status_code=400, detail="Keep at least one player profile.")
    for r in db.scalars(select(Report).where(Report.athlete_id == a.id)):
        db.delete(r)
    db.delete(a)
    db.commit()
    return {"ok": True}


class AccountIn(BaseModel):
    display_name: str = Field(min_length=1, max_length=80)


@router.put("/account", dependencies=_write)
def update_account(body: AccountIn, user=Depends(require_user), db: Session = Depends(get_db)):
    user.display_name = body.display_name.strip()
    db.commit()
    return {"user": user_json(user)}


# ── reports ──────────────────────────────────────────────────────────────────
def _average_mechanics(swings: list):
    """Mechanics score of an averaged report: each part averaged over the swings
    that scored it, then weighted. Same rule as averageMechanics() in app.js, so
    History and the opened report show the same number."""
    ms = [s["mechanics_score"] for s in swings if s.get("mechanics_score")]
    if not ms:
        return None
    total = used = acc = 0.0
    for part in ms[0].get("components") or []:
        total += part["weight"]
        scores = [c.get("score") or 0 for m in ms for c in m.get("components") or []
                  if c["key"] == part["key"] and c.get("status") == "scored"]
        if scores:
            used += part["weight"]
            acc += math.floor(sum(scores) / len(scores) * 10 + 0.5) / 10 * part["weight"]
    if not used or used / total < 0.5:
        return None
    return math.floor(acc / used + 0.5)


def _summary(kind: str, payload: dict) -> dict:
    """The few numbers the history list shows, read from the report as-is."""
    if kind == "batch":
        avg = payload.get("average") or {}
        return {"swing_score": avg.get("swing_score"), "n_swings": payload.get("n_swings"),
                "skill_level": payload.get("skill_level"),
                "score_note": avg.get("score_note"),
                "mechanics": None if avg.get("score_note") else _average_mechanics(payload.get("swings") or []),
                "consistency": avg.get("overall_consistency"),
                "variation": avg.get("variation"),
                "hand_speed_mph": (payload.get("average_metrics") or {}).get("estimated_hand_speed_mph")}
    pr = payload.get("phase_report") or {}
    return {"swing_score": pr.get("swing_score", payload.get("swing_score")), "n_swings": 1,
            "skill_level": pr.get("skill_level"),
            "mechanics": (payload.get("mechanics_score") or {}).get("score"),
            "hand_speed_mph": (payload.get("metrics") or {}).get("estimated_hand_speed_mph")}


def save_report(db: Session, user: User, athlete_id: int, kind: str, payload: dict,
                inputs: dict, label: str = "") -> int:
    get_athlete(db, user, athlete_id)
    r = Report(user_id=user.id, athlete_id=athlete_id, kind=kind, label=label[:120],
               summary=_summary(kind, payload), inputs=inputs, payload=payload)
    db.add(r)
    db.commit()
    return r.id


def report_meta(r: Report):
    return {"id": r.id, "athlete_id": r.athlete_id, "kind": r.kind, "label": r.label,
            "created_at": r.created_at.isoformat() + "Z", "summary": r.summary,
            "inputs": r.inputs, "has_local_video": r.has_local_video}


def _get_report(db, user, report_id) -> Report:
    r = db.scalar(select(Report).where(Report.id == report_id, Report.user_id == user.id))
    if not r:
        raise HTTPException(status_code=404, detail="That report wasn't found.")
    return r


@router.get("/reports")
def list_reports(athlete_id: Optional[int] = None, user=Depends(require_user),
                 db: Session = Depends(get_db)):
    q = select(Report).where(Report.user_id == user.id)
    if athlete_id is not None:
        q = q.where(Report.athlete_id == athlete_id)
    rows = db.scalars(q.order_by(Report.created_at.desc()).limit(200))
    return {"reports": [report_meta(r) for r in rows]}


@router.get("/reports/{report_id}")
def get_report(report_id: int, user=Depends(require_user), db: Session = Depends(get_db)):
    r = _get_report(db, user, report_id)
    return {**report_meta(r), "payload": r.payload}


class ReportPatch(BaseModel):
    label: Optional[str] = Field(None, max_length=120)
    # Whether a swing video was kept on the device that ran it (the video
    # itself, and any contact-mark offset, live only in that browser).
    has_local_video: Optional[bool] = None


@router.patch("/reports/{report_id}", dependencies=_write)
def patch_report(report_id: int, body: ReportPatch, user=Depends(require_user),
                 db: Session = Depends(get_db)):
    r = _get_report(db, user, report_id)
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(r, k, v)
    db.commit()
    return report_meta(r)


@router.delete("/reports/{report_id}", dependencies=_write)
def delete_report(report_id: int, user=Depends(require_user), db: Session = Depends(get_db)):
    db.delete(_get_report(db, user, report_id))
    db.commit()
    return {"ok": True}
