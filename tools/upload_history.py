#!/usr/bin/env python3
"""Upload swing files from a folder on your computer into your Biostrike account,
so each player's reports show up in History on the dashboard.

Layout: one folder per player, named after the player. Anything inside works:
an OpenCap session download, or loose .mot/.trc/.osim files.

    Swings/
      Joe Smith/
        player.json            (optional, see below)
        OpenCapData_.../       (a session download: one History entry)
        2026-11-05/            (or loose files: one History entry per folder)
      Mason/
        ...

player.json (optional; anything missing keeps the profile's current value):
    {"name": "Joe Smith", "height_in": 70, "weight_lb": 175, "bats": "right",
     "bat_in": 33, "bat_oz": 30, "level": "high_school", "birth_year": 2009}
Metric works too: "height_m": 1.83, "weight_kg": 80. "name" sets the profile's
name (and matches an existing profile with that name); otherwise it's the folder's.
level: youth, high_school, college or professional.

Run:
    python3 upload_history.py ~/Desktop/Swings --email you@example.com --dry-run
    python3 upload_history.py ~/Desktop/Swings --email you@example.com

--combine sends all of a player's sessions as one upload, so History gets one
entry averaged over every swing (the body model of the first session is used).

When the folders are full OpenCap downloads (with Videos/), the hips are also read
from the swing videos, on this computer: only the resulting numbers are uploaded,
never the video. It needs a copy of the whole project (this file uses ../backend)
and: pip install opencv-python-headless numpy scipy pandas. --no-videos skips it.
One phone must stand across the plate, about 25 degrees toward the catcher (16-36
works). Other swings keep their other numbers but get no hip numbers or score. Left-handers are read as the
mirrored right-hander.

Or point it straight at session folders with --sessions. The player is the
folder name without a trailing number, so Brett-1 and Brett-2 are both Brett:
    python3 upload_history.py --sessions ~/Desktop/Brett-1 ~/Desktop/Brett-2 \
        --email you@example.com --dry-run
A player.json inside a session folder sets that player's profile.

It asks for your password (or reads BIOSTRIKE_PASSWORD). Nothing to install:
standard Python 3 only. The server analyzes each session exactly as the
website does and saves it to that player's History.
"""
import argparse
import getpass
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import uuid

RETRY_WAIT_S = 10
DEFAULT_API = "https://swing-optimizer-pro.onrender.com"
IN, LB, OZ = 0.0254, 0.453592, 0.0283495


class Api:
    def __init__(self, base):
        self.base = base.rstrip("/")
        self.token = None

    def _headers(self, extra=None):
        h = {"X-Requested-With": "biostrike", "X-Auth-Mode": "token"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        h.update(extra or {})
        return h

    def _send(self, method, path, data=None, ctype=None, timeout=120, tries=4):
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers=self._headers({"Content-Type": ctype} if ctype else None))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e:
            try:
                body = json.loads(e.read())
                detail = body.get("detail") or body.get("error")
            except Exception:
                detail = None
            raise SystemExit(f"{method} {path} failed ({e.code}): {detail or e.reason}")
        except urllib.error.URLError as e:
            # Raised only while connecting or sending, so the server never got the whole
            # request and trying again can't save a report twice.
            if tries <= 1:
                raise SystemExit(f"\nThe connection to the server kept dropping ({e.reason}). Players already marked "
                                 "\"saved to History\" are done; run the command again with only the others.")
            print("connection dropped, trying again...", end=" ", flush=True)
            time.sleep(RETRY_WAIT_S)
            return self._send(method, path, data, ctype, timeout, tries - 1)
        except (ConnectionError, http.client.HTTPException) as e:
            # Lost while waiting for the answer: the server may have finished the job.
            raise SystemExit(f"\nThe connection was lost while waiting for the result ({type(e).__name__}). Check History: "
                             "if this player's report is there it is done, otherwise run the command again.")

    def json(self, method, path, body=None, timeout=120):
        data = json.dumps(body).encode() if body is not None else None
        return self._send(method, path, data, "application/json" if data else None, timeout)

    def multipart(self, path, fields, files, timeout=900):
        boundary = uuid.uuid4().hex
        out = []
        for k, v in fields.items():
            if v is None:
                continue
            out += [f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()]
        for item in files:
            field, path_ = item[0], item[1]
            name = (item[2] if len(item) > 2 else os.path.basename(path_)).replace('"', "")
            out += [f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; "
                    f"filename=\"{name}\"\r\nContent-Type: application/octet-stream\r\n\r\n".encode(),
                    open(path_, "rb").read(), b"\r\n"]
        out.append(f"--{boundary}--\r\n".encode())
        return self._send("POST", path, b"".join(out), f"multipart/form-data; boundary={boundary}", timeout)


def find_sessions(player_dir):
    """Group a player's files into sessions: an OpenCap download (the folder
    holding OpenSimData/MarkerData) is one session; loose files group by folder."""
    sessions = {}
    for root, dirs, names in os.walk(player_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for n in names:
            ext = os.path.splitext(n)[1].lower()
            if ext not in (".mot", ".trc", ".osim"):
                continue
            path = os.path.join(root, n)
            key = root
            parts = os.path.relpath(root, player_dir).split(os.sep)
            for marker in ("OpenSimData", "MarkerData"):
                if marker in parts:
                    key = os.path.join(player_dir, *parts[:parts.index(marker)])
                    break
            s = sessions.setdefault(key, {"mot": [], "trc": [], "osim": []})
            s[ext[1:]].append(path)
    # OpenCap's Kinematics folder also holds the static trial; it isn't a swing.
    for s in sessions.values():
        s["mot"] = sorted(p for p in s["mot"] if "static" not in os.path.basename(p).lower())
        s["trc"] = sorted(p for p in s["trc"] if "static" not in os.path.basename(p).lower())
    return {k: v for k, v in sorted(sessions.items()) if v["mot"]}


def profile_from_json(name, path, current):
    p = {}
    if os.path.exists(path):
        with open(path) as fh:
            p = json.load(fh)
    body = {k: current.get(k) for k in ("height_m", "weight_kg", "handedness", "skill_level",
                                         "bat_mass_kg", "bat_length_m", "birth_year", "position", "notes")}
    body["name"] = name
    body["skill_level"] = body.get("skill_level") or "high_school"
    if "height_m" in p: body["height_m"] = round(float(p["height_m"]), 4)
    if "weight_kg" in p: body["weight_kg"] = round(float(p["weight_kg"]), 2)
    if "birth_year" in p: body["birth_year"] = int(p["birth_year"])
    if "height_in" in p: body["height_m"] = round(p["height_in"] * IN, 4)
    if "weight_lb" in p: body["weight_kg"] = round(p["weight_lb"] * LB, 2)
    if "bat_in" in p: body["bat_length_m"] = round(p["bat_in"] * IN, 4)
    if "bat_oz" in p: body["bat_mass_kg"] = round(p["bat_oz"] * OZ, 4)
    if "bats" in p: body["handedness"] = p["bats"]
    if "level" in p: body["skill_level"] = p["level"]
    return body


def _read_hips(job):
    """One swing's hip turn from its video. Runs in a worker process."""
    stem, trc, cams, handedness = job
    import contextlib
    import io
    import hip_video
    from analyzer import RefinedHittingOptimizer
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            markers = RefinedHittingOptimizer(80, 1.8).load_trc_file(trc)
        return stem, hip_video.measure(markers, cams, handedness), None
    except hip_video.NotMeasured as e:
        return stem, None, str(e)
    except Exception as e:                      # one odd file must not stop an upload
        return stem, None, f"could not be read ({type(e).__name__})"


def hip_jobs(session_dir, files, names, handedness):
    """Swings of one session that have a video, tracking files and markers."""
    import hip_video
    trials = hip_video.find_trials(session_dir)
    trc = {os.path.splitext(os.path.basename(f))[0]: f for f in files["trc"]}
    jobs = []
    for mot in files["mot"]:
        stem = os.path.splitext(os.path.basename(mot))[0]
        if stem in trials and stem in trc:
            sent = os.path.splitext(names.get(mot, os.path.basename(mot)))[0]
            jobs.append((sent, trc[stem], trials[stem], handedness))
    return jobs


def setup_videos(sessions):
    """True if there are videos to read and this computer can read them."""
    if not any(os.path.isdir(os.path.join(root, d)) and d == "Videos"
               for k in sessions for root, dirs, _ in os.walk(k) for d in dirs):
        return False
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
    try:
        import cv2          # noqa: F401
        import hip_video    # noqa: F401
    except ImportError as e:
        raise SystemExit(
            f"\nThese folders have swing videos, but this computer can't read them yet (missing: {e.name}).\n"
            "Run:  pip install opencv-python-headless numpy scipy pandas\n"
            "and use the script from a full copy of the project. Or add --no-videos to upload without them.")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", nargs="+",
                    help="the folder holding one sub-folder per player (or, with --sessions, session folders)")
    ap.add_argument("--sessions", action="store_true",
                    help="each folder given is one player's session; the player is its name without a trailing -1, -2...")
    ap.add_argument("--email", required=True)
    ap.add_argument("--api", default=os.environ.get("BIOSTRIKE_API", DEFAULT_API))
    ap.add_argument("--dry-run", action="store_true", help="list what would be uploaded, then stop")
    ap.add_argument("--no-videos", action="store_true", help="don't read the hips from the swing videos")
    ap.add_argument("--combine", action="store_true",
                    help="send all of a player's sessions as one upload: one History entry averaged over every swing")
    a = ap.parse_args()

    # plan: player name -> {"sessions": {path: files}, "json": player.json path or None}
    plan = {}
    def add(player, sessions, json_dirs):
        e = plan.setdefault(player, {"sessions": {}, "json": None})
        e["sessions"].update(sessions)
        for d in json_dirs:
            if e["json"] is None and os.path.exists(os.path.join(d, "player.json")):
                e["json"] = os.path.join(d, "player.json")
    if a.sessions:
        for f in a.folders:
            f = os.path.abspath(os.path.expanduser(f)).rstrip(os.sep)
            if not os.path.isdir(f):
                raise SystemExit(f"Not a folder: {f}")
            player = re.sub(r"[\s_-]*\d+$", "", os.path.basename(f)).strip() or os.path.basename(f)
            add(player, find_sessions(f), [f])
    else:
        if len(a.folders) != 1:
            raise SystemExit("Give one folder of player folders, or use --sessions for several folders.")
        root = os.path.expanduser(a.folders[0])
        for p in sorted(d for d in os.listdir(root)
                        if os.path.isdir(os.path.join(root, d)) and not d.startswith(".")):
            add(p, find_sessions(os.path.join(root, p)), [os.path.join(root, p)])
    # A player.json "name" renames the player (Brett-1, Brett-2 -> "Brett Engles").
    named = {}
    for p, e in plan.items():
        n = p
        if e["json"]:
            with open(e["json"]) as fh:
                n = (json.load(fh).get("name") or p).strip() or p
        t = named.setdefault(n, {"sessions": {}, "json": None})
        t["sessions"].update(e["sessions"])
        t["json"] = t["json"] or e["json"]
    plan = sorted((p, e) for p, e in named.items() if e["sessions"])
    if not plan:
        raise SystemExit("No .mot files found in " + ", ".join(a.folders))

    def label_of(path):
        # the session folder's name, plus its parent's when it's a generic OpenCap name
        base = os.path.basename(path)
        parent = os.path.basename(os.path.dirname(path))
        return f"{parent} / {base}" if base.lower().startswith("opencapdata") and parent else base

    for p, e in plan:
        print(f"{p}: {len(e['sessions'])} session(s)"
              f"{', profile from ' + e['json'] if e['json'] else ', no player.json (default size and bat)'}")
        for k, s in e["sessions"].items():
            print(f"   {label_of(k)}: {len(s['mot'])} swing(s), {len(s['trc'])} marker file(s)"
                  f"{', body model' if s['osim'] else ''}")
    videos = not a.no_videos and setup_videos([k for _, e in plan for k in e["sessions"]])
    print("\nHips will be read from the swing videos on this computer (the videos are not uploaded)."
          if videos else "\nNo swing videos will be read.")
    if a.dry_run:
        return

    api = Api(a.api)
    print(f"\nWaking the server at {api.base} (can take a minute)...")
    api.json("GET", "/api/health", timeout=180)
    password = os.environ.get("BIOSTRIKE_PASSWORD") or getpass.getpass(f"Password for {a.email}: ")
    api.token = api.json("POST", "/api/auth/login", {"email": a.email, "password": password}).get("token")
    if not api.token:
        raise SystemExit("The server didn't return a sign-in token. Is the latest version deployed on Render?")

    existing = {x["name"].strip().lower(): x for x in api.json("GET", "/api/athletes")["athletes"]}
    for name, e in plan:
        sessions = e["sessions"]
        cur = existing.get(name.strip().lower())
        body = profile_from_json(name, e["json"] or "", cur or {})
        ath = (api.json("PUT", f"/api/athletes/{cur['id']}", body) if cur
               else api.json("POST", "/api/athletes", body))
        print(f"\n{name} (profile {'updated' if cur else 'created'})")
        hips, tried = {}, []
        def read_hips(key, s, names):
            jobs = hip_jobs(key, s, names, ath.get("handedness")) if videos else []
            if not jobs:
                return
            tried.append(key)
            print(f"   {label_of(key)}: reading {len(jobs)} video(s)...", end=" ", flush=True)
            from concurrent.futures import ProcessPoolExecutor
            why = {}
            with ProcessPoolExecutor(max(1, min(4, (os.cpu_count() or 2) - 1))) as pool:
                for stem, got, reason in pool.map(_read_hips, jobs):
                    if got:
                        hips[stem] = got
                    else:
                        why[reason] = why.get(reason, 0) + 1
            if not ath.get("handedness") and hips:
                import hip_video
                odd = hip_video.agree_on_side(hips)
                if odd:
                    why["it turned the other way from the rest"] = odd
            print(f"{len(jobs) - sum(why.values())} read" + "".join(f"; {n} not: {r}" for r, n in why.items()))
        if a.combine and len(sessions) > 1:
            # One batch over every session. Files get the session as a prefix so two
            # sessions' swing_1.mot don't collide, and each .trc still pairs with its .mot.
            merged = {"mot": [], "trc": [], "osim": [], "names": {}}
            for key, s in sessions.items():
                tag = re.sub(r"[^A-Za-z0-9]+", "_", label_of(key)).strip("_")
                for kind in ("mot", "trc", "osim"):
                    for f in s[kind]:
                        merged[kind].append(f)
                        merged["names"][f] = f"{tag}__{os.path.basename(f)}"
            for key, s in sessions.items():
                read_hips(key, s, merged["names"])
            sessions = {"All sessions: " + ", ".join(label_of(k) for k in sessions): merged}
        for key, s in sessions.items():
            names = s.get("names", {})
            if not names:
                hips.clear()
                tried.clear()
                read_hips(key, s, names)
            fields = {"athlete_id": ath["id"], "skill_level": ath["skill_level"],
                      "handedness": ath.get("handedness"),
                      "height_m": ath.get("height_m"), "weight_kg": ath.get("weight_kg"),
                      "bat_mass_kg": ath.get("bat_mass_kg"), "bat_length_m": ath.get("bat_length_m"),
                      "label": (key if names else label_of(key))[:80],
                      "hip_video": json.dumps(hips) if tried else None}
            files = ([("files", f, names.get(f, os.path.basename(f))) for f in s["mot"]]
                     + [("trc_files", f, names.get(f, os.path.basename(f))) for f in s["trc"]]
                     + ([("model_file", s["osim"][0])] if s["osim"] else []))
            label = key if names else label_of(key)
            print(f"   {label}: analyzing {len(s['mot'])} swing(s)...", end=" ", flush=True)
            r = api.multipart("/api/analyze/batch", fields, files)
            saved = "saved to History" if r.get("report_id") else "NOT saved (check sign-in)"
            note = (r.get("average") or {}).get("score_note")
            print(f"{r.get('n_swings', 0)} analyzed, {len(r.get('errors') or [])} failed; {saved}")
            if note:
                print(f"      No Swing Score. {note}")
    print("\nDone. Open the dashboard and pick a player under History.")


if __name__ == "__main__":
    sys.exit(main())
