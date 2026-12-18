# Swing Optimizer Pro

> **Research-grade baseball hitting biomechanics analysis tool** built on OpenCap motion capture data, featuring a 12-dimension scoring framework.

---

## Overview

Swing Optimizer Pro processes OpenSim `.mot` kinematics files from [OpenCap](https://opencap.ai) and produces a comprehensive biomechanical analysis modeled after [a 4-phase / 12-dimension framework](https://winreality.com)'s 4-phase, 12-dimension evaluation framework.

### Key Features

- **Phase Report** — Balance & Head Movement, Stride, Power Move, Contact & Follow-Through phases with 1–5 star ratings and color-coded badges (Excellent / Good / Off Target)
- **Skill-Level Calibrated Thresholds** — Youth, High School, College, Professional corridors for every metric
- **Swing Score (0–100)** — Research-weighted score over the dimensions with published batting values (see `backend/swing_score.py`)
- **Advanced Physics Engine** — Energy transfer ratios, kinetic chain efficiency, proximal-to-distal sequencing (Driveline-inspired), Butterworth + Savitzky-Golay signal filtering
- **Exit Velocity Prediction** — Physics-based model accounting for body mass, segmental KE transfer, and X-Factor separation
- **Local File Scan** — Automatically detects `.mot` files in `~/Downloads`

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3, FastAPI, NumPy, SciPy, Pandas |
| Frontend | Vanilla HTML/CSS/JS — no framework dependencies |
| Motion Data | OpenCap / OpenSim `.mot` kinematics files |

---

## Project Structure

```
hitting_optimizer/
├── backend/
│   ├── analyzer.py        # Core biomechanics engine + 4-phase report builder
│   ├── main.py            # FastAPI server + endpoints
│   └── requirements.txt
├── frontend/
│   ├── index.html         # App shell
│   ├── style.css          # Dark glassmorphism design system
│   └── app.js             # 4-phase report renderer + API client
├── jmp_converter.py       # JMP data format converter utility
├── run.sh                 # One-command launcher
└── .gitignore
```

---

## The AI coach

The coach explains a finished report in plain language. It only quotes numbers
the engine computed; it never calculates biomechanics itself (see
`backend/coach.py`). Players never need a key: the model is set up once, on the
server.

Pick the model with environment variables when starting the server:

| `COACH_PROVIDER` | What it uses | Also set |
|---|---|---|
| `ollama` | A free, open model running locally through [Ollama](https://ollama.com). No key, no per-use cost. | `COACH_MODEL` (default `qwen2.5:7b`) |
| `openai` | Any OpenAI-compatible host: OpenRouter, Groq, vLLM, LM Studio, a remote Ollama | `COACH_BASE_URL`, `COACH_MODEL`, and `COACH_API_KEY` if the host needs one |
| `anthropic` | Claude | `ANTHROPIC_API_KEY`; `COACH_MODEL` optional |
| unset / `auto` | Ollama if one is running locally, otherwise Claude if a key is set | |

Local setup with Ollama:

```bash
ollama pull qwen2.5:7b   # once, about 4.7 GB
./run.sh                 # starts Ollama too if it's installed but not running
```

If the coach isn't ready, the report says why (for example "Ollama isn't
running") instead of showing a dead button. `GET /api/coach/status` returns the
same information.

---

## Accounts and saved reports

Signed-in users get player profiles (height, weight, bats, bat, level) and a History of every report. Guests can still analyze swings without an account.

- **Database:** set `DATABASE_URL`. When it isn't set, a SQLite file is created at `backend/data/biostrike.db`, which is gitignored because it holds athlete data. On Render, use a hosted Postgres URL: Render's free disk is wiped on every deploy.
- **Where accounts work:** same-origin only, meaning localhost or the Render site. The GitHub Pages copy is for guests, and its "Sign in" link sends people to the Render site.
- **Swing videos never leave the browser.** They play from a local file, and saved reports keep a copy in that browser's IndexedDB, so a video replays from History only on the device that uploaded it.
- **Other settings:** `CORS_ORIGINS` (comma-separated) and `MAX_UPLOAD_MB` (default 200).

## Framework Reference

This tool's analysis structure mirrors the 4-phase / 12-dimension evaluation framework:

| Phase | Dimensions |
|---|---|
| ⚖️ Balance & Head Movement | Head Movement (load & stride, and swing), Center of Mass at Contact, Finish Balance (need the .trc; not in the Swing Score) |
| 👣 Stride | Negative Move, Stride Length, Forward Move, Torso Coil at Plant |
| 💥 Power Move | Max Hip-Shoulder Separation, Peak Pelvis Speed, Peak Torso Speed, Pelvis Rotation Range, Upper Torso Rotation Range |
| 🎯 Contact & Follow-Through | Pelvis Direction at Contact, Upper Torso Direction at Contact, Kinetic Chain Efficiency, Sequence Quality |

Our physics computations map directly to each framework dimension using literature-backed thresholds stratified by skill level.

---

## License

MIT
