import os
import logging
import shutil
import tempfile
from typing import List
from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from analyzer import RefinedHittingOptimizer
from subject_profile import aggregate_swings
from hip_video import parse_upload as parse_hip_video

try:
    from opensim_id import (run_inverse_dynamics, summarize_id_results,
                            summarize_id_magnitudes, HAS_OPENSIM)
    HAS_OPENSIM_ID = bool(HAS_OPENSIM)
except Exception:
    HAS_OPENSIM_ID = False
from dynamics_compare import build_comparison, load_reference, reference_stem
from bones import attach_bones
import auth
import accounts
import db as dbm

app = FastAPI(title="Biostrike API")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("biostrike")

# Shown to users in place of raw exception text. The detail goes to the server log.
MSG_NOT_MOT = "Choose the .mot motion file exported from OpenCap."
MSG_EMPTY_MOT = ("We couldn't read any motion from that .mot file. "
                 "Re-export it from OpenCap and try again.")
MSG_FAILED = ("Something went wrong analyzing this swing. Please try again, "
              "or try a different capture.")
MSG_BAD_HIPS = "The hip readings sent with these swings were not valid. Update the upload script and try again."
MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", "200"))


class UploadTooLarge(Exception):
    pass


def _too_large_response():
    return JSONResponse(status_code=413, content={
        "success": False, "error": f"That file is too large (limit {MAX_UPLOAD_MB:.0f} MB)."})

# Explicit origins: credentials (the sign-in cookie) can't be combined with "*".
# Same-origin pages (localhost, the Render site) sign in with the cookie; the
# GitHub Pages copy signs in with a bearer token instead (see auth.py).
CORS_ORIGINS = [o.strip() for o in os.environ.get(
    "CORS_ORIGINS",
    "http://localhost:8000,http://127.0.0.1:8000,https://jhayesf-arch.github.io",
).split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "X-Requested-With", "Authorization", "X-Auth-Mode"],
)
app.include_router(auth.router)
app.include_router(accounts.router)

@app.middleware("http")
async def add_no_cache_header(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "../docs")
TMP_DIR = os.path.join(os.path.dirname(__file__), "tmp")
os.makedirs(TMP_DIR, exist_ok=True)
# Per-file upload cap (OpenCap .mot/.trc files are a few MB; a scaled model ~1 MB).
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)
MAX_BATCH_FILES = int(os.environ.get("MAX_BATCH_FILES", "60"))

# Last-resort model when none is uploaded with the trial. OPENSIM_MODEL_PATH
# wins; the Desktop path keeps an existing local setup working. Either way it is
# one specific athlete's scaled model, so the status reports when it was used.
ENV_MODEL = os.environ.get("OPENSIM_MODEL_PATH")
DEFAULT_MODEL = ENV_MODEL or os.path.expanduser(
    "~/Desktop/OpenCapData_94fba876-8deb-4074-afe5-8d7872fec1ae"
    "/OpenSimData/Model/LaiUhlrich2022_scaled.osim"
)


# Joint and muscle loads stay hidden until they are proven against force plates.
# On 17 lab swings the hip and knee moments read 3 to 9 times too high even when the
# ground-force check could pass, because both feet were given the same sideways
# direction (research/ground_force). SHOW_JOINT_LOADS=1 turns them on for research.
SHOW_JOINT_LOADS = os.environ.get('SHOW_JOINT_LOADS') == '1'
MSG_LOADS_HIDDEN = ("Joint and muscle loads are hidden for now. In lab tests against force plates they read "
                    "much too high, so we're fixing the method and checking it on more hitters first.")


def _hide_loads(diagnosis):
    """Remove every joint and leg-muscle load from a report and say why."""
    _withhold_bottom_up(diagnosis, MSG_LOADS_HIDDEN)
    diagnosis['joint_loads_status']['code'] = 'not_validated'
    metrics = diagnosis.get('metrics') or {}
    if 'peak_lead_hip_ir_torque_Nm' in metrics:
        metrics['peak_lead_hip_ir_torque_Nm'] = 0.0
    for k in ('opensim_id', 'opensim_id_magnitudes', 'opensim_id_status', 'muscle_loads',
              'dynamics_comparison', '_foot_loads'):
        diagnosis.pop(k, None)


def _run_id(file_path, model_path, bat_mass_kg, bat_length_m, diagnosis,
            foot_loads=None, body_mass_kg=None, model_uploaded=False, time_range=None,
            handedness=None):
    """Run OpenSim ID and attach results to the diagnosis.

    Always records diagnosis['opensim_id_status'] so the report can say WHY the
    OpenSim column is empty, rather than silently leaving it blank (opensim not
    installed, no scaled model, or a motion too noisy for ID to be meaningful).
    """
    status = {'ran': False, 'external_loads': False,
              'model_source': ('uploaded' if model_uploaded else
                               'server' if ENV_MODEL else 'default')}
    diagnosis['opensim_id_status'] = status
    gate = diagnosis.get('joint_loads_status') or {}
    if gate.get('capture_gate'):
        # Not a usable full swing (capture quality, or peak pelvis speed under the
        # analyzer's floor): joint moments would describe the wrong movement, so
        # ID is not run at all rather than run and shown.
        status.update(reliable=False, reason=gate.get('reason'))
        diagnosis['muscle_loads'] = {'status': 'withheld', 'experimental': True,
                                     'reason': gate.get('reason')}
        return None
    if not HAS_OPENSIM_ID:
        logger.info("OpenSim ID skipped: opensim is not installed (needs Python 3.11-3.13)")
        status.update(code='unavailable',
                      reason="Joint loads aren't available on this server yet.")
        return None
    if not model_path or not os.path.exists(model_path):
        logger.info("OpenSim ID skipped: no scaled model (upload one or set OPENSIM_MODEL_PATH)")
        status.update(code='no_model',
                      reason=("Joint loads need the athlete's body model from OpenCap "
                              "(the .osim file). Add it with the swing files to see them."))
        return None
    try:
        id_result = run_inverse_dynamics(
            file_path, model_path=model_path,
            bat_mass_kg=bat_mass_kg, bat_length_m=bat_length_m,
            external_loads=foot_loads, time_range=time_range,
            # The analyzer's swing window, shared with the bottom-up estimate so
            # the comparison table compares the same frames.
            window=diagnosis.get('dynamics_window_s'),
        )
    except Exception as e:
        logger.exception("OpenSim ID failed")
        status.update(code='failed',
                      reason="Joint loads couldn't be calculated for this swing.")
        return None
    status.update(ran=True, external_loads=bool(id_result.get('external_loads_applied')),
                  grf_source=id_result.get('grf_source'))
    if not id_result.get('external_loads_applied'):
        # Without a ground force the legs carry nothing in ID and the pelvis
        # residual absorbs body weight: the moments are not joint loads.
        status.update(reliable=False, reason=(
            'OpenSim ID ran without a ground force (no marker file to estimate it '
            'from), so its joint moments are not reported.'))
        diagnosis['muscle_loads'] = {'status': 'withheld', 'experimental': True,
                                     'reason': 'Muscle loads need a ground force; none was available.'}
        return None
    diagnosis['muscle_loads'] = _muscle_loads(file_path, model_path, id_result, handedness)
    check = id_result.get('grf_check')
    if check:
        status['grf_check'] = check
        if not check['plausible']:
            # The ground force this motion implies is impossible for a swing, so
            # the joint moments built on it are noise. Say so; don't show them.
            logger.info("OpenSim ID withheld: implausible ground force (%s)",
                        '; '.join(check.get('reasons') or []))
            status.update(reliable=False, code='implausible', reason=(
                'The tracked motion in this capture is too noisy to calculate joint '
                'loads reliably (usually from shaky trunk or arm tracking), so they '
                'are hidden for this swing.'))
            _withhold_bottom_up(diagnosis, status['reason'])
            return None
    status['reliable'] = True
    diagnosis['opensim_id'] = summarize_id_results(id_result)
    mags = summarize_id_magnitudes(id_result['dataframe'],
                                   (id_result.get('body_weight_N') or 0) / 9.81 or body_mass_kg)
    diagnosis['opensim_id_magnitudes'] = mags
    if not model_uploaded and not ENV_MODEL:
        status.update(code='default_model', reason=(
            "Joint loads used a body model from a different athlete. Add this "
            "athlete's .osim body model from OpenCap for accurate numbers."))
    return mags


_BOTTOM_UP_KEYS = ('peak_ankle_moment_id_l_Nm', 'peak_ankle_moment_id_r_Nm', 'peak_knee_moment_id_l_Nm',
                   'peak_knee_moment_id_r_Nm', 'peak_hip_moment_id_l_Nm', 'peak_hip_moment_id_r_Nm',
                   'peak_ankle_force_id_l_N', 'peak_ankle_force_id_r_N', 'peak_knee_force_id_l_N',
                   'peak_knee_force_id_r_N', 'peak_hip_force_id_l_N', 'peak_hip_force_id_r_N')


def _withhold_bottom_up(diagnosis, reason):
    """OpenSim found the motion's implied ground force impossible. The simpler
    bottom-up estimate rests on the same motion, so it is withheld with it."""
    m = diagnosis.get('metrics') or {}
    for k in _BOTTOM_UP_KEYS:
        if k in m:
            m[k] = 0.0
    diagnosis['joint_loads_status'] = {'withheld': True, 'reason': reason}


def _muscle_loads(mot_path, model_path, id_result, handedness):
    """Leg-muscle static optimization on this ID result (a few seconds).

    Never raises: any failure comes back as status 'failed' with a reason, so
    the rest of the analysis is unaffected.
    """
    try:
        from muscle_forces import muscle_report
        from opensim_id import _read_mot_df
        mot_df, _ = _read_mot_df(mot_path)
        return muscle_report(model_path, mot_df, id_result, handedness)
    except Exception:
        logger.exception("Muscle loads failed")
        return {'status': 'failed', 'experimental': True,
                'reason': "Muscle loads couldn't be calculated for this swing."}



def _request_dir() -> str:
    """A private folder for one request's files: two people uploading the same file
    name (every OpenCap model is LaiUhlrich2022_scaled.osim) never share a path, and
    the whole folder, including files OpenSim writes beside the inputs, is removed after."""
    return tempfile.mkdtemp(prefix="req_", dir=TMP_DIR)


def _safe_name(filename: str) -> str:
    """The client's file name with any folder part removed (both / and \\), never empty."""
    name = os.path.basename((filename or "").replace("\\", "/")).strip()
    return name if name not in ("", ".", "..") else "upload"


async def _write_upload(upload, dest_dir: str) -> str:
    """Stream an UploadFile into dest_dir under its bare name, enforcing the size cap."""
    path = os.path.join(dest_dir, _safe_name(upload.filename))
    size = 0
    with open(path, "wb") as fh:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise UploadTooLarge(upload.filename)
            fh.write(chunk)
    return path


async def _save_upload(upload, allowed_exts, dest_dir: str):
    """Write an optional UploadFile into dest_dir. Returns the path or None."""
    if not upload or not upload.filename:
        return None
    if os.path.splitext(upload.filename)[1].lower() not in allowed_exts:
        return None
    return await _write_upload(upload, dest_dir)



def _save_for_user(request, athlete_id, kind, payload, inputs, label):
    """Save a finished analysis to the signed-in user's history.

    Returns the report id, or None for guests. Never fails the analysis: if
    saving goes wrong the athlete still gets the report, just not in History.
    """
    if athlete_id is None or not request.headers.get(auth.CSRF_HEADER):
        return None
    try:
        gen = dbm.get_db()
        db = next(gen)
        try:
            user = auth.optional_user(request, db)
            if user is None:
                return None
            return accounts.save_report(db, user, athlete_id, kind, payload, inputs, label)
        finally:
            gen.close()
    except Exception:
        logger.exception("Could not save report to history")
        return None


def _attach_dynamics(diagnosis, id_mags, reference_path, handedness, body_mass_kg):
    """Build the three-source comparison and pop the numpy hand-off."""
    diagnosis.pop('_foot_loads', None)
    reference = None
    if reference_path:
        try:
            reference = load_reference(reference_path, body_mass_kg)
        except ValueError as e:
            logger.info("Reference not used: %s", e)
            diagnosis['dynamics_reference_error'] = (
                "The force-plate reference file couldn't be read, so it wasn't used.")
    comp = build_comparison(diagnosis.get('metrics') or {}, id_mags, reference, handedness)
    if comp:
        seg = diagnosis.get('segment_params') or {}
        comp['notes'].insert(0, f"Leg segment masses: {seg.get('source', 'de Leva 1996')}.")
        mm, em = seg.get('model_mass_kg'), seg.get('entered_mass_kg')
        # The ground force is computed from the entered weight; OpenSim's body
        # from the model. If they disagree the two cannot balance, and the gap
        # shows up as residual that looks like a method error but is a typo.
        if mm and em and abs(mm - em) / mm > 0.03:
            comp['notes'].insert(1, f"Entered weight {em} kg differs from the model's "
                                    f"{mm} kg — enter {mm} kg so the ground force and "
                                    f"the model agree.")
        diagnosis['dynamics_comparison'] = comp


# Key markers for stick figure (subset of 63 TRC markers)
_SKEL_MARKERS = [
    'Neck', 'RShoulder', 'LShoulder', 'RElbow', 'LElbow', 'RWrist', 'LWrist',
    'midHip', 'RHip', 'LHip', 'RKnee', 'LKnee', 'RAnkle', 'LAnkle',
    'RHeel', 'LHeel',
]


def _kinematic_sequence(mot_df, rotation=None, max_points: int = 72) -> dict:
    """Proximal-to-distal kinematic sequence for the chart: segment angular
    velocity (deg/s) vs time.

    The series come from the analyzer's own segment velocities so the chart and
    the Sequence Quality metric are drawn from identical signals. An independent
    proxy for the chart drifts out of agreement with the metric — the previous
    one summed raw joint angles across incompatible axes and rendered the
    sequence reversed (hands peaking before the pelvis on every swing).
    """
    import numpy as np

    if rotation is None or not rotation.get('segment_omega'):
        return {}
    if 'time' not in mot_df.columns:
        return {}
    t = mot_df['time'].values.astype(float)
    if len(t) < 8:
        return {}
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        return {}

    # rad/s -> deg/s magnitude, trimmed to the shortest available series
    raw = {}
    for name, arr in rotation['segment_omega'].items():
        a = np.abs(np.asarray(arr, dtype=float)) * 180.0 / np.pi
        if a.size and np.nanmax(a) > 1e-6:
            raw[name] = a
    if 'Pelvis' not in raw:
        return {}
    n = min(len(t), min(len(v) for v in raw.values()))
    t = t[:n]
    raw = {k: v[:n] for k, v in raw.items()}

    # Window the chart to the swing itself, anchored on the pelvis peak.
    swing_start = int(rotation.get('swing_start_frame') or 0)
    pelw = raw['Pelvis']
    # The analyzer's own pelvis peak (tied to the hands, in the swing direction);
    # the fastest frame after swing start can be a walk-off turn or an unwind.
    if rotation.get('peak_pelvis_frame') is not None:
        peak = min(n - 1, max(swing_start, int(round(float(rotation['peak_pelvis_frame'])))))
    else:
        peak = int(np.argmax(pelw[swing_start:])) + swing_start
    start = max(0, min(swing_start, peak - int(0.05 / dt)))
    end = min(n - 1, peak + int(0.20 / dt))
    if end - start < 4:
        start, end = 0, n - 1
    idx = np.arange(start, end + 1)
    idx = idx[::max(1, len(idx) // max_points)]
    t0 = t[start]

    time_ms = [round(float((t[i] - t0) * 1000.0), 1) for i in idx]

    # Mark the peaks the sequence METRIC found (sub-frame interpolated, bounded
    # around the pelvis peak). Falling back to a local argmax here is what made
    # the chart disagree with the Sequence Quality shown beside it.
    metric_peaks = rotation.get('segment_peak_frames') or {}

    out_series, peaks = {}, {}
    for k, v in raw.items():
        out_series[k] = [int(round(float(v[i]))) for i in idx]
        pf = metric_peaks.get(k)
        if pf is not None and 0 <= float(pf) < n:
            frac = float(pf)
            pj = int(round(frac))
            # interpolate the timestamp so sub-frame precision isn't thrown away
            t_peak = float(np.interp(frac, np.arange(n), t))
        else:
            pj = int(np.argmax(v[start:end + 1])) + start
            t_peak = float(t[pj])
        peaks[k] = {'t_ms': round((t_peak - t0) * 1000.0, 1),
                    'value': int(round(float(v[min(pj, n - 1)])))}

    contact = peaks.get('Hands/Bat') or peaks.get('Lead Arm') or peaks['Pelvis']
    # The torso, lead-arm and hand curves are all built on the torso's rotation,
    # so when that signal is corrupt they share its spike: say so on the chart
    # rather than show a sequence verdict.
    if rotation.get('sequence_source') in ('trc_markers', 'video', 'video_missing'):
        unstable = list(rotation.get('sequence_signal_unstable') or [])
    else:
        unstable = [seg for seg, key in (('hips', 'pelvis_signal_unstable'),
                                         ('trunk', 'torso_signal_unstable')) if rotation.get(key)]
    warning = None
    if unstable:
        warning = (f'Tracking of the {" and ".join(unstable)} was unstable in this swing '
                   '(the rotation speed surged, nearly stopped and surged again), so the '
                   'peaks below are not a reliable sequence.')
    elif rotation.get('sequence_source') == 'video_missing':
        warning = ('The hip turn could not be read from this swing\'s video, so its timing is left out. '
                   'The curves below come from the phone markers, which miss the start of the hip turn.')
    elif rotation.get('torso_peak_at_edge'):
        warning = ('The torso was still speeding up at the end of the window analysed, '
                   'so its true peak, and the sequence timing, were not captured.')
    return {'time_ms': time_ms, 'series': out_series, 'peaks': peaks,
            'contact_ms': contact['t_ms'], 'units': 'deg/s', 'warning': warning,
            # Peaks closer than this are "together", not in an order.
            'tie_ms': rotation.get('sequence_tolerance_ms'),
            # Set when the hips were read from video: ms the hips start before the torso.
            'lead_ms': rotation.get('sequence_lead_ms')}


def _hand_peak_time(trc_df):
    """Time (s) the wrists move fastest, or None without wrist markers. Only the
    swing itself moves the hands that fast, so it marks the swing reliably.
    The analyzer times its hand speed with the same function, so the crop and
    the reported hand speed always agree on when the swing was."""
    from analyzer import hand_peak_time
    return hand_peak_time(trc_df)


def _crop_to_swing(kin, trc_df, before_s: float = 2.0, after_s: float = 1.0):
    """Trim a long recording to the swing, so every analysis step sees the same
    one. The analyzer, the sequence chart and the replay each found the swing as
    the fastest pelvis turn anywhere in the file; a faster turn while walking off
    or a tracking glitch then moved all of them onto the wrong moment. With
    markers, the swing is where the hands are fastest. Without them, unchanged."""
    hp = _hand_peak_time(trc_df)
    if hp is None or kin is None or 'time' not in kin.columns:
        return kin, trc_df
    t0, t1 = hp - before_s, hp + after_s
    keep = (kin['time'] >= t0) & (kin['time'] <= t1)
    if keep.all() or keep.sum() < 16:
        return kin, trc_df
    attrs = dict(kin.attrs)
    kin = kin[keep].reset_index(drop=True)
    kin.attrs.update(attrs)
    tcol = 'Time' if 'Time' in trc_df.columns else 'time'
    trc_df = trc_df[(trc_df[tcol] >= t0) & (trc_df[tcol] <= t1)].reset_index(drop=True)
    return kin, trc_df


def _time_range(kin):
    """(first, last) time of a kinematics table, for steps that reread the file."""
    return (float(kin['time'].iloc[0]), float(kin['time'].iloc[-1])) if len(kin) else None


def _swing_window(mot_df, trc_df=None):
    """(start, peak, end) mot frame indices of the swing for the 3-D replay.

    The peak is the fastest pelvis rotation. Taken over the whole recording it
    can land on a fast turn during the load, walking in or out, or a tracking
    glitch, and the replay then shows the wrong part. With markers, the wrists'
    fastest moment marks the actual swing, and the pelvis peak is taken near it.
    """
    import numpy as np
    from scipy.signal import butter, filtfilt, savgol_filter

    t = mot_df['time'].values.astype(float)
    dt = float(np.median(np.diff(t)))
    fs = 1.0 / dt
    b, a = butter(4, min(15.0 / (0.5 * fs), 0.99), btype='low')
    pelvis = filtfilt(b, a, np.unwrap(np.deg2rad(mot_df['pelvis_rotation'].values)))
    omega = savgol_filter(pelvis, max(11, int(0.10 * fs) | 1), 3, deriv=1, delta=dt)
    n = len(omega)

    lo, hi, hand_peak = 0, n, None
    hp = _hand_peak_time(trc_df)
    if hp is not None:
        hand_peak = int(np.argmin(np.abs(t - hp)))
        lo = max(0, hand_peak - int(0.40 * fs))
        hi = min(n, hand_peak + int(0.15 * fs) + 1)
    peak = lo + int(np.argmax(np.abs(omega[lo:hi])))

    # Swing start: the last moment before the peak the pelvis turned the other way
    # (the load), at most 1 s back so a long setup does not fill the replay.
    start = max(0, peak - int(1.0 * fs))
    sign = np.sign(omega[peak])
    for i in range(peak - 1, start - 1, -1):
        if np.sign(omega[i]) != sign and abs(omega[i]) * 180 / np.pi > 20:
            start = i
            break
    end = min(n - 1, max(peak, hand_peak or 0) + int(0.3 * fs))
    return start, peak, end


def _extract_skeleton_frames(trc_df, mot_df, max_frames: int = 60) -> dict:
    """
    Extract downsampled marker positions during the swing window for visualization.
    Returns a dict with marker names, frames array, and swing event indices.
    """
    import numpy as np
    from scipy.signal import butter, filtfilt, savgol_filter

    if 'pelvis_rotation' not in mot_df.columns:
        return {}
    dt = mot_df['time'].diff().mean()
    swing_start, peak, swing_end = _swing_window(mot_df, trc_df)

    # Map mot frame indices to trc frame indices (both at 60Hz, same time base)
    mot_times = mot_df['time'].values
    trc_times = trc_df['Time'].values if 'Time' in trc_df.columns else trc_df['time'].values

    t_start = mot_times[swing_start]
    t_end   = mot_times[swing_end]   # includes ~300 ms of follow-through

    trc_mask = (trc_times >= t_start) & (trc_times <= t_end)
    trc_sub  = trc_df[trc_mask].reset_index(drop=True)

    if len(trc_sub) == 0:
        return {}

    # Downsample to max_frames — but don't over-downsample short windows
    step = max(1, len(trc_sub) // max_frames)
    trc_sub = trc_sub.iloc[::step].reset_index(drop=True)

    # Extract available markers
    frames = []
    available = []
    for m in _SKEL_MARKERS:
        cols = [f'{m}_X', f'{m}_Y', f'{m}_Z']
        if all(c in trc_sub.columns for c in cols):
            available.append(m)

    # OpenCap marker sets carry RHip/LHip but no midHip, and the spine bone is
    # drawn Neck -> midHip. Without it the figure renders severed: head, shoulders
    # and arms floating free of the pelvis and legs. Synthesise the pelvis centre.
    synth_midhip = 'midHip' not in available and {'RHip', 'LHip'} <= set(available)

    for _, row in trc_sub.iterrows():
        frame = {}
        for m in available:
            frame[m] = [round(float(row[f'{m}_X']), 4),
                        round(float(row[f'{m}_Y']), 4),
                        round(float(row[f'{m}_Z']), 4)]
        if synth_midhip:
            r, l = frame['RHip'], frame['LHip']
            frame['midHip'] = [round((r[i] + l[i]) / 2.0, 4) for i in range(3)]
        frames.append(frame)

    if synth_midhip:
        available = available + ['midHip']

    # Contact frame index within the downsampled frames
    t_contact = mot_times[peak]
    contact_idx = int(np.argmin(np.abs(trc_sub['Time'].values - t_contact))) if 'Time' in trc_sub.columns else len(frames) // 2

    frame_times = (trc_sub['Time'].values if 'Time' in trc_sub.columns
                   else trc_sub['time'].values if 'time' in trc_sub.columns else [])
    return {
        'markers': available,
        'frames':  frames,
        'contact_frame': contact_idx,
        'fps': round(1.0 / (step * dt), 1),
        'frame_times': [round(float(x), 4) for x in frame_times],
    }


def _skeleton_from_mot(mot_df, body_height_m: float = 1.83, max_frames: int = 60) -> dict:
    """
    Approximate 3D skeleton from .mot joint angles via forward kinematics.
    Used as fallback when no .trc marker file is available.
    Coordinate system: X=right, Y=up, Z=forward (anterior).
    """
    import numpy as np
    from scipy.signal import butter, filtfilt

    if 'pelvis_rotation' not in mot_df.columns:
        return {}

    h = body_height_m
    # Segment lengths scaled to body height (Winter 2009 anthropometric ratios)
    L = {
        'trunk':    h * 0.288,   # pelvis origin to neck
        'upper_arm': h * 0.186,
        'forearm':  h * 0.146,
        'thigh':    h * 0.245,
        'shank':    h * 0.246,
        'hip_half': h * 0.095,   # midHip to each hip joint
        'shoulder_half': h * 0.129,
    }

    dt = mot_df['time'].diff().mean()
    fs = 1.0 / dt
    nyq = 0.5 * fs
    b, a = butter(4, min(10.0 / nyq, 0.99), btype='low')

    def filt(col):
        if col in mot_df.columns:
            return filtfilt(b, a, np.deg2rad(mot_df[col].values))
        return np.zeros(len(mot_df))

    pelvis_rot   = filt('pelvis_rotation')   # axial (Y)
    pelvis_tilt  = filt('pelvis_tilt')       # sagittal (X)
    pelvis_list  = filt('pelvis_list')       # frontal (Z)
    lumbar_rot   = filt('lumbar_rotation')
    lumbar_bend  = filt('lumbar_bending') if 'lumbar_bending' in mot_df.columns else np.zeros(len(mot_df))

    hip_flex_r   = filt('hip_flexion_r')
    hip_flex_l   = filt('hip_flexion_l')
    knee_r       = filt('knee_angle_r')
    knee_l       = filt('knee_angle_l')
    arm_flex_r   = filt('arm_flex_r')
    arm_flex_l   = filt('arm_flex_l')
    elbow_r      = filt('elbow_flex_r')
    elbow_l      = filt('elbow_flex_l')

    # Pelvis translation (already in metres in .mot)
    px = mot_df['pelvis_tx'].values if 'pelvis_tx' in mot_df.columns else np.zeros(len(mot_df))
    py = mot_df['pelvis_ty'].values if 'pelvis_ty' in mot_df.columns else np.ones(len(mot_df)) * h * 0.53
    pz = mot_df['pelvis_tz'].values if 'pelvis_tz' in mot_df.columns else np.zeros(len(mot_df))

    swing_start, peak, swing_end = _swing_window(mot_df)

    indices = np.arange(swing_start, swing_end + 1)
    step = max(1, len(indices) // max_frames)
    indices = indices[::step]

    def Ry(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def Rx(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    def Rz(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    frames = []
    for i in indices:
        R_pelvis = Ry(pelvis_rot[i]) @ Rx(pelvis_tilt[i]) @ Rz(pelvis_list[i])
        R_trunk  = Ry(pelvis_rot[i] + lumbar_rot[i]) @ Rx(pelvis_tilt[i] + lumbar_bend[i])

        mid_hip = np.array([px[i], py[i], pz[i]])
        neck    = mid_hip + R_trunk @ np.array([0, L['trunk'], 0])

        r_hip = mid_hip + R_pelvis @ np.array([ L['hip_half'], 0, 0])
        l_hip = mid_hip + R_pelvis @ np.array([-L['hip_half'], 0, 0])

        r_knee = r_hip + Rx(hip_flex_r[i]) @ np.array([0, -L['thigh'], 0])
        l_knee = l_hip + Rx(hip_flex_l[i]) @ np.array([0, -L['thigh'], 0])
        r_ankle = r_knee + Rx(hip_flex_r[i] - knee_r[i]) @ np.array([0, -L['shank'], 0])
        l_ankle = l_knee + Rx(hip_flex_l[i] - knee_l[i]) @ np.array([0, -L['shank'], 0])
        r_heel  = r_ankle + np.array([0, -0.02, -0.04])
        l_heel  = l_ankle + np.array([0, -0.02, -0.04])

        r_shoulder = neck + R_trunk @ np.array([ L['shoulder_half'], 0, 0])
        l_shoulder = neck + R_trunk @ np.array([-L['shoulder_half'], 0, 0])

        r_elbow = r_shoulder + (Ry(pelvis_rot[i]) @ Rx(arm_flex_r[i])) @ np.array([0, -L['upper_arm'], 0])
        l_elbow = l_shoulder + (Ry(pelvis_rot[i]) @ Rx(arm_flex_l[i])) @ np.array([0, -L['upper_arm'], 0])
        r_wrist = r_elbow + (Ry(pelvis_rot[i]) @ Rx(arm_flex_r[i] - elbow_r[i])) @ np.array([0, -L['forearm'], 0])
        l_wrist = l_elbow + (Ry(pelvis_rot[i]) @ Rx(arm_flex_l[i] - elbow_l[i])) @ np.array([0, -L['forearm'], 0])

        frame = {}
        for name, pt in [
            ('midHip', mid_hip), ('Neck', neck),
            ('RHip', r_hip), ('LHip', l_hip),
            ('RKnee', r_knee), ('LKnee', l_knee),
            ('RAnkle', r_ankle), ('LAnkle', l_ankle),
            ('RHeel', r_heel), ('LHeel', l_heel),
            ('RShoulder', r_shoulder), ('LShoulder', l_shoulder),
            ('RElbow', r_elbow), ('LElbow', l_elbow),
            ('RWrist', r_wrist), ('LWrist', l_wrist),
        ]:
            frame[name] = [round(float(pt[0]), 4), round(float(pt[1]), 4), round(float(pt[2]), 4)]
        frames.append(frame)

    t_contact = mot_df['time'].values[peak]
    contact_idx = min(range(len(indices)), key=lambda k: abs(mot_df['time'].values[indices[k]] - t_contact))

    return {
        'markers': list(frames[0].keys()) if frames else [],
        'frames': frames,
        'contact_frame': contact_idx,
        'fps': round(1.0 / (step * dt), 1),
        'frame_times': [round(float(mot_df['time'].values[k]), 4) for k in indices],
    }


@app.get("/")
def serve_index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))

@app.get("/api/health")
def health():
    return JSONResponse(content={"status": "ok"})

@app.post("/api/analyze/upload")
async def analyze_upload(
    request: Request,
    file: UploadFile = File(...),
    trc_file: UploadFile = File(None),
    model_file: UploadFile = File(None),
    reference_file: UploadFile = File(None),
    height_m: float = Form(1.83),
    weight_kg: float = Form(82.0),
    skill_level: str = Form('high_school'),
    bat_mass_kg: float = Form(0.88),
    bat_length_m: float = Form(0.864),
    handedness: str = Form(None),
    athlete_id: int = Form(None),
):
    if not (file.filename or '').lower().endswith('.mot'):
        return JSONResponse(status_code=400, content={"success": False, "error": MSG_NOT_MOT})

    work = _request_dir()
    try:
        file_path = await _write_upload(file, work)
        trc_path = await _save_upload(trc_file, ('.trc',), work)
        model_path = await _save_upload(model_file, ('.osim',), work)
        ref_path = await _save_upload(reference_file, ('.json', '.sto'), work)
        optimizer = RefinedHittingOptimizer(
            body_mass_kg=weight_kg, body_height_m=height_m,
            skill_level=skill_level,
            bat_mass_kg=bat_mass_kg, bat_length_m=bat_length_m,
            handedness=handedness,
        )
        kinematics = optimizer.load_mot_file(file_path)
        if kinematics is None or len(kinematics) == 0:
            return JSONResponse(status_code=400, content={"success": False, "error": MSG_EMPTY_MOT})

        trc_data = optimizer.load_trc_file(trc_path) if trc_path else None
        kinematics, trc_data = _crop_to_swing(kinematics, trc_data)
        # Only an athlete-specific model feeds our segment masses — never the
        # Desktop fallback, which belongs to a different session.
        diagnosis = optimizer.comprehensive_diagnosis(kinematics, _safe_name(file.filename), trc_data=trc_data,
                                                      model_path=model_path or ENV_MODEL)
        if trc_data is not None:
            try:
                diagnosis['skeleton_frames'] = _extract_skeleton_frames(trc_data, kinematics)
            except Exception:
                pass
        if not diagnosis.get('skeleton_frames'):
            try:
                diagnosis['skeleton_frames'] = _skeleton_from_mot(kinematics, body_height_m=height_m)
            except Exception:
                pass
        try:
            diagnosis['kinematic_sequence'] = _kinematic_sequence(kinematics, diagnosis.get('_rotation'))
        except Exception:
            pass
        # Real OpenSim bones for the 3-D view, on the same frames as the skeleton.
        attach_bones(diagnosis, kinematics, model_path, height_m)
        if SHOW_JOINT_LOADS:
            id_mags = _run_id(file_path, model_path or DEFAULT_MODEL, bat_mass_kg, bat_length_m,
                              diagnosis, foot_loads=diagnosis.get('_foot_loads'),
                              body_mass_kg=weight_kg, model_uploaded=bool(model_path),
                              time_range=_time_range(kinematics), handedness=handedness)
            _attach_dynamics(diagnosis, id_mags, ref_path, handedness, weight_kg)
        else:
            _hide_loads(diagnosis)
        diagnosis.pop('_rotation', None)   # numpy arrays — not JSON-serialisable
        inputs = dict(height_m=height_m, weight_kg=weight_kg, skill_level=skill_level,
                      bat_mass_kg=bat_mass_kg, bat_length_m=bat_length_m, handedness=handedness)
        report_id = _save_for_user(request, athlete_id, 'single', diagnosis, inputs,
                                   os.path.splitext(os.path.basename(file.filename))[0])
        return JSONResponse(content={"filename": _safe_name(file.filename), "success": True,
                                     "data": diagnosis, "report_id": report_id})
    except UploadTooLarge:
        return _too_large_response()
    except Exception:
        logger.exception("Analysis failed for %s", file.filename)
        return JSONResponse(status_code=500, content={"success": False, "error": MSG_FAILED})
    finally:
        shutil.rmtree(work, ignore_errors=True)

@app.post("/api/analyze/batch")
async def analyze_batch(
    request: Request,
    files: List[UploadFile] = File(...),
    trc_files: List[UploadFile] = File(None),
    model_file: UploadFile = File(None),
    reference_files: List[UploadFile] = File(None),
    height_m: float = Form(1.83),
    weight_kg: float = Form(82.0),
    skill_level: str = Form('high_school'),
    bat_mass_kg: float = Form(0.88),
    bat_length_m: float = Form(0.864),
    handedness: str = Form(None),
    athlete_id: int = Form(None),
    label: str = Form(None),
    hip_video: str = Form(None),
):
    """Analyze several swings for one athlete and return every per-swing report
    plus an averaged view (outliers excluded) with swing-to-swing consistency.

    One swing is a noisy sample; the average is what an athlete should be judged
    on, and the spread is itself a coaching signal.
    """
    mots = [f for f in files if f.filename and f.filename.lower().endswith('.mot')]
    if not mots:
        return JSONResponse(status_code=400, content={"success": False, "error": MSG_NOT_MOT})

    if len(mots) > MAX_BATCH_FILES:
        return JSONResponse(status_code=413, content={
            "success": False, "error": f"At most {MAX_BATCH_FILES} swings per batch"})

    # Pair markers to kinematics by filename stem (OpenCap splits them across folders).
    trc_by_stem = {}
    work = _request_dir()
    try:
        for tf in (trc_files or []):
            path = await _save_upload(tf, ('.trc',), work)
            if not path:
                continue
            trc_by_stem[os.path.splitext(os.path.basename(tf.filename))[0].lower()] = path

        # One scaled model per batch (one athlete); references pair by stem.
        model_path = await _save_upload(model_file, ('.osim',), work)
        ref_by_stem = {}
        for rf in (reference_files or []):
            rp = await _save_upload(rf, ('.json', '.sto'), work)
            if rp:
                ref_by_stem[reference_stem(rf.filename)] = rp

        # Hip turn read from each swing's video on the coach's computer: numbers only,
        # the videos themselves are never sent (tools/upload_history.py).
        try:
            # None: no videos were read. Empty: they were, but no swing's hips could be.
            hips = parse_hip_video(hip_video) if hip_video else None
        except (ValueError, KeyError, TypeError):
            return JSONResponse(status_code=400, content={"success": False, "error": MSG_BAD_HIPS})

        swings, errors = [], []
        for uf in mots:
            name = _safe_name(uf.filename)
            stem = os.path.splitext(name)[0]
            mot_path = await _write_upload(uf, work)
            try:
                opt = RefinedHittingOptimizer(
                    body_mass_kg=weight_kg, body_height_m=height_m,
                    skill_level=skill_level, bat_mass_kg=bat_mass_kg, bat_length_m=bat_length_m,
                    handedness=handedness,
                )
                kin = opt.load_mot_file(mot_path)
                if kin is None or len(kin) == 0:
                    errors.append({"file": name, "error": MSG_EMPTY_MOT})
                    continue
                trc_path = trc_by_stem.get(stem.lower())
                trc_data = opt.load_trc_file(trc_path) if trc_path else None
                kin, trc_data = _crop_to_swing(kin, trc_data)
                diag = opt.comprehensive_diagnosis(kin, name, trc_data=trc_data,
                                                   model_path=model_path or ENV_MODEL,
                                                   hip_video=hips.get(stem.lower(), 'missing') if hips is not None else None)
                rep = diag.get("phase_report", {})

                # Kinematic sequence is small and worth having per swing; skeleton
                # frames are large, so only the first swing carries them.
                extras = {}
                try:
                    extras['kinematic_sequence'] = _kinematic_sequence(kin, diag.get('_rotation'))
                except Exception:
                    pass
                # Every swing carries its own skeleton (~20KB) — otherwise selecting
                # trial 3 in the Viewing menu showed trial 1's body, or nothing.
                try:
                    extras['skeleton_frames'] = (
                        _extract_skeleton_frames(trc_data, kin) if trc_data is not None
                        else _skeleton_from_mot(kin, body_height_m=height_m)
                    )
                except Exception:
                    pass
                # Each swing's own bones, on its own skeleton frames.
                attach_bones(extras, kin, model_path, height_m)
                # A lone reference file with a lone swing pairs regardless of name.
                ref_path = ref_by_stem.get(stem.lower())
                if ref_path is None and len(ref_by_stem) == 1 and len(mots) == 1:
                    ref_path = next(iter(ref_by_stem.values()))
                if SHOW_JOINT_LOADS:
                    id_mags = _run_id(mot_path, model_path or DEFAULT_MODEL, bat_mass_kg,
                                      bat_length_m, diag, foot_loads=diag.get('_foot_loads'),
                                      body_mass_kg=weight_kg, model_uploaded=bool(model_path),
                                      time_range=_time_range(kin), handedness=handedness)
                    _attach_dynamics(diag, id_mags, ref_path, handedness, weight_kg)
                else:
                    _hide_loads(diag)
                diag.pop('_rotation', None)

                swings.append({
                    "index": len(swings) + 1,
                    "name": stem,
                    "has_markers": trc_data is not None,
                    "swing_score": rep.get("swing_score"),
                    "swing_score_detail": rep.get("swing_score_detail"),
                    "overall_percentile": rep.get("overall_percentile"),
                    "percentile_basis": rep.get("percentile_basis"),
                    "capture_quality": diag.get("capture_quality", {}),
                    "efficiency_score": diag.get("efficiency_score", 0),
                    "dimensions": rep.get("dimensions", {}),
                    "phases": rep.get("phases", {}),
                    "lead_leg_block": rep.get("lead_leg_block", {}),
                    "prescriptions": rep.get("prescriptions", []),
                    "metrics": diag.get("metrics", {}),
                    "findings": diag.get("findings", []),
                    "recommendations": diag.get("recommendations", []),
                    "grf_estimation": diag.get("grf_estimation", {}),
                    "data_quality": diag.get("data_quality", {}),
                    # Evidence tier + per-capture reliability, one entry per metric.
                    # Was silently dropped by the batch shaper, so uploads of two or
                    # more files rendered every tile without a badge — the caveat
                    # existed in the payload of a single-file upload only.
                    "metric_evidence": diag.get("metric_evidence", {}),
                    "mechanics_score": diag.get("mechanics_score"),
                    "dynamics_comparison": diag.get("dynamics_comparison"),
                    "dynamics_reference_error": diag.get("dynamics_reference_error"),
                    "opensim_id_status": diag.get("opensim_id_status"),
                    "muscle_loads": diag.get("muscle_loads"),
                    "joint_loads_status": diag.get("joint_loads_status"),
                    "opensim_id_magnitudes": diag.get("opensim_id_magnitudes"),
                    **extras,
                })
            except Exception:
                logger.exception("Analysis failed for %s", name)
                errors.append({"file": name, "error": MSG_FAILED})

        if not swings:
            return JSONResponse(status_code=400, content={
                "success": False, "error": "None of these swings could be analyzed.", "errors": errors})

        agg = aggregate_swings(swings, skill_level, height_m, weight_kg, bat_mass_kg, bat_length_m)
        result = {
            "success": True,
            "n_swings": len(swings),
            "skill_level": skill_level,
            "swings": swings,
            "errors": errors,
            **agg,
        }
        inputs = dict(height_m=height_m, weight_kg=weight_kg, skill_level=skill_level,
                      bat_mass_kg=bat_mass_kg, bat_length_m=bat_length_m, handedness=handedness)
        # A caller (the upload script) may name the session; the page leaves it blank.
        name_ = (label or "").strip()[:80] or f"{len(swings)} swings"
        result["report_id"] = _save_for_user(request, athlete_id, 'batch', result, inputs, name_)
        return JSONResponse(content=result)
    except UploadTooLarge:
        return _too_large_response()
    except Exception:
        logger.exception("Batch analysis failed")
        return JSONResponse(status_code=500, content={"success": False, "error": MSG_FAILED})
    finally:
        shutil.rmtree(work, ignore_errors=True)


@app.post("/api/coach")
async def coach(request: Request):
    """Streaming conversational coach.

    The browser sends the already-computed report back as grounding; the API key
    lives only here, server-side. The model explains those numbers — it never
    computes biomechanics (see coach.py).
    """
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"error": "Expected a JSON body"})

    from coach import stream_reply
    return StreamingResponse(
        stream_reply(payload),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/coach/status")
def coach_status():
    """Which model the coach uses, and if it isn't ready, why (shown in the UI)."""
    from coach import coach_config, COACH_OFFLINE
    cfg = coach_config()
    if not cfg["enabled"]:
        logger.info("Coach disabled: %s", cfg["reason"])
    return {"enabled": cfg["enabled"],
            "reason": "" if cfg["enabled"] else COACH_OFFLINE}


@app.get("/style.css")
def serve_css():
    return FileResponse(os.path.join(FRONTEND_DIR, "style.css"))


@app.get("/app.js")
def serve_js():
    return FileResponse(os.path.join(FRONTEND_DIR, "app.js"))

@app.get("/body.svg")
def serve_body_svg():
    # The Coaching Focus heatmap fetches this by relative path; without an
    # explicit route it 404s whenever the app is served from the API backend
    # (only the GitHub Pages build has docs/ as the web root).
    return FileResponse(os.path.join(FRONTEND_DIR, "body.svg"), media_type="image/svg+xml")

app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
# Everything else in docs/ (the bone meshes, the demo swing JSON) at the web
# root, so the relative fetches in app.js resolve the same way they do on
# GitHub Pages. Mounted last so every /api route above wins.
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
