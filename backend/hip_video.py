"""When the hips start to turn, read from the swing video.

OpenCap's hip markers miss the early part of the hip turn: against lab motion
capture of the same swings (69 swings, 9 hitters, Nov 2026) the hips led the torso
by ~90 ms while OpenCap said ~0. The turn is visible in the video, as clothing
sliding across the hips. This module measures it there:

1. place the camera around the hitter from OpenCap's 2-D keypoints and 3-D markers;
2. measure pixel motion across the hips (dense optical flow) and fit it to a turning
   cylinder, which gives the turning speed with nothing trained;
3. average that with a linear model trained on the lab swings (hip_video_model.npz).

On hitters left out of training, the typical error in the hip start was 18 ms,
against 74 ms for OpenCap (65 swings, 8 hitters). The error is not even across
hitters: one with a very long, early hip turn read 88 ms short, and that turn 50
degrees short. That was also the only left-hander tested. Left-handers are read as the
mirrored right-hander, which did not explain the miss.

Limit, enforced below: the camera must stand in front of the hitter, 16-36 degrees
toward the catcher. Below 16 the lab swings hardly tested it (2 of 55), and 10 of 28
swings filmed there read torso-first against 1 of 50 above (five hitters, Dec 2026).

Runs on the coach's own device, in tools/upload_history.py or in the web page
(docs/hip/), and only numbers are uploaded. Needs opencv, numpy, scipy, pandas.
"""
import glob
import io
import os
import pickle
import re

import numpy as np
from scipy.signal import medfilt

from signals import butter_lowpass_filter as _lp, fill_gaps, hand_peak_time

VIEW_DEG = (16.0, 36.0)          # camera, degrees toward the hitter's back (right) side
MAX_POSE_ERR_PX = 6.0
_TAU = np.arange(-.30, .16, .005)
TT = np.arange(-.25, .081, .01)              # s from fastest hands
_FEAT_T = np.arange(-.45, .201, .01)
_B25 = {'Neck': 1, 'RShoulder': 2, 'RElbow': 3, 'RWrist': 4, 'LShoulder': 5, 'LElbow': 6, 'LWrist': 7,
        'midHip': 8, 'RHip': 9, 'RKnee': 10, 'RAnkle': 11, 'LHip': 12, 'LKnee': 13, 'LAnkle': 14,
        'LBigToe': 19, 'LHeel': 21, 'RBigToe': 22, 'RHeel': 24}


class _SafeUnpickler(pickle.Unpickler):
    """OpenCap writes plain dicts, lists and numpy arrays; nothing else may load."""
    OK = {(m, n) for m in ('numpy.core.multiarray', 'numpy._core.multiarray') for n in ('_reconstruct', 'scalar')} \
        | {('numpy', 'ndarray'), ('numpy', 'dtype'), ('collections', 'OrderedDict'), ('builtins', 'dict'),
           ('builtins', 'list'), ('numpy._core.numeric', '_frombuffer'), ('numpy.core.numeric', '_frombuffer')}

    def find_class(self, module, name):
        if (module, name) in self.OK:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'blocked {module}.{name}')


def _load(src):
    """src: a path, or the file's bytes."""
    if not isinstance(src, (bytes, bytearray)):
        with open(src, 'rb') as fh:
            src = fh.read()
    return _SafeUnpickler(io.BytesIO(src)).load()


class NotMeasured(Exception):
    """Why this swing's video gave no answer, in words for the user."""


def find_trials(session_dir):
    """{trial: {'Cam0': {'keypoints','calib','video'}, ...}} in an OpenCap download."""
    out = {}
    for kp in glob.glob(os.path.join(session_dir, '**', 'Videos', 'Cam*', 'OutputPkl', '*_keypoints.pkl'), recursive=True):
        cam_dir = os.path.dirname(os.path.dirname(kp))
        trial = os.path.basename(kp)[:-len('_keypoints.pkl')]
        vids = [v for v in glob.glob(os.path.join(glob.escape(os.path.join(cam_dir, 'InputMedia', trial)), '*'))
                if re.search(r'\.(mov|mp4)$', v, re.I) and '_sync' not in os.path.basename(v)]
        calib = os.path.join(cam_dir, 'cameraIntrinsicsExtrinsics.pickle')
        if vids and os.path.exists(calib):
            out.setdefault(trial, {})[os.path.basename(cam_dir)] = {'keypoints': kp, 'calib': calib, 'video': vids[0]}
    return out


def _hitter_keypoints(path):
    """(frames, 25, 3) for the hitter: largest person first, then the nearest to the last pick."""
    out, prev = [], None
    for people in _load(path):
        cands = [np.asarray(p['pose_keypoints_2d'], float).reshape(25, 3) for p in people]
        if not cands:
            out.append(np.full((25, 3), np.nan))
            continue
        if prev is None:
            k = max(cands, key=lambda c: np.ptp(c[c[:, 2] > .3, 1]) if (c[:, 2] > .3).any() else 0)
        else:
            k = min(cands, key=lambda c: np.nanmean(np.linalg.norm(c[c[:, 2] > .3, :2] - prev[c[:, 2] > .3], axis=1))
                    if (c[:, 2] > .3).any() else 1e9)
        out.append(k)
        prev = np.where((k[:, 2] > .3)[:, None], k[:, :2], prev if prev is not None else k[:, :2])
    return np.array(out)


def _xyz(trc, name):
    return np.column_stack([trc[f'{name}_{a}'].values.astype(float) for a in 'XYZ'])


def _pose(cv2, pts, kp, K, dist):
    """Camera pose and frame offset (keypoint frame = marker frame + offset)."""
    n = len(next(iter(pts.values())))

    def fit(off, every, tries):
        X, x = [], []
        for i in range(0, n, every):
            j = i + off
            if 0 <= j < len(kp):
                for m, b in _B25.items():
                    if m in pts and kp[j, b, 2] > .6 and np.isfinite(pts[m][i]).all():
                        X.append(pts[m][i])
                        x.append(kp[j, b, :2])
        if len(X) < 60:
            return None
        X, x = np.array(X, np.float64), np.array(x, np.float64)
        try:
            ok, rv, tv, inl = cv2.solvePnPRansac(X, x, K, dist, reprojectionError=12.0, iterationsCount=tries,
                                                 flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok or inl is None or len(inl) < 30:
                return None
            rv, tv = cv2.solvePnPRefineLM(X[inl[:, 0]], x[inl[:, 0]], K, dist, rv, tv)
        except cv2.error:
            return None
        p = cv2.projectPoints(X, rv, tv, K, dist)[0][:, 0]
        return float(np.median(np.linalg.norm(p - x, axis=1))), rv, tv, off
    best = None
    # A quick look at every 8th frame finds the neighbourhood; the last pass is exact.
    for step, span, every, tries in ((8, None, 8, 60), (3, 2, 8, 60), (1, 3, 2, 500)):
        if step == 1 and best:
            best = (1e9, *best[1:])
        offs = (range(-10, max(60, len(kp) - n + 30), step) if span is None
                else [best[3] + step * k for k in range(-span, span + 1)] if best else [])
        for off in offs:
            r = fit(off, every, tries)
            if r and (best is None or r[0] < best[0]):
                best = r
    return best


def pick_video(counts, cam, n_kp):
    """OpenCap downloads can have the two phones' videos swapped: match by frame count.
    counts: {camera folder: frames in the video found there}."""
    pick = min(counts, key=lambda c: (abs(counts[c] - n_kp), c != cam))
    if abs(counts[pick] - n_kp) > 3:
        raise NotMeasured('the video does not match its tracking file')
    return pick


def frames_needed(f0, fs):
    """Video frame numbers to read, and the step between compared frames."""
    step = max(1, int(round(fs / 120.0)))
    lo, hi = f0 - int(round(.31 * fs)), f0 + int(round(.17 * fs))
    return list(range(max(lo, 0), hi + step + 1, step)), step


def _pixel_turn(cv2, frames, kp, pose, pts_hip, K, dist, f0, fs, step):
    """Hip turning speed (deg/s, + = the swing's direction for a right-hander) on _TAU, two bands.
    frames: {frame number: grey image}."""
    err, rv, tv, off = pose
    dt = step / fs
    if len(frames) < 20:
        raise NotMeasured('the video ends before the swing')
    H, W = next(iter(frames.values())).shape
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    bands, rate, tt = {'hip': (-.10, .06), 'low': (.02, .16)}, {'hip': [], 'low': []}, []
    for i in sorted(frames):
        if i + step not in frames:
            continue
        m = pts_hip[int(np.clip(i - off, 0, len(pts_hip) - 1))]
        p = cv2.projectPoints(np.array([m, m + [0, .1, 0]]), rv, tv, K, dist)[0][:, 0]
        ppm = np.linalg.norm(p[1] - p[0]) / .1                      # pixels per metre at the hips
        k = kp[int(np.clip(i, 0, len(kp) - 1)), 8]
        c = k[:2] if k[2] > .3 else p[0]
        tt.append((i - f0 + step / 2) / fs)
        y0, y1 = max(0, int(c[1] - .10 * ppm) - 32), min(H, int(c[1] + .16 * ppm) + 32)
        x0, x1 = max(0, int(c[0] - .17 * ppm) - 32), min(W, int(c[0] + .17 * ppm) + 32)
        if y1 - y0 < 48 or x1 - x0 < 48:
            for b in bands:
                rate[b].append(np.nan)
            continue
        u = flow.calc(frames[i][y0:y1, x0:x1].copy(), frames[i + step][y0:y1, x0:x1].copy(), None)[..., 0]
        xs = (np.arange(x0, x1) - c[0]) / ppm
        g = np.abs(xs) < .15
        # A turning cylinder: its front moves fastest, its edges not at all.
        G = np.column_stack([np.ones(g.sum()), np.sqrt(np.maximum(.17 ** 2 - xs[g] ** 2, 0))])
        for b, (top, bot) in bands.items():
            y = np.median(u[max(0, int(c[1] + top * ppm) - y0):int(c[1] + bot * ppm) - y0], 0)[g] / ppm / dt
            w = np.ones(len(y))
            for _ in range(6):
                co = np.linalg.lstsq(G * w[:, None], y * w, rcond=None)[0]
                w = 1 / np.sqrt(np.maximum(np.abs(y - G @ co), .05))
            rate[b].append(np.degrees(co[1]))
    tt, out = np.array(tt), {}
    for b, r in rate.items():
        r = np.array(r)
        ok = np.isfinite(r)
        if ok.mean() < .7:
            raise NotMeasured('the hips leave the picture')
        r = medfilt(np.interp(tt, tt[ok], r[ok]), 5 if fs / step > 90 else 3)
        out[b] = np.interp(_TAU, tt, _lp(r, 12., fs / step))
    return out


def _model_inputs(trc, h):
    """OpenCap's own hip motion, as the trained model expects it (right-handers)."""
    t = trc['Time'].values.astype(float)
    fs = 1 / np.median(np.diff(t))

    def pt(n):
        return np.column_stack([_lp(v, 12., fs) for v in _xyz(trc, n).T])
    T, i0 = h + _FEAT_T, int(np.argmin(np.abs(t - (h - .35))))
    height = np.linalg.norm(pt('Neck') - (pt('LAnkle') + pt('RAnkle')) / 2, axis=1)[i0]
    rows = []
    for a, b in (('L.ASIS_study', 'r.ASIS_study'), ('LHip', 'RHip')):
        v = pt(a) - pt(b)
        ang = np.unwrap(-np.arctan2(v[:, 2], v[:, 0]))
        rows += [np.interp(T, t, np.degrees(np.gradient(ang, 1 / fs))) / 500, np.interp(T, t, ang - ang[i0]),
                 np.interp(T, t, v[:, 1] / height) * 3]
    return np.concatenate(rows)


def half_rise(v):
    """Time (ms from fastest hands) a turn reaches half its peak speed, on TT."""
    v = np.where(TT <= .05, v, -1e9)
    p = int(np.argmax(v))
    below = np.flatnonzero(v[:p + 1] < .5 * v[p])
    if not len(below):
        raise NotMeasured('the turn had already started where the measurement begins')
    i = below[-1]
    return float((TT[i] + .01 * (.5 * v[p] - v[i]) / (v[i + 1] - v[i])) * 1e3)


_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hip_video_model.npz'))
        _MODEL = {k: z[k] for k in z.files}
    return _MODEL


def view_angle(trc, rv, tv, cv2):
    """Camera direction in degrees: 0 = in front of the chest, + = the hitter's right."""
    r = np.nanmedian(_xyz(trc, 'RHip')[:20] - _xyz(trc, 'LHip')[:20]
                     + _xyz(trc, 'RShoulder')[:20] - _xyz(trc, 'LShoulder')[:20], 0)
    r[1] = 0
    r /= np.linalg.norm(r)
    f = np.cross([0, 1, 0], r)
    C = (-cv2.Rodrigues(rv)[0].T @ np.ravel(tv)) - np.nanmedian(_xyz(trc, 'midHip')[:20], 0)
    return float(np.degrees(np.arctan2(C @ r, C @ f)))


def turns_left(trc, h):
    """True for a left-hander's swing: the shoulders turn clockwise seen from above."""
    t = trc['Time'].values.astype(float)
    v = _xyz(trc, 'L_shoulder_study') - _xyz(trc, 'r_shoulder_study')
    a = np.unwrap(-np.arctan2(v[:, 2], v[:, 0]))
    return float(np.interp(h + .03, t, a) - np.interp(h - .15, t, a)) < 0


# A left-hander is read as the right-hander in the mirror: markers, keypoints, camera
# and video are all reflected, so nothing downstream knows the difference.
_MIRROR_KP = list(range(25))
for _a, _b in ((15, 16), (17, 18), (2, 5), (3, 6), (4, 7), (9, 12), (10, 13), (11, 14), (22, 19), (23, 20), (24, 21)):
    _MIRROR_KP[_a], _MIRROR_KP[_b] = _b, _a


def _other_side(marker):
    m = re.match(r'([LRlr])([._].*|[A-Z].*)$', marker)
    return {'L': 'r', 'r': 'L'}.get(m[1], m[1]) + m[2] if m and m[2][0] in '._' else \
        {'L': 'R', 'R': 'L'}.get(m[1], m[1]) + m[2] if m else marker


def mirror_markers(trc):
    out = trc.copy()
    for c in trc.columns:
        name, _, axis = c.rpartition('_')
        src = f'{_other_side(name)}_{axis}'
        if axis in ('X', 'Y', 'Z') and name and src in trc.columns:
            out[c] = trc[src].values * (-1 if axis == 'X' else 1)
    return out


def _mirror_camera(kp, K, dist, width):
    kp, K, dist = kp[:, _MIRROR_KP].copy(), K.copy(), dist.copy()
    kp[..., 0] = width - 1 - kp[..., 0]
    K[0, 2] = width - 1 - K[0, 2]
    if len(dist) > 3:
        dist[3] = -dist[3]              # the sideways tangential term
    return kp, K, dist


def agree_on_side(hips):
    """Drop swings that turned the other way from most of the same hitter's (for when
    the batting side isn't known): those are tracking errors. Returns how many."""
    left = sum(v['left'] for v in hips.values())
    odd = [k for k, v in hips.items() if v['left'] != (left * 2 > len(hips))]
    for k in odd:
        del hips[k]
    return len(odd)


def plan(trc, cams, counts, handedness=None):
    """Everything up to reading the video: which one, and which frames.

    trc: marker table; cams: {camera: {'keypoints','calib'}} (paths or bytes);
    counts: {camera: frames in its video}; handedness: 'right', 'left' or None to
    go by the way the shoulders turn. Raises NotMeasured."""
    import cv2
    trc = fill_gaps(trc)
    h = hand_peak_time(trc)
    if h is None:
        raise NotMeasured('no hand markers')
    t = trc['Time'].values.astype(float)
    fs = 1 / np.median(np.diff(t))
    left = turns_left(trc, h)
    if handedness and left != (handedness == 'left'):
        raise NotMeasured(f'the shoulders turned the wrong way for a {handedness}-handed hitter (check their batting side)')
    if left:
        trc = mirror_markers(trc)
    pts = {m: _xyz(trc, m) for m in _B25 if f'{m}_X' in trc.columns}
    why, best = 'no phone stood across the plate, 16-36 degrees toward the catcher', None
    for cam, files in sorted(cams.items()):
        kp = _hitter_keypoints(files['keypoints'])
        cal = _load(files['calib'])
        K, dist = np.asarray(cal['intrinsicMat'], float), np.asarray(cal['distortion'], float).ravel()
        if left:
            # OpenCap may store the size of the unrotated image; the centre tells which side is the width.
            size = np.ravel(cal['imageSize']).astype(float)
            width = min(size, key=lambda w: abs(w / 2 - K[0, 2]))
            kp, K, dist = _mirror_camera(kp, K, dist, width)
        pose = _pose(cv2, pts, kp, K, dist)
        if pose is None or pose[0] > MAX_POSE_ERR_PX:
            why = 'the camera position could not be worked out'
            continue
        az = view_angle(trc, pose[1], pose[2], cv2)
        if VIEW_DEG[0] <= az < VIEW_DEG[1] and (best is None or pose[0] < best[1][0]):
            best = (cam, pose, kp, K, dist, az)
    if best is None:
        raise NotMeasured(why)
    f0 = int(round((h - t[0]) * fs)) + best[1][3]
    need, step = frames_needed(f0, fs)
    return {'trc': trc, 'h': h, 't': t, 'fs': fs, 'hip3d': pts['midHip'], 'cam': best, 'f0': f0, 'step': step,
            'left': left, 'frames': need, 'video': pick_video(counts, best[0], len(best[2]))}


def finish(p, frames):
    """The measurement, once the frames plan() asked for are read. Returns numbers only:
    {'t','hip','lead_ms','left','camera_deg','fit_px'}. Raises NotMeasured."""
    import cv2
    cam, pose, kp, K, dist, az = p['cam']
    trc, h, t, fs = p['trc'], p['h'], p['t'], p['fs']
    if p['left']:
        frames = {i: np.ascontiguousarray(f[:, ::-1]) for i, f in frames.items()}
    px = _pixel_turn(cv2, frames, kp, pose, p['hip3d'], K, dist, p['f0'], fs, p['step'])
    m = _model()
    hip, low = np.interp(TT, _TAU, px['hip']), np.interp(TT, _TAU, px['low'])
    x = np.concatenate([hip / 500, low / 500, _model_inputs(trc, h)])
    curve = .5 * float(m['gain']) * hip + .5 * (m['mean'] + (x - m['mu']) / m['sd'] @ m['W'])
    sh = _xyz(trc, 'L_shoulder_study') - _xyz(trc, 'r_shoulder_study')
    torso = np.interp(h + TT, t, np.degrees(np.gradient(np.unwrap(
        -np.arctan2(_lp(sh[:, 2], 15., fs), _lp(sh[:, 0], 15., fs))), 1 / fs)))
    if curve[TT <= .05].max() < 200 or torso.max() < 200:
        raise NotMeasured('not a full swing')
    lead = half_rise(torso) - half_rise(curve)
    if abs(lead) > 220:
        raise NotMeasured('no clear start to the turn')
    return {'t': [round(float(v), 4) for v in h + TT], 'hip': [round(float(v), 1) for v in curve],
            'lead_ms': round(float(lead), 1), 'left': bool(p['left']),
            'camera_deg': round(az, 1), 'fit_px': round(pose[0], 1)}


def measure(trc, cams, handedness=None):
    """One swing from files on disk. cams: one find_trials() entry."""
    import cv2
    counts = {c: int(cv2.VideoCapture(v['video']).get(cv2.CAP_PROP_FRAME_COUNT)) for c, v in cams.items()}
    p = plan(trc, cams, counts, handedness)
    cap, frames, want = cv2.VideoCapture(cams[p['video']]['video']), {}, set(p['frames'])
    for i in range(p['frames'][-1] + 1):
        ok, im = cap.read()
        if not ok:
            break
        if i in want:
            frames[i] = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return finish(p, frames)


def parse_upload(text):
    """{trial stem (lower case): measurement} from an upload's JSON, or ValueError.

    Numbers only, checked: this arrives from outside the server."""
    import json
    if len(text) > 400_000:
        raise ValueError('hip video data is too large')
    raw = json.loads(text)
    if not isinstance(raw, dict) or len(raw) > 200:
        raise ValueError('hip video data is not in the expected form')
    out = {}
    for k, v in raw.items():
        t, hip = np.asarray(v['t'], float), np.asarray(v['hip'], float)
        lead = float(v['lead_ms'])
        if (t.shape != (len(TT),) or hip.shape != t.shape or not np.isfinite(t).all() or not np.isfinite(hip).all()
                or not (np.diff(t) > 0).all() or np.abs(hip).max() > 3000 or not abs(lead) <= 220):
            raise ValueError('hip video data is out of range')
        out[str(k).lower()] = {'t': t, 'hip': hip, 'lead_ms': lead}
    return out
