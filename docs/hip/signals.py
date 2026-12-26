"""Small signal helpers shared by the analyzer and hip_video.py.

Kept apart from analyzer.py so the website can run hip_video.py in the browser
without loading the whole analyzer. docs/hip/ holds copies of this file and
hip_video.py; test_hip_video.py checks they match (tools/sync_hip.sh copies them).
"""
import io
from typing import Optional, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.signal import butter, filtfilt
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def butter_lowpass_filter(data, cutoff, fs, order=4):
    """Zero-lag 4th order Butterworth low-pass filter (Biomechanics standard)"""
    nyq = 0.5 * fs
    if cutoff >= nyq:
        return data
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    y = filtfilt(b, a, data)
    return y


# Fastest a wrist can actually move. Wrist speeds in batting peak around
# 9-13 m/s (20-30 mph); the barrel, not the wrist, reaches 30+ m/s. A single
# frame implying more than this is a tracking jump (typically the lead wrist
# wrapping behind the body in the follow-through), not motion.
MAX_WRIST_SPEED_MPS = 22.0


def despike_marker(xyz: np.ndarray, t: np.ndarray, max_speed: float = MAX_WRIST_SPEED_MPS,
                   passes: int = 3) -> Tuple[np.ndarray, int]:
    """Replace frames a marker reaches by an impossible one-frame jump with
    values interpolated from the surrounding frames. Returns (xyz, frames fixed)."""
    x = np.array(xyz, dtype=float, copy=True)
    t = np.asarray(t, dtype=float)
    fixed = 0
    for _ in range(passes):
        step = np.linalg.norm(np.diff(x, axis=0), axis=1) / np.maximum(np.diff(t), 1e-9)
        bad = np.zeros(len(x), bool)
        bad[1:] |= step > max_speed
        if not bad.any():
            break
        good = ~bad
        if good.sum() < 2:
            break
        for k in range(3):
            x[bad, k] = np.interp(t[bad], t[good], x[good, k])
        fixed += int(bad.sum())
    return x, fixed


def fill_gaps(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Missing samples (NaN) interpolated linearly from their neighbours, with the
    first/last valid value held at the edges. Every filter downstream (Butterworth,
    Savitzky-Golay) fails or smears NaN over the whole series otherwise: one NaN in
    pelvis_rotation raised ValueError (an HTTP 500), one in a wrist made hand speed
    NaN. Returns the frame unchanged when nothing is missing; attrs are kept."""
    if df is None or len(df) == 0:
        return df
    num = df.select_dtypes(include=[np.number]).columns
    if not df[num].isna().any().any():
        return df
    attrs = dict(df.attrs)
    out = df.copy()
    for c in num:
        if out[c].isna().any() and out[c].notna().any():
            out[c] = out[c].interpolate(method='linear', limit_direction='both')
    out.attrs.update(attrs)
    return out


def hand_peak_time(trc_df) -> Optional[float]:
    """Time (s) the two wrists move fastest together, or None without wrist
    markers. Both hands hold the bat, so the swing is where the SLOWER wrist is
    fastest: a tracking burst on one wrist cannot move it. Used both to crop the
    recording to the swing (main._crop_to_swing) and to time hand speed.

    The speeds are low-passed at 6 Hz for TIMING only. A swing keeps both hands
    fast for ~0.1 s; follow-through tracking loss is a 30-50 ms burst that can
    drag the slower wrist along with it. At 12 Hz such a burst out-ranked the
    swing on Mateo 1010_4 (39 mph, 0.5 s after a 813 deg/s pelvis peak) and
    Sean 1011; at 6 Hz the swing wins on both. Hand SPEED is still read from the
    15 Hz signal (calculate_trc_metrics)."""
    if trc_df is None:
        return None
    trc_df = fill_gaps(trc_df)
    tcol = 'Time' if 'Time' in trc_df.columns else 'time' if 'time' in trc_df.columns else None
    wrists = [w for w in ('LWrist', 'RWrist') if all(f'{w}_{x}' in trc_df.columns for x in 'XYZ')]
    if not tcol or not wrists or len(trc_df) < 16 or not HAS_SCIPY:
        return None
    tt = trc_df[tcol].values.astype(float)
    b, a = butter(4, min(6.0 / (0.5 / float(np.median(np.diff(tt)))), 0.99), btype='low')
    speed = np.min([np.linalg.norm(np.gradient(
        filtfilt(b, a, despike_marker(trc_df[[f'{w}_{x}' for x in 'XYZ']].values.astype(float), tt)[0], axis=0),
        tt, axis=0), axis=1) for w in wrists], axis=0)
    return float(tt[int(np.argmax(speed))])


def read_trc(text: str) -> pd.DataFrame:
    """An OpenCap .trc as one row per frame: Time, <marker>_X/_Y/_Z in metres."""
    lines = text.splitlines()
    names = [n.strip() for n in lines[3].split('\t')[2:] if n.strip()]
    units = dict(zip([c.strip() for c in lines[1].split('\t')], [c.strip() for c in lines[2].split('\t')])).get('Units')
    d = pd.read_csv(io.StringIO('\n'.join(l for l in lines[5:] if l.strip())), sep='\t', header=None)
    d = d.iloc[:, :2 + 3 * len(names)].astype(float)
    d.columns = ['Frame', 'Time'] + [f'{n}_{a}' for n in names for a in 'XYZ']
    if units == 'mm':
        d.iloc[:, 2:] *= 0.001
    return d
