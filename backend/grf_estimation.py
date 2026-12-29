"""
grf_estimation.py
-----------------
Estimates ground reaction forces (GRFs) from whole-body center of mass (CoM)
kinematics using Newton's second law: F_net = m * a_com.

Method:
  1. Compute whole-body CoM from 63 TRC markers using de Leva (1996) segment
     mass fractions and the marker-defined segment endpoints.
  2. Double-differentiate CoM position to get acceleration.
  3. F_net = m * a_com  (vertical: subtract gravity to get GRF_vert)
  4. Distribute between lead and trail foot using foot marker proximity to ground.

Validation context:
  OpenCap's full dynamic simulation achieves GRF MAE = 6.2% BW
  (Uhlrich et al. 2023, PLOS Computational Biology).
  This simplified CoM method typically achieves ~10-15% BW MAE for
  vertical GRF and ~20-25% for horizontal — sufficient for pelvis
  residual reduction in inverse dynamics.

Reference:
  Fluit R et al. (2014) Prediction of ground reaction forces and moments
  during various activities of daily living. J Biomech 47(10):2321-2329.
  Shahabpoor E & Pavic A (2017) Estimation of GRF from body CoM acceleration.
"""
import numpy as np
import pandas as pd
from typing import Optional

try:
    from scipy.signal import butter, filtfilt, savgol_filter
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

# de Leva 1996 segment mass fractions (male) and CoM proximal fraction
# Keys map to pairs of TRC markers defining the segment's proximal/distal ends
SEGMENT_DEFS = {
    # (proximal_marker, distal_marker, mass_fraction, com_proximal_fraction)
    'head':        ('Neck',       'Neck',        0.0694, 0.50),
    'trunk':       ('midHip',     'Neck',        0.4346, 0.50),
    'r_upper_arm': ('RShoulder',  'RElbow',      0.0271, 0.574),
    'l_upper_arm': ('LShoulder',  'LElbow',      0.0271, 0.574),
    'r_forearm':   ('RElbow',     'RWrist',      0.0162, 0.457),
    'l_forearm':   ('LElbow',     'LWrist',      0.0162, 0.457),
    'r_hand':      ('RWrist',     'RWrist',      0.0061, 0.50),
    'l_hand':      ('LWrist',     'LWrist',      0.0061, 0.50),
    'r_thigh':     ('RHip',       'RKnee',       0.1416, 0.433),
    'l_thigh':     ('LHip',       'LKnee',       0.1416, 0.433),
    'r_shank':     ('RKnee',      'RAnkle',      0.0433, 0.433),
    'l_shank':     ('LKnee',      'LAnkle',      0.0433, 0.433),
    'r_foot':      ('RAnkle',     'RBigToe',     0.0137, 0.50),
    'l_foot':      ('LAnkle',     'LBigToe',     0.0137, 0.50),
}


def _get_marker(trc_df: pd.DataFrame, name: str):
    """Return (N,3) array for a marker, or None if it is not in the file."""
    cols = [f'{name}_X', f'{name}_Y', f'{name}_Z']
    if all(c in trc_df.columns for c in cols):
        return trc_df[cols].values.astype(float)
    return None


# Segments whose absence makes a whole-body centre of mass meaningless.
_REQUIRED_SEGMENTS = ('trunk',)
MAX_MISSING_MASS_FRAC = 0.15


def compute_com(trc_df: pd.DataFrame) -> np.ndarray:
    """
    Compute whole-body CoM trajectory (N,3) from TRC marker data.
    Uses de Leva 1996 segment mass fractions.

    A segment whose markers are missing is left out and the remaining
    fractions renormalised. Silently placing it at the origin (as before)
    pulled the centre of mass tens of centimetres off. Raises ValueError when
    the trunk is missing or more than MAX_MISSING_MASS_FRAC of body mass is.
    """
    com = np.zeros((len(trc_df), 3))
    total_mass_frac = 0.0
    missing = []

    for seg, (prox, dist, mf, cf) in SEGMENT_DEFS.items():
        p = _get_marker(trc_df, prox)
        d = _get_marker(trc_df, dist)
        if p is None or d is None:
            missing.append(seg)
            continue
        seg_com = p + cf * (d - p)
        com += mf * seg_com
        total_mass_frac += mf

    missing_frac = sum(SEGMENT_DEFS[m][2] for m in missing)
    if any(m in missing for m in _REQUIRED_SEGMENTS) or missing_frac > MAX_MISSING_MASS_FRAC:
        raise ValueError('cannot build a whole-body centre of mass: markers missing for '
                         + ', '.join(missing) + f' ({100 * missing_frac:.0f}% of body mass)')
    com /= total_mass_frac
    return com


def estimate_grf(trc_df: pd.DataFrame, body_mass_kg: float,
                 cutoff_hz: float = 10.0) -> dict:
    """
    Estimate ground reaction forces from whole-body CoM kinematics.

    Parameters
    ----------
    trc_df       : DataFrame from load_trc_file (must have Time column)
    body_mass_kg : subject mass
    cutoff_hz    : low-pass filter cutoff for CoM (default 10 Hz)

    Returns
    -------
    dict with:
        com_pos   : (N,3) CoM position (m)
        com_vel   : (N,3) CoM velocity (m/s)
        com_acc   : (N,3) CoM acceleration (m/s²)
        grf_total : (N,3) net GRF vector (N)  [x=AP, y=vert, z=ML]
        grf_vert  : (N,)  vertical GRF (N)
        grf_ap    : (N,)  anterior-posterior GRF (N)
        grf_ml    : (N,)  mediolateral GRF (N)
        peak_grf_vert_N   : float
        peak_grf_vert_BW  : float  (fraction of body weight)
        impulse_Ns        : float  (vertical GRF impulse)
        lead_foot_contact_frames : array of frame indices where lead foot is primary contact
        trail_foot_contact_frames: array of frame indices where trail foot is primary contact
    """
    g = 9.81
    time = trc_df['Time'].values
    dt = float(np.diff(time).mean())
    fs = 1.0 / dt

    com = compute_com(trc_df)

    # Filter CoM position
    if HAS_SCIPY:
        nyq = 0.5 * fs
        cut = min(cutoff_hz / nyq, 0.99)
        b, a = butter(4, cut, btype='low')
        com_f = np.column_stack([filtfilt(b, a, com[:, i]) for i in range(3)])
        # Savitzky-Golay differentiation
        w = max(11, int(0.10 * fs) | 1)
        vel = np.column_stack([savgol_filter(com_f[:, i], w, 3, deriv=1, delta=dt)
                                for i in range(3)])
        acc = np.column_stack([savgol_filter(com_f[:, i], w, 3, deriv=2, delta=dt)
                                for i in range(3)])
    else:
        com_f = com
        vel = np.gradient(com, dt, axis=0)
        acc = np.gradient(vel, dt, axis=0)

    # F_net = m * a_com
    # GRF_vert = m * (a_y + g)  [y is vertical in OpenCap]
    # GRF_AP   = m * a_x
    # GRF_ML   = m * a_z
    # Total GRF vector must include body weight: F_grf = m·(a − g_vec) with
    # g_vec = (0, −g, 0). This array previously omitted gravity (m·a only), so
    # anything consuming grf_total — the bottom-up ID chain — never saw body
    # weight: a motionless standing athlete read 0 N of ground force.
    grf = body_mass_kg * acc
    grf[:, 1] += body_mass_kg * g
    grf_vert = body_mass_kg * (acc[:, 1] + g)  # add gravity back
    grf_ap   = body_mass_kg * acc[:, 0]
    grf_ml   = body_mass_kg * acc[:, 2]

    # Foot contact detection: foot is in contact when its Y position is near minimum
    r_heel = _get_marker(trc_df, 'RHeel')
    l_heel = _get_marker(trc_df, 'LHeel')
    r_heel_y = r_heel[:, 1] if np.any(r_heel) else np.zeros(len(trc_df))
    l_heel_y = l_heel[:, 1] if np.any(l_heel) else np.zeros(len(trc_df))

    # Contact threshold: within 2cm of minimum heel height
    r_contact = r_heel_y < (np.min(r_heel_y) + 0.02)
    l_contact = l_heel_y < (np.min(l_heel_y) + 0.02)

    peak_vert = float(np.max(grf_vert))
    # np.trapz was removed in NumPy 2.x; np.trapezoid is the drop-in replacement.
    _trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
    impulse   = float(_trapz(np.maximum(grf_vert, 0), time))

    return {
        'com_pos':   com_f,
        'com_vel':   vel,
        'com_acc':   acc,
        'grf_total': grf,
        'grf_vert':  grf_vert,
        'grf_ap':    grf_ap,
        'grf_ml':    grf_ml,
        'peak_grf_vert_N':  peak_vert,
        'peak_grf_vert_BW': peak_vert / (body_mass_kg * g),
        'impulse_Ns': impulse,
        'r_foot_contact': r_contact,
        'l_foot_contact': l_contact,
    }


# Peak vertical force was checked against the Cal Poly MBL force plates on 74 swings
# from 8 hitters (Nov 2026; research/ground_force). At 5 Hz the peak is typically
# within 0.10 body weights (80 % within 0.21) and unbiased; at 10 Hz it read 0.44
# too high. Searched only around the swing, as it was tested.
PEAK_FORCE_CUTOFF_HZ = 5.0
PEAK_FORCE_WINDOW_S = (-0.45, 0.25)      # from the fastest hands


def peak_vertical_force_bw(trc_df: pd.DataFrame, hands_time_s: float) -> Optional[float]:
    """Peak vertical ground force during the swing, in body weights, or None."""
    time = trc_df['Time'].values.astype(float)
    if hands_time_s is None or not HAS_SCIPY or len(time) < 30:
        return None
    dt = float(np.median(np.diff(time)))
    lo, hi = hands_time_s + PEAK_FORCE_WINDOW_S[0], hands_time_s + PEAK_FORCE_WINDOW_S[1]
    # The filter needs motion on both sides of what is read from it.
    if lo - time[0] < 0.1 or time[-1] - hi < 0.1:
        return None
    b, a = butter(4, PEAK_FORCE_CUTOFF_HZ * 2 * dt, btype='low')
    y = filtfilt(b, a, compute_com(trc_df)[:, 1])
    force = 1.0 + np.gradient(np.gradient(y, dt), dt) / 9.81
    inside = (time >= lo) & (time <= hi)
    return float(force[inside].max())


def grf_summary(grf_result: dict, body_mass_kg: float, peak_bw: Optional[float] = None) -> dict:
    """Scalar summary suitable for API response. peak_bw: peak_vertical_force_bw()."""
    g = 9.81
    bw = body_mass_kg * g
    return {
        'peak_grf_vert_N':   round(peak_bw * bw, 1) if peak_bw else 0.0,
        'peak_grf_vert_BW':  round(peak_bw, 3) if peak_bw else 0.0,
        'peak_grf_ap_N':     round(float(np.max(np.abs(grf_result['grf_ap']))), 1),
        'peak_grf_ml_N':     round(float(np.max(np.abs(grf_result['grf_ml']))), 1),
        'impulse_Ns':        round(grf_result['impulse_Ns'], 1),
        'method': 'whole_body_CoM_Newton (F=ma_com)',
        'expected_accuracy': 'peak vertical typically within 0.10 BW of force plates (74 swings, 8 hitters)',
        'sideways_validated': False,
    }


if __name__ == '__main__':
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from backend.analyzer import RefinedHittingOptimizer

    trc_path = os.path.expanduser(
        '~/Desktop/OpenCapData_94fba876-8deb-4074-afe5-8d7872fec1ae'
        '/MarkerData/swing_lower_first.trc')

    opt = RefinedHittingOptimizer(82, 1.83)
    trc = opt.load_trc_file(trc_path)

    result = estimate_grf(trc, body_mass_kg=83.9)
    summary = grf_summary(result, 83.9)

    print('=== GRF ESTIMATION FROM CoM KINEMATICS ===')
    for k, v in summary.items():
        print(f'  {k:<35} {v}')

    # Welch 1995 reports front foot GRF = 123% BW for adult hitters
    print(f'\n  Welch 1995 reference: front foot GRF = 123% BW')
    print(f'  Our estimate: {summary["peak_grf_vert_BW"]*100:.1f}% BW')
