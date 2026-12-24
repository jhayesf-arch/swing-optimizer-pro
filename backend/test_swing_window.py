"""Swing-window, sequencing and signal-hygiene regressions (analyzer.py).

Run: python -c "import test_swing_window as t; [getattr(t, n)() for n in dir(t) if n.startswith('test_')]"

Synthetic captures with a known answer, so the checks need no capture file.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyzer import RefinedHittingOptimizer, assess_capture_quality  # noqa: E402

FS = 120.0


def _ramp(t, t0, w):
    return 0.5 * (1 - np.cos(np.clip((t - t0) / w, 0, 1) * np.pi))


def _mot(pelvis_deg, lumbar_deg, fs=FS, extra=None):
    n = len(pelvis_deg)
    df = pd.DataFrame({'time': np.arange(n) / fs, 'pelvis_rotation': pelvis_deg,
                       'lumbar_rotation': lumbar_deg,
                       'pelvis_tilt': np.zeros(n), 'pelvis_list': np.zeros(n),
                       'pelvis_tx': np.zeros(n), 'pelvis_ty': np.full(n, 0.95), 'pelvis_tz': np.zeros(n),
                       'lumbar_bending': np.zeros(n), 'lumbar_extension': np.zeros(n)})
    for c in ('arm_flex_r', 'arm_flex_l', 'elbow_flex_r', 'elbow_flex_l', 'arm_add_r', 'arm_add_l',
              'arm_rot_r', 'arm_rot_l', 'hip_flexion_r', 'hip_flexion_l', 'knee_angle_r', 'knee_angle_l',
              'ankle_angle_r', 'ankle_angle_l'):
        df[c] = 0.0
    for k, v in (extra or {}).items():
        df[k] = v
    return df


def _opt():
    return RefinedHittingOptimizer(81, 1.83, skill_level='college', handedness='right')


def test_pelvis_peak_is_the_swing_near_the_hands_not_a_later_unwind():
    # Swing: pelvis opens 70 deg over 0.25 s from t=1.0 s; hands at contact 1.25 s.
    # Then, 0.7 s later, a faster reverse unwind (-120 deg in 0.15 s) while walking off.
    n = int(3.0 * FS)
    t = np.arange(n) / FS
    pelvis = 70 * _ramp(t, 1.0, 0.25) - 120 * _ramp(t, 1.95, 0.15)
    lumbar = 20 * _ramp(t, 1.05, 0.22)
    r = _opt().calculate_rotational_torques_refined(_mot(pelvis, lumbar), hand_speed_peak_time_s=1.25)
    pk_t = r['peak_pelvis_frame'] / FS
    assert 1.05 < pk_t < 1.25, pk_t                                  # true peak ~1.125 s
    # 70 deg over 0.25 s (cosine ramp) peaks at 70*pi/(2*0.25) = 440 deg/s
    assert 380 < r['peak_pelvis_omega_3d_deg_s'] < 470, r['peak_pelvis_omega_3d_deg_s']
    assert r['swing_start_frame'] < r['contact_frame'], (r['swing_start_frame'], r['contact_frame'])
    assert abs(r['contact_frame'] / FS - 1.25) < 0.01


def test_contact_before_swing_start_marks_the_capture_unusable():
    # Hands peak at 1.25 s, but the pelvis only starts turning after that: the
    # segmentation cannot be trusted, so the capture is unusable (not clamped).
    n = int(3.0 * FS)
    t = np.arange(n) / FS
    pelvis = 60 * _ramp(t, 1.28, 0.12)
    lumbar = 15 * _ramp(t, 1.30, 0.12)
    r = _opt().calculate_rotational_torques_refined(_mot(pelvis, lumbar), hand_speed_peak_time_s=1.25)
    assert r['contact_frame'] != r['swing_start_frame']
    assert r['contact_before_swing_start'] is True
    cq = assess_capture_quality(r, {}, has_markers=True, dt=1 / FS)
    assert cq['usable'] is False, cq
    assert any('contact' in s for s in cq['reasons']), cq['reasons']


def _wrists_trc(fs, n, bumps):
    """Two-wrist .trc whose speeds are Gaussian bumps: bumps = {name: [(t, v, w)]}."""
    t = np.arange(n) / fs
    cols = {'Frame': np.arange(1, n + 1), 'Time': t}
    for name in ('RWrist', 'LWrist'):
        sp = sum(v * np.exp(-0.5 * ((t - tc) / w) ** 2) for tc, v, w in bumps.get(name, []))
        cols[f'{name}_X'] = np.cumsum(sp + 0 * t) / fs
        cols[f'{name}_Y'] = np.full(n, 1.0)
        cols[f'{name}_Z'] = np.zeros(n)
    return pd.DataFrame(cols)


def test_one_wrist_burst_before_the_swing_is_not_hand_speed():
    # Talen 1007: the right wrist alone reads 26.6 mph ~0.5 s before the swing
    # while the left reads 0.6 mph. Both wrists then swing together at ~10 m/s.
    trc = _wrists_trc(FS, 300, {'RWrist': [(0.5, 12.0, 0.04), (1.0, 10.0, 0.08)],
                                'LWrist': [(1.0, 9.0, 0.08)]})
    m = _opt().calculate_trc_metrics(trc)
    assert abs(m['hand_speed_peak_time_s'] - 1.0) < 0.05, m['hand_speed_peak_time_s']
    assert 9.5 < m['max_hand_speed_mps'] < 10.5, m['max_hand_speed_mps']


def test_transition_is_the_last_pelvis_reversal_before_the_peak():
    # Load: the pelvis turns back 15 deg (0.6-0.95 s), then fires 85 deg.
    # Top of the backswing = where pelvis omega changes sign, ~0.95 s, which is
    # BEFORE swing start (a speed threshold, by definition past the top).
    n = int(2.5 * FS)
    t = np.arange(n) / FS
    pelvis = -15 * _ramp(t, 0.6, 0.35) + 85 * _ramp(t, 0.95, 0.30)
    lumbar = -25 * _ramp(t, 0.97, 0.12) + 25 * _ramp(t, 1.15, 0.20)   # trunk lags: separation grows
    r = _opt().calculate_rotational_torques_refined(_mot(pelvis, lumbar), hand_speed_peak_time_s=1.30)
    tr, ss = r['transition_frame'], r['swing_start_frame']
    assert abs(tr / FS - 0.95) < 0.03, tr / FS
    assert tr < ss < r['peak_pelvis_frame'], (tr, ss, r['peak_pelvis_frame'])
    assert r['x_factor_stretch_deg'] > 15.0, r['x_factor_stretch_deg']


def test_a_trunk_burst_after_contact_does_not_void_the_sequence():
    # Aiden 1009_6: one clean torso peak in the swing, then a tracking burst
    # ~180 ms after contact. The stability check looks at the swing (to contact
    # + 150 ms), so the burst in the follow-through must not flag the torso.
    n = int(2.5 * FS)
    t = np.arange(n) / FS
    pelvis = 85 * _ramp(t, 1.0, 0.25)
    lumbar = 30 * _ramp(t, 1.03, 0.20) + 28 * _ramp(t, 1.26, 0.06)
    r = _opt().calculate_rotational_torques_refined(_mot(pelvis, lumbar), hand_speed_peak_time_s=1.10)
    tor = r['torso_omega_abs_deg_s']
    assert tor[int(1.27 * FS):int(1.31 * FS)].max() > 0.6 * tor[int(1.0 * FS):int(1.25 * FS)].max()   # the burst is there
    assert r['torso_signal_unstable'] is False


def _upsample(df, tcol, k=2):
    """The same capture at k x the frame rate (cubic spline through every sample)."""
    from scipy.interpolate import CubicSpline
    t = df[tcol].values.astype(float)
    tn = np.linspace(t[0], t[-1], (len(t) - 1) * k + 1)
    cols = {c: tn if c == tcol else (np.arange(len(tn)) + 1) if c == 'Frame'
            else CubicSpline(t, df[c].values.astype(float))(tn) for c in df.columns}
    out = pd.DataFrame(cols)[list(df.columns)]
    out.attrs.update(df.attrs)
    return out


def test_sequence_verdict_does_not_depend_on_the_frame_rate():
    # Torso peaks 6 ms before the pelvis: inside the ~8 ms resolution limit. With
    # a 1-FRAME tolerance this was "proper / indeterminate" at 120 Hz and
    # "reversed / determinate" at 240 Hz for the same motion.
    t = np.arange(int(2.5 * FS)) / FS
    mot120 = _mot(85 * _ramp(t, 1.0, 0.25), 40 * _ramp(t, 0.981, 0.25))
    out = []
    for mot in (mot120, _upsample(mot120, 'time')):
        r = _opt().calculate_rotational_torques_refined(mot, hand_speed_peak_time_s=1.2)
        assert -7.0 < r['sequence_timing_ms'] < -5.0, r['sequence_timing_ms']
        out.append((r['proper_sequence'], r['sequence_indeterminate'], r['torso_signal_unstable']))
    assert out[0] == out[1], out


def test_real_120hz_trials_and_their_240hz_resamples_agree():
    # Ethan 1003_7 (OpenCap, 120 Hz): proper_sequence flipped True -> False and
    # the swing score 57.9 -> 52.7 when the same trial was resampled to 240 Hz.
    # Over all of Ethan's trials the sequence timing must agree to ~1 ms, and the
    # verdict must agree wherever the timing is not within 1 ms of the tolerance
    # itself (a knife-edge trial can fall either side of any threshold).
    from analyzer import SEQUENCE_TOL_S
    base = os.environ.get('SWING_DATA', '/tmp/claude-0/-home-user-swing-optimizer-pro/'
                          '715982cf-832c-5b43-aaf0-1a0a354478dd/scratchpad/cuesta/raw')
    import glob
    mots = sorted(glob.glob(os.path.join(base, 'Ethan', '*.mot')))
    if not mots:
        print('skip: real trials not available')
        return
    import main
    tol_ms = SEQUENCE_TOL_S * 1000.0
    for mot in mots:
        o = _opt()
        k0, t0 = o.load_mot_file(mot), o.load_trc_file(mot[:-4] + '.trc')
        res = []
        for k, tr in ((k0, t0), (_upsample(k0, 'time'), _upsample(t0, 'Time'))):
            k, tr = main._crop_to_swing(k.copy(), tr.copy())
            d = RefinedHittingOptimizer(94, 1.84, skill_level='college', handedness='right') \
                .comprehensive_diagnosis(k, 'x.mot', trc_data=tr)
            res.append((bool(d['metrics']['proper_sequence']), d['metrics']['sequence_timing_ms'],
                        d['swing_score']))
        (ok0, seq0, sc0), (ok1, seq1, sc1) = res
        name = os.path.basename(mot)
        assert abs(seq0 - seq1) < 1.5, (name, res)
        if min(abs(abs(seq0) - tol_ms), abs(abs(seq1) - tol_ms)) > 1.0:
            assert ok0 == ok1, (name, res)
            assert abs(sc0 - sc1) < 3.0, (name, res)


def test_one_missing_sample_does_not_break_the_analysis():
    # One NaN in pelvis_rotation raised ValueError in the Savitzky-Golay filter
    # (an HTTP 500); one NaN in a wrist made hand speed NaN. Short gaps are
    # interpolated (edges held) before any filtering.
    n = int(2.5 * FS)
    t = np.arange(n) / FS
    mot = _mot(85 * _ramp(t, 1.0, 0.25), 30 * _ramp(t, 1.03, 0.2))
    mot.loc[40, 'pelvis_rotation'] = np.nan
    mot.loc[0, 'lumbar_rotation'] = np.nan
    d = _opt().comprehensive_diagnosis(mot, 'gap.mot')
    assert np.isfinite(d['metrics']['peak_pelvis_omega_3d_deg_s']) and d['metrics']['peak_pelvis_omega_3d_deg_s'] > 300
    trc = _wrists_trc(FS, 300, {'RWrist': [(1.0, 10.0, 0.08)], 'LWrist': [(1.0, 9.0, 0.08)]})
    trc.loc[5, 'RWrist_X'] = np.nan
    m = _opt().calculate_trc_metrics(trc)
    assert np.isfinite(m['max_hand_speed_mps']) and 9.5 < m['max_hand_speed_mps'] < 10.5, m


def test_trunk_flip_caveat_names_the_actual_frame_rate():
    # The caveat said "filmed at 60 fps; 120-240 fps capture helps" on every
    # capture, including 120 fps ones.
    n = int(2.5 * FS)
    t = np.arange(n) / FS
    lumbar = 20 * _ramp(t, 1.03, 0.2)
    lumbar[int(1.08 * FS):int(1.10 * FS)] = -90.0      # pinned at the stop, then a one-frame flip
    lumbar[int(1.10 * FS):int(1.14 * FS)] = 85.0
    d = _opt().comprehensive_diagnosis(_mot(85 * _ramp(t, 1.0, 0.25), lumbar), 'flip.mot')
    cav = d['metric_evidence']['sequence_timing_ms']['caveat']
    assert 'trunk angle flips' in cav, cav
    assert '120 fps' in cav and '60 fps' not in cav, cav


def _sway_capture(pelvis_tx, pelvis_tz):
    """Right-handed hitter set up like OpenCap's ground frame: the stance line
    (trail -> lead ankle) runs along -Z, so +X is toward the plate. Pelvis turns
    85 deg from 1.0 s; both wrists swing together at ~10 m/s around 1.2 s."""
    n = len(pelvis_tx)
    t = np.arange(n) / FS
    mot = _mot(85 * _ramp(t, 1.0, 0.25), 30 * _ramp(t, 1.03, 0.2),
               extra={'pelvis_tx': pelvis_tx, 'pelvis_tz': pelvis_tz})
    cols = {'Frame': np.arange(1, n + 1), 'Time': t}
    pose = {'Neck': (0, 1.5, 0), 'RShoulder': (0, 1.45, .18), 'LShoulder': (0, 1.45, -.18),
            'RElbow': (0, 1.15, .2), 'LElbow': (0, 1.15, -.2), 'RWrist': (0, .9, .2), 'LWrist': (0, .9, -.2),
            'RHip': (0, .95, .1), 'LHip': (0, .95, -.1), 'RKnee': (0, .52, .15), 'LKnee': (0, .52, -.25),
            'RAnkle': (0, .08, .15), 'LAnkle': (0, .08, -.45), 'RHeel': (-.05, .03, .15),
            'LHeel': (-.05, .03, -.45), 'RBigToe': (.18, .02, .15), 'LBigToe': (.18, .02, -.45)}
    swing = np.cumsum(10.0 * np.exp(-0.5 * ((t - 1.2) / 0.06) ** 2)) / FS
    for m, (x, y, z) in pose.items():
        cols[f'{m}_X'] = np.full(n, float(x)) + (swing if m.endswith('Wrist') else 0.0)
        cols[f'{m}_Y'] = np.full(n, float(y))
        cols[f'{m}_Z'] = np.full(n, float(z))
    return mot, pd.DataFrame(cols)


def test_stride_toward_the_pitcher_is_not_lateral_sway():
    # Every real swing got "Excessive Lateral Sway (37-49 cm)" and "High Lateral
    # Pelvis Force": the code took pelvis_tz, which on OpenCap runs along the
    # stance line, i.e. the stride toward the pitcher, over the whole crop.
    n = int(2.5 * FS)
    t = np.arange(n) / FS
    stride = -0.40 * _ramp(t, 0.6, 0.5)                 # 40 cm toward the lead foot
    mot, trc = _sway_capture(np.zeros(n), stride)
    d = _opt().comprehensive_diagnosis(mot, 'stride.mot', trc_data=trc)
    m = d['metrics']
    assert m['lateral_sway_range_m'] < 0.03, m['lateral_sway_range_m']
    assert not any('Lateral Sway' in f and 'Excessive' in f for f in d['findings']), d['findings']
    assert not any('High Lateral Pelvis Force' in f for f in d['findings']), d['findings']


def test_pelvis_drifting_toward_the_plate_is_lateral_sway():
    n = int(2.5 * FS)
    t = np.arange(n) / FS
    mot, trc = _sway_capture(0.15 * _ramp(t, 0.95, 0.25), np.zeros(n))
    m = _opt().comprehensive_diagnosis(mot, 'drift.mot', trc_data=trc)['metrics']
    assert 0.10 < m['lateral_sway_range_m'] < 0.17, m['lateral_sway_range_m']


def test_pelvis_force_peak_is_not_the_crop_edge():
    # A step in pelvis translation on the last frames of the crop (filter edge)
    # set the pelvis force peak; peaks are taken inside the swing only.
    n = int(2.5 * FS)
    t = np.arange(n) / FS
    tx = np.zeros(n); tx[-4:] = 0.08
    mot, trc = _sway_capture(tx, np.zeros(n))
    d = _opt().comprehensive_diagnosis(mot, 'edge.mot', trc_data=trc)
    assert d['metrics']['peak_pelvis_force_resultant_N'] < 100.0, d['metrics']['peak_pelvis_force_resultant_N']


def test_sequence_chart_is_drawn_around_the_swing_not_a_later_unwind():
    import main
    n = int(3.0 * FS)
    t = np.arange(n) / FS
    mot = _mot(70 * _ramp(t, 1.0, 0.25) - 120 * _ramp(t, 1.95, 0.15), 20 * _ramp(t, 1.05, 0.22))
    r = _opt().calculate_rotational_torques_refined(mot, hand_speed_peak_time_s=1.25)
    ks = main._kinematic_sequence(mot, r)
    # The chart runs to 200 ms after the pelvis peak; anchored on the unwind it
    # ran ~1 s past the swing and squeezed the swing into the first fifth.
    pel = ks['peaks']['Pelvis']['t_ms']
    assert 0 <= pel and ks['time_ms'][-1] - pel < 260, (pel, ks['time_ms'][-1])


def _segment_markers(t, pelvis_deg, torso_deg, arm_deg=None, lean_deg=35.0):
    """Hip, shoulder and lead-arm markers of a hitter leaning forward by lean_deg."""
    d = {'Time': t}
    arm = np.radians(arm_deg if arm_deg is not None else torso_deg)
    lean = np.radians(lean_deg)
    for left, right, half, deg, h in (('L.ASIS_study', 'r.ASIS_study', 0.12, pelvis_deg, 1.0),
                                      ('L_shoulder_study', 'r_shoulder_study', 0.19, torso_deg, 1.4),
                                      ('LShoulder', 'RShoulder', 0.19, torso_deg, 1.4)):
        a = np.radians(deg)
        cx = np.full(len(t), 0.5 * np.sin(lean) if h > 1.2 else 0.0)
        for m, s in ((left, 1), (right, -1)):
            d[f'{m}_X'] = cx + s * half * np.cos(a)
            d[f'{m}_Y'] = np.full(len(t), h)
            d[f'{m}_Z'] = -s * half * np.sin(a)
    d['LElbow_X'] = d['LShoulder_X'] + 0.3 * np.cos(arm)
    d['LElbow_Y'] = d['LShoulder_Y'] - 0.05
    d['LElbow_Z'] = d['LShoulder_Z'] - 0.3 * np.sin(arm)
    return pd.DataFrame(d)


def _marker_case(lag_s, fs=60.0, arm_lag_s=0.08):
    """Markers with a known hip-to-torso gap; joint angles that wrongly say -60 ms."""
    t = np.arange(int(2.5 * fs)) / fs
    ang = lambda t0, deg: deg * _ramp(t, t0, 0.30)
    mot = _mot(ang(1.0, 85.0), ang(0.94, 95.0) - ang(1.0, 85.0), fs=fs)
    trc = _segment_markers(t, ang(1.0, 85.0), ang(1.0 + lag_s, 100.0), ang(1.0 + arm_lag_s, 140.0))
    o = _opt()
    return mot, o.calculate_rotational_torques_refined(
        mot, hand_speed_peak_time_s=1.25, marker_sequence=o.calculate_marker_sequence(trc))


def test_sequence_timing_is_read_from_the_markers():
    for lag in (0.045, 0.030, 0.0, -0.040):
        for fs in (60.0, 120.0):
            _, r = _marker_case(lag, fs)
            assert r['sequence_source'] == 'trc_markers'
            assert abs(r['sequence_timing_ms'] - lag * 1000) < 4, (lag, fs, r['sequence_timing_ms'])
            assert r['proper_sequence'] is (lag >= 0)
            assert r['sequence_indeterminate'] is (lag == 0.0)
            assert not r['sequence_signal_unstable']
    # No marker file: the joint-angle timing still runs.
    mot, _ = _marker_case(0.03)
    r = _opt().calculate_rotational_torques_refined(mot, hand_speed_peak_time_s=1.25)
    assert r['sequence_source'] == 'joint_angles' and r['sequence_timing_ms'] < -30


def test_the_chart_marks_the_same_marker_peaks():
    import main
    mot, r = _marker_case(0.045)
    ks = main._kinematic_sequence(mot, r)
    assert abs(ks['peaks']['Torso']['t_ms'] - ks['peaks']['Pelvis']['t_ms'] - r['sequence_timing_ms']) < 0.2
    assert ks['tie_ms'] == 15.0 and ks['warning'] is None


def test_no_made_up_arm_gap():
    # Without an arm_flex coordinate every swing read "torso + 1 frame" (16.7 ms).
    mot, r = _marker_case(0.045, arm_lag_s=0.080)
    pk = r['segment_peak_frames']
    assert abs((pk['Lead Arm'] - pk['Torso']) / 60.0 - 0.035) < 0.008     # the chart's arm curve is real
    assert abs(r['torso_arm_burst_gap_ms'] - 35) < 8
    assert r['torso_arm_sequence_gap_ms'] == 0.0
    r = _opt().calculate_rotational_torques_refined(mot, hand_speed_peak_time_s=1.25)   # no arm data at all
    assert r['torso_arm_sequence_gap_ms'] == 0.0 and r['torso_arm_burst_gap_ms'] is None


def test_the_arm_burst_in_the_follow_through_is_not_the_swing():
    fs = 60.0
    t = np.arange(int(2.5 * fs)) / fs
    mot = _mot(85 * _ramp(t, 1.0, 0.30), 0 * t, fs=fs)
    arm = 100 * _ramp(t, 0.97, 0.25) + 130 * _ramp(t, 1.28, 0.20)    # second burst faster, ~290 ms later
    trc = _segment_markers(t, 85 * _ramp(t, 1.0, 0.30), 100 * _ramp(t, 1.02, 0.30), arm)
    o = _opt()
    r = o.calculate_rotational_torques_refined(mot, hand_speed_peak_time_s=1.20,
                                               marker_sequence=o.calculate_marker_sequence(trc))
    assert -95 < r['torso_arm_burst_gap_ms'] < -55, r['torso_arm_burst_gap_ms']      # 1.095 s vs 1.17 s


def test_player_arm_gap_needs_swings_that_agree():
    from subject_profile import torso_arm_gap
    sw = lambda *v: [{'metrics': {'torso_arm_burst_gap_ms': x}} for x in v]
    g = torso_arm_gap(sw(-40, -35, -42, -38, 150, None))
    assert g == {'shown': True, 'n': 5, 'median_ms': -38, 'agree_pct': 80}, g
    assert not torso_arm_gap(sw(-40, -35, 150, 140, -38))['shown']
    assert not torso_arm_gap(sw(-40, -35, -38))['shown'] and not torso_arm_gap([{}])['shown']


def test_consistency_does_not_depend_on_how_near_zero_the_average_is():
    from subject_profile import _consistency, star_step
    from analyzer import DIMENSION_THRESHOLDS
    step = star_step('sequence_quality', 'high_school')
    near, far = _consistency([-6, 0, 6, 1], step), _consistency([-66, -60, -54, -59], step)
    assert near == far and 60 < near < 70, (near, far)
    assert _consistency([5, 5, 5], step) == 100.0 and _consistency([5], step) is None
    hand = star_step('hand_speed', 'high_school')
    assert hand == 23 / 4 and _consistency([20 - hand, 20 + hand], hand) == 0.0    # a full star apart
    for k, by_level in DIMENSION_THRESHOLDS.items():
        for level in by_level:
            assert star_step(k, level) > 0, (k, level)


def test_variation_uses_percent_for_speeds_and_units_for_angles():
    from subject_profile import variation, star_step
    v = variation('hand_speed', 21.4, 1.7, 22, 5.75)
    assert v == {'sd': 1.7, 'cv_pct': 7.9, 'label': 'Steady', 'level': 0}, v
    assert variation('pelvis_speed', 485.8, 119.6, 16, 160)['label'] == 'Varies a lot'
    gap = star_step('sequence_quality', 'high_school')
    v = variation('sequence_quality', 0.4, 6.4, 14, gap)          # averages ~0: no percentage
    assert v['cv_pct'] is None and v['label'] == 'Some variation', v
    assert variation('hand_speed', 20, 0, 1, 5.75) is None


def test_overall_variation_is_the_weighted_percent_spread():
    from subject_profile import overall_variation
    s = lambda m, d, n=10: {'mean': m, 'std': d, 'n_used': n}
    v = overall_variation({'hand_speed': s(20, 2), 'torso_speed': s(900, 45),
                           'sequence_quality': s(0.4, 6.4)})          # timing is left out
    assert v == {'cv_pct': 7.8, 'level': 0, 'label': 'Steady'}, v     # (.15*10 + .12*5) / .27
    assert overall_variation({'sequence_quality': s(0, 5)}) is None


def test_a_trunk_flip_does_not_void_marker_timing():
    from metric_evidence import build_metric_evidence
    ctx = {'ik_branch_jumps': {'lumbar_rotation': [1.1]}, 'torso_signal_unstable': True}
    m = {'peak_pelvis_omega_3d_deg_s': 600.0, 'max_hand_speed_mph': 20.0}
    ev = lambda **k: build_metric_evidence({'metrics': m, '_rotation_context': {**ctx, **k}})
    assert not ev()['sequence_timing_ms']['reliable']
    e = ev(sequence_source='trc_markers')
    assert e['sequence_timing_ms']['reliable'] and not e['peak_pelvis_omega_3d_deg_s']['reliable']
    e = ev(sequence_source='trc_markers', sequence_signal_unstable=['torso'])
    assert not e['sequence_timing_ms']['reliable'] and 'marker' in e['sequence_timing_ms']['caveat']


if __name__ == '__main__':
    for _n in sorted(dir()):
        if _n.startswith('test_'):
            globals()[_n]()
            print('PASS', _n)


def test_a_capture_that_is_not_a_usable_swing_gets_no_score():
    # Eric 1004_120fps_2 is a practice move (hands 2.3 mph, pelvis ~34 deg/s): the
    # capture check already calls it unusable, so neither score may grade it.
    import main
    raw = '/tmp/claude-0/-home-user-swing-optimizer-pro/715982cf-832c-5b43-aaf0-1a0a354478dd/scratchpad/cuesta/raw/Eric/1004_120fps_2'
    if not os.path.exists(raw + '.mot'):
        print('skip: real trial not available'); return
    o = RefinedHittingOptimizer(body_mass_kg=88, body_height_m=1.83, skill_level='college', handedness='right')
    kin = o.load_mot_file(raw + '.mot'); trc = o.load_trc_file(raw + '.trc')
    kin, trc = main._crop_to_swing(kin, trc)
    d = o.comprehensive_diagnosis(kin, '1004_120fps_2.mot', trc_data=trc)
    assert d['capture_quality']['usable'] is False
    pr = d['phase_report']
    assert pr['swing_score'] is None and 'not usable' in pr['swing_score_detail']['note'], pr['swing_score_detail'].get('note')
    assert (d.get('mechanics_score') or {}).get('score') is None
    assert pr['prescriptions'] == []
