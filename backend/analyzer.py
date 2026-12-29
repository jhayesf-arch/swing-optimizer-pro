import math
import os
import glob
import numpy as np
import pandas as pd
from dataclasses import dataclass, asdict, fields
from typing import Dict, List, Tuple, Optional

try:
    from scipy.signal import savgol_filter, butter, filtfilt
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("⚠️  scipy not found - using basic smoothing (install scipy for better results)")

from signals import (MAX_WRIST_SPEED_MPS, butter_lowpass_filter, despike_marker, fill_gaps,  # noqa: E402,F401
                     hand_peak_time)


def smooth_data(data, window=11):
    if len(data) < window:
        return data
    kernel = np.ones(window) / window
    padded = np.pad(data, (window//2, window//2), mode='edge')
    return np.convolve(padded, kernel, mode='valid')[:len(data)]

# Time tolerances for the sequence and signal checks. They were frame counts, so
# the same swing got a different verdict at a different frame rate (Ethan
# 1003_7: proper sequence at 120 Hz, reversed at 240 Hz). Each is the old frame
# count at 120 Hz, OpenCap's usual capture rate, expressed in seconds.
SEQUENCE_TOL_S = 1.0 / 120.0      # peak-order tolerance and "indeterminate" cut-off (~8 ms)
# The same cut-off for marker-based timing. Lab swings replayed at 75 Hz with
# 5-10 mm of added marker error moved the hip-to-torso gap by 4-9 ms (typical),
# so peaks closer than one 60 fps frame are called together, not in an order.
SEQUENCE_TIE_S = 0.015
SURGE_HALF_S = 3.0 / 120.0        # half-width of a local peak in the surge check (25 ms)
CLIP_MIN_S = 3.0 / 120.0          # a joint-stop clip holds its value at least this long
LUMBAR_SNAP_DEG_S = 30.0 * 120.0  # lumbar change faster than this is an IK snap (30 deg/frame at 120 Hz)


def hip_video_shift(times, pelvis_rate, hip_video) -> np.ndarray:
    """Angle (rad) to add to a pelvis rotation so it turns as the video says.

    times: s; pelvis_rate: the uncorrected turning speed there (rad/s, signed).
    Zero before the video measurement starts, constant after it ends."""
    t = np.asarray(times, dtype=float)
    inside = (t >= hip_video['t'][0]) & (t <= hip_video['t'][-1])
    if inside.sum() < 4:
        return np.zeros(len(t))
    direction = 1.0 if np.sum(np.asarray(pelvis_rate)[inside]) >= 0 else -1.0
    miss = np.where(inside, direction * np.radians(np.interp(t, hip_video['t'], hip_video['hip'])) - pelvis_rate, 0.0)
    return np.concatenate([[0.0], np.cumsum(0.5 * (miss[1:] + miss[:-1]) * np.diff(t))])


def correct_separation(separation, sequence, hip_video):
    """Hip-shoulder separation from markers, with the hips' part taken from the video."""
    if separation is None or sequence is None or not isinstance(hip_video, dict):
        return separation
    shift = np.degrees(hip_video_shift(sequence['time'], sequence['pelvis_omega'], hip_video))
    sep = np.asarray(separation['separation_deg'], dtype=float)
    # Which way the separation angle grows when the torso out-turns the hips.
    twist = sequence['torso_omega'] - sequence['pelvis_omega']
    sign = 1.0 if np.sum(np.gradient(sep) * twist) >= 0 else -1.0
    sep = sep - sign * shift
    return {**separation, 'separation_deg': sep, 'max_separation_deg': float(np.max(np.abs(sep)))}


def savgol_smooth_and_diff(data, window=11, polyorder=3, deriv=0, dt=1.0):
    if not HAS_SCIPY:
        if deriv == 0:
            return smooth_data(data, window)
        elif deriv == 1:
            smoothed = smooth_data(data, window)
            return np.gradient(smoothed, dt)
        elif deriv == 2:
            smoothed = smooth_data(data, window)
            vel = np.gradient(smoothed, dt)
            return np.gradient(vel, dt)
    if len(data) < window:
        window = len(data) if len(data) % 2 == 1 else len(data) - 1
        if window < polyorder + 2:
            polyorder = max(1, window - 2)
    result = savgol_filter(data, window, polyorder, deriv=deriv, delta=dt)
    return result

SEGMENT_PARAMS = {
    'forearm': {'mass_pct': 0.016, 'length_pct': 0.146, 'com_pct': 0.430, 'rg_pct': 0.303},
    'upper_arm': {'mass_pct': 0.028, 'length_pct': 0.186, 'com_pct': 0.436, 'rg_pct': 0.322},
    'trunk': {'mass_pct': 0.497, 'length_pct': 0.288, 'com_pct': 0.500, 'rg_pct': 0.496},
    'thigh': {'mass_pct': 0.100, 'length_pct': 0.245, 'com_pct': 0.433, 'rg_pct': 0.323},
    'shank': {'mass_pct': 0.0465, 'length_pct': 0.246, 'com_pct': 0.433, 'rg_pct': 0.302},
}

# ============================================================
# 12-DIMENSION THRESHOLD TABLE
# Maps each of the 4 phases / 12 dimensions onto our
# computed physics metrics, with per-skill-level corridors
# that yield a 1-5 star rating (5 = elite / Excellent,
# 3-4 = Satisfactory, 1-2 = Off-Target).
# ============================================================
DIMENSION_THRESHOLDS = {
    # PHASE 1 — BALANCE & HEAD MOVEMENT (balance as coaches use the word; needs the .trc)
    # SOURCE for all three: coaching consensus ("quiet head", "stay centred", "hold
    # your finish"); no published batting values by level were found, so they are
    # in the report at Swing Score weight 0 and the corridors below are provisional.
    # The numbers were set against the spread of our own library (66 marker swings,
    # HS + college, 2026-11): typical head movement 7-18 cm, centre of mass 45-63 %
    # of the way to the lead foot at contact, finish drift 2-12 cm.
    'head_movement_load': {
        # Estimated head travel from stance (1 s before contact) to foot plant (cm,
        # 3-D): the load and stride. Lower is better. These are the corridors first
        # set on the whole stance-to-contact window; most of that travel happens
        # here, so they carry over until the library is re-banded per part.
        'youth':        [(1e9,1),(24,2),(17,3),(12,4),(8,5)],
        'high_school':  [(1e9,1),(22,2),(16,3),(11,4),(7,5)],
        'college':      [(1e9,1),(21,2),(15,3),(10,4),(6,5)],
        'professional': [(1e9,1),(20,2),(14,3),(9,4),(5,5)],
    },
    'head_movement_swing': {
        # Estimated head travel from foot plant to contact (cm, 3-D): the turn, when
        # the head should be close to still. Lower is better. Provisional bands set
        # just above OpenCap's marker wobble (~2-3 cm RMS on capture 1001), not yet
        # fitted to the library.
        'youth':        [(1e9,1),(15,2),(10,3),(7,4),(4,5)],
        'high_school':  [(1e9,1),(15,2),(10,3),(7,4),(4,5)],
        'college':      [(1e9,1),(15,2),(10,3),(7,4),(4,5)],
        'professional': [(1e9,1),(15,2),(10,3),(7,4),(4,5)],
    },
    'com_balance': {
        # Centre of mass at contact, distance from the middle of the stance (52.5 % of
        # the way from the back ankle to the lead ankle), in % of stance width.
        # 0-12.5 = between 40 and 65 % (centred). Lower is better.
        'youth':        [(1e9,1),(37.5,2),(27.5,3),(20,4),(12.5,5)],
        'high_school':  [(1e9,1),(37.5,2),(27.5,3),(20,4),(12.5,5)],
        'college':      [(1e9,1),(37.5,2),(27.5,3),(20,4),(12.5,5)],
        'professional': [(1e9,1),(37.5,2),(27.5,3),(20,4),(12.5,5)],
    },
    'finish_balance': {
        # Horizontal centre-of-mass travel 0.3-0.8 s after contact (cm). Lower is
        # better; a catch step with the lead foot caps the rating at 2 stars.
        'youth':        [(1e9,1),(16,2),(11,3),(7,4),(4,5)],
        'high_school':  [(1e9,1),(16,2),(11,3),(7,4),(4,5)],
        'college':      [(1e9,1),(16,2),(11,3),(7,4),(4,5)],
        'professional': [(1e9,1),(16,2),(11,3),(7,4),(4,5)],
    },
    # PHASE 2 — STRIDE (and the load into foot plant)
    'negative_move': {
        # Pelvis backward shift before stride (m).
        # SOURCE: Coaching consensus (Lau, Epstein); no level-stratified biomechanics
        # literature found. Treat as relative benchmarks only.
        'youth':        [(-0.02,1),(-0.01,2),(0.01,3),(0.03,4),(0.05,5)],
        'high_school':  [(-0.02,1),(-0.01,2),(0.02,3),(0.04,4),(0.06,5)],
        'college':      [(-0.02,1),(0.00,2),(0.03,3),(0.05,4),(0.08,5)],
        'professional': [(-0.02,1),(0.00,2),(0.03,3),(0.06,4),(0.10,5)],
    },
    'torso_coil_at_plant': {
        # Trunk twist when the lead foot lands: how far the shoulder line sits
        # closed relative to the hip line (deg, magnitude).
        # SOURCE: Escamilla et al. 2009 (J Appl Biomech 25(3), Table 4): trunk
        #   twist at lead foot contact -13 ± 7 deg (youth), -14 ± 9 deg (adults).
        # Five stars = the skilled mean, stars below in equal steps. More coil
        # than the mean is not shown to be better, so it is not rewarded further.
        'youth':        [(0,1),(3,2),(6,3),(10,4),(13,5)],
        'high_school':  [(0,1),(3,2),(7,3),(10,4),(13,5)],
        'college':      [(0,1),(3,2),(7,3),(10,4),(14,5)],
        'professional': [(0,1),(3,2),(7,3),(10,4),(14,5)],
    },
    'pelvis_speed': {
        # Peak pelvis angular velocity (deg/s), marker-based, published:
        #   youth 632 ± 117 and college + pro 678 ± 87 (Escamilla et al. 2009);
        #   608 ± 51 skilled ex-college (Nakata et al. 2014); 643 ± 50 university
        #   (Punchihewa et al. 2020); 714 minor league (Welch et al. 1995).
        # Five stars at the level's mean; 4 at -0.5 SD, 3 at -1 SD, 2 at -2 SD.
        # High school is interpolated between youth and adult.
        'youth':        [(0,1),(398,2),(515,3),(574,4),(632,5)],
        'high_school':  [(0,1),(455,2),(555,3),(605,4),(655,5)],
        'college':      [(0,1),(504,2),(591,3),(635,4),(678,5)],
        'professional': [(0,1),(540,2),(627,3),(671,4),(714,5)],
    },
    'torso_speed': {
        # Peak upper-torso angular velocity in the ground frame (deg/s).
        # SOURCE: Escamilla et al. 2009: 717 ± 86 youth vs 857 ± 53 adults, one
        #   of the clearest youth/adult differences; Welch et al. 1995: 937
        #   (minor league); Nakata et al. 2014: 984 ± 57 (skilled ex-college).
        # Professional mean = midpoint of Escamilla's adults and Welch (897).
        # High school is interpolated between youth and adult.
        # Five stars at the level's mean; 4 at -0.5 SD, 3 at -1 SD, 2 at -2 SD.
        'youth':        [(0,1),(545,2),(631,3),(674,4),(717,5)],
        'high_school':  [(0,1),(647,2),(717,3),(752,4),(787,5)],
        'college':      [(0,1),(751,2),(804,3),(831,4),(857,5)],
        'professional': [(0,1),(791,2),(844,3),(870,4),(897,5)],
    },
    # PHASE 2 — STRIDE
    'stride_length': {
        # stride_ratio = ankle-to-ankle distance at contact / height.
        # SOURCE: Escamilla et al. 2009 (J Appl Biomech 25(3), Table 6), the same
        #   ankle-to-ankle definition: skilled youth (12-17 y) 47 ± 3% of height,
        #   skilled adults (college + pro, statistically equivalent) 48 ± 5%.
        #   Stride did not differ between youth and adults.
        # Five stars = the skilled-hitter mean; each star below is one adult SD
        # (0.05). Longer is not shown to be better, so it is not rewarded beyond
        # the mean; an over-long stride is not penalised either (no data).
        'youth':        [(0.0,1),(0.32,2),(0.37,3),(0.42,4),(0.47,5)],
        'high_school':  [(0.0,1),(0.32,2),(0.37,3),(0.42,4),(0.47,5)],
        'college':      [(0.0,1),(0.33,2),(0.38,3),(0.43,4),(0.48,5)],
        'professional': [(0.0,1),(0.33,2),(0.38,3),(0.43,4),(0.48,5)],
    },
    'forward_move': {
        # stride_efficiency_pct. No direct hitting literature by level.
        # SOURCE: Relative benchmarks only.
        'youth':        [(0,1),(40,2),(65,3),(90,4),(115,5)],
        'high_school':  [(0,1),(45,2),(70,3),(95,4),(115,5)],
        'college':      [(0,1),(50,2),(75,3),(98,4),(115,5)],
        'professional': [(0,1),(50,2),(75,3),(100,4),(115,5)],
    },
    # PHASE 3 — POWER MOVE
    'max_hip_shoulder_separation': {
        # max_separation_deg (shoulder − hip axial rotation angle).
        # SOURCE: Fleisig et al. 2013 (Sports Biomech, n=40 professional MLB batters):
        #   Max trunk axial rotation = 46 ± 9° (full swing, includes follow-through).
        # Taguchi et al. 2023 (Fukushima J Med Sci, n=18 university Div I):
        #   Hip-shoulder separation at foot contact = 22-24° (hip leads shoulder).
        # NOTE: X-Factor at load (pre-peak pelvis omega) typically 20-35° in hitting.
        # Professional 5-star anchor = Fleisig mean + 1SD = ~55°.
        # Youth/HS/college scaled proportionally; no level-stratified data published.
        'youth':        [(0,1),(8,2),(18,3),(28,4),(38,5)],
        'high_school':  [(0,1),(12,2),(22,3),(34,4),(44,5)],
        'college':      [(0,1),(15,2),(26,3),(38,4),(50,5)],
        'professional': [(0,1),(18,2),(30,3),(42,4),(55,5)],
    },
    'pelvis_rotation_range': {
        # Total pelvis rotation from load to contact (degrees).
        # SOURCE: Welch et al. 1995 (JOSPT): peak hip omega = 714 deg/s (adult hitters).
        # Taguchi et al. 2023: hip angle at follow-through = ~89-91° from closed position.
        # Fortenbaugh et al. 2011: pelvis rotation load-to-contact ~55-80° in MLB.
        # Professional anchor: Fortenbaugh 2011 mean ~68°, elite ~80°.
        # Youth/HS scaled down; no level-stratified data published.
        'youth':        [(0,1),(18,2),(32,3),(46,4),(60,5)],
        'high_school':  [(0,1),(22,2),(38,3),(52,4),(66,5)],
        'college':      [(0,1),(28,2),(44,3),(58,4),(72,5)],
        'professional': [(0,1),(32,2),(48,3),(62,4),(80,5)],
    },
    'upper_torso_rotation_range': {
        # Total shoulder/torso rotation from load to contact (degrees).
        # SOURCE: Welch et al. 1995 (JOSPT): peak shoulder omega = 937 deg/s.
        # Taguchi et al. 2023: shoulder at follow-through ~152° from ~-52° at foot
        #   contact → total range ~200°, load-to-contact ~100-120° for elite.
        # Fleisig et al. 2013: max trunk axial rotation 46 ± 9° (relative to hip).
        # Absolute shoulder rotation load-to-contact: ~90-110° for professional.
        # No level-stratified data; youth/HS scaled proportionally.
        'youth':        [(0,1),(28,2),(46,3),(64,4),(82,5)],
        'high_school':  [(0,1),(32,2),(52,3),(72,4),(90,5)],
        'college':      [(0,1),(38,2),(58,3),(78,4),(98,5)],
        'professional': [(0,1),(44,2),(64,3),(84,4),(108,5)],
    },
    # PHASE 4 — CONTACT & FOLLOW-THROUGH
    'pelvis_direction_at_contact': {
        # Deviation from square (90°) at ball contact (degrees). Lower = more open = better.
        # SOURCE: Taguchi et al. 2023 (university Div I, n=18):
        #   Hip angle at foot contact = -28 to -33° (closed); opens to ~89-91° by
        #   follow-through. At ball contact (after foot plant), hips are partially open.
        # Fortenbaugh et al. 2011: pelvis ~60-70° open at contact in MLB hitters.
        # Professional 5-star = ≤10° from square (fully open). No level-stratified data.
        'youth':        [(90,1),(65,2),(48,3),(32,4),(18,5)],
        'high_school':  [(90,1),(60,2),(44,3),(28,4),(14,5)],
        'college':      [(90,1),(55,2),(38,3),(22,4),(12,5)],
        'professional': [(90,1),(48,2),(32,3),(18,4),(8,5)],
    },
    'upper_torso_direction_at_contact': {
        # Shoulder deviation from square at contact (degrees). Lower = more open = better.
        # SOURCE: Taguchi et al. 2023: shoulder at foot contact = -52 to -55° (closed),
        #   lags hip by ~22-24°. Shoulders more closed than pelvis at contact.
        # Fortenbaugh et al. 2011: torso ~40-55° open at contact in MLB.
        # Professional 5-star = ≤14° from square. No level-stratified data.
        'youth':        [(90,1),(68,2),(52,3),(36,4),(22,5)],
        'high_school':  [(90,1),(62,2),(46,3),(30,4),(18,5)],
        'college':      [(90,1),(56,2),(40,3),(26,4),(16,5)],
        'professional': [(90,1),(50,2),(36,3),(22,4),(12,5)],
    },
    'kinetic_chain_efficiency': {
        # Distal energy share = (arm_ke + forearm_ke + bat_ke) / total_ke × 100.
        # SOURCE: No direct hitting literature with KE transfer ratios by level.
        # Driveline Baseball (internal research, publicly cited): distal KE fraction
        #   is a top predictor of bat speed. Elite MLB ~45-65% distal transfer.
        # Thresholds calibrated from observed data; treat as relative benchmarks.
        'youth':        [(0,1),(10,2),(22,3),(35,4),(50,5)],
        'high_school':  [(0,1),(12,2),(25,3),(40,4),(55,5)],
        'college':      [(0,1),(15,2),(28,3),(44,4),(60,5)],
        'professional': [(0,1),(18,2),(32,3),(48,4),(65,5)],
    },
    'sequence_quality': {
        # Computed from proper_sequence bool + sequence_timing_ms.
        # SOURCE: Taguchi et al. 2023 (university Div I, healthy group):
        #   Shoulder − pelvis peak omega lag = 52 ± 30ms.
        # Nakata et al. 2014: 19 ms in skilled ex-college batters.
        # Welch et al. 1995: hip peaks before shoulder confirmed (714 → 937 deg/s).
        # No level-stratified sequence timing data published.
        'youth':        [],
        'high_school':  [],
        'college':      [],
        'professional': [],
    },
    'hand_speed': {
        # Peak Hand Speed (mph) — handle of bat, 6" from knob. Occurs before contact.
        # SOURCE: Blast Motion official benchmarks (blastmotion.com):
        #   Youth:              15-21 mph
        #   High School (JV):   17-21 mph
        #   High School (Var):  19-23 mph  ← used for 'high_school'
        #   College:            21-25 mph
        #   Pro:                23-29 mph
        'youth':        [(0,1),(10,2),(15,3),(18,4),(21,5)],
        'high_school':  [(0,1),(12,2),(17,3),(20,4),(23,5)],
        'college':      [(0,1),(14,2),(19,3),(22,4),(25,5)],
        'professional': [(0,1),(16,2),(21,3),(25,4),(29,5)],
    },
    'follow_through_quality': {
        # Pelvis continued rotation after peak omega (degrees).
        # SOURCE: No direct hitting literature with level-stratified follow-through values.
        # Biomechanical principle: abrupt pelvis deceleration post-contact indicates
        #   bracing/energy leakage (Driveline, coaching consensus).
        # Elite hitters show 30-60° continued pelvis rotation post-contact.
        'youth':        [(0,1),(10,2),(20,3),(35,4),(50,5)],
        'high_school':  [(0,1),(15,2),(25,3),(40,4),(55,5)],
        'college':      [(0,1),(18,2),(30,3),(45,4),(60,5)],
        'professional': [(0,1),(20,2),(35,3),(50,4),(65,5)],
    },
    'lead_leg_block': {
        # Lead-knee extension from its deepest flexion after plant to contact
        # (degrees straightened). A firm, extending front leg posts up and
        # redirects linear momentum into rotation.
        # SOURCE: Escamilla et al. 2009 (J Appl Biomech 25(3), Table 3): the lead
        #   knee goes from 70 ± 15° flexion when the hands start forward to
        #   11 ± 4° at contact in skilled adults (~59° of extension) and from
        #   47 ± 19° to 15 ± 11° in skilled youth (~32°). Perrett 2024 (J Appl
        #   Biomech 40(2)) finds lead-knee extension associated with bat speed
        #   (Spearman R = .09-.16; small).
        # Five stars = the skilled mean for the level, stars below in equal steps.
        # High school has no published value: interpolated between youth and adult.
        'youth':        [(0,1),(8,2),(16,3),(24,4),(32,5)],
        'high_school':  [(0,1),(11,2),(23,3),(34,4),(45,5)],
        'college':      [(0,1),(15,2),(30,3),(44,4),(59,5)],
        'professional': [(0,1),(15,2),(30,3),(44,4),(59,5)],
    },
}

# Percentile anchors for each of the 5 star-boundary thresholds (per dimension).
# Used to translate a raw value into an approximate cohort percentile (0-100)
# for dimensions whose tables are relative benchmarks.
PERCENTILE_ANCHORS = [5.0, 25.0, 50.0, 75.0, 92.0]

# Dimensions whose 5-star threshold IS the published skilled-hitter mean take
# their percentile from that mean and SD instead (normal CDF): at the mean the
# athlete is at the 50th percentile of skilled hitters, not the 92nd. Values are
# the ones the threshold tables above are built from (Escamilla et al. 2009);
# high-school entries are interpolated like the tables.
PUBLISHED_NORMS = {
    'pelvis_speed': {'youth': (632, 117), 'high_school': (655, 102),
                     'college': (678, 87), 'professional': (714, 87)},
    'torso_speed':  {'youth': (717, 86), 'high_school': (787, 70),
                     'college': (857, 53), 'professional': (897, 53)},
    'stride_length': {'youth': (0.47, 0.03), 'high_school': (0.47, 0.04),
                      'college': (0.48, 0.05), 'professional': (0.48, 0.05)},
    # Extension = flexion at hands-forward minus flexion at contact; SD combined
    # from the two reported SDs (adults 15 and 4; youth 19 and 11).
    'lead_leg_block': {'youth': (32, 22), 'high_school': (45, 19),
                       'college': (59, 16), 'professional': (59, 16)},
    'torso_coil_at_plant': {'youth': (13, 7), 'high_school': (13, 8),
                            'college': (14, 9), 'professional': (14, 9)},
}

# Dimension weights for Swing Score (must sum to 1.0)
# Swing Score weights live in swing_score.py with their evidence. Dimensions
# with no published batting values are shown in the report at weight 0.
from swing_score import WEIGHTS as _SWING_WEIGHTS, INFORMATIONAL as _INFORMATIONAL
DIMENSION_WEIGHTS = {**{k: w for k, (w, _) in _SWING_WEIGHTS.items()},
                     **{k: 0.0 for k in _INFORMATIONAL}}
# NOTE: weights need not sum to 1.0 — build_phase_report normalises by total weight.

DIMENSION_LABELS = {
    'head_movement_load': 'Head Movement: Load & Stride',
    'head_movement_swing': 'Head Movement: Swing',
    'com_balance': 'Center of Mass at Contact',
    'finish_balance': 'Finish Balance',
    'negative_move': 'Negative Move',
    'torso_coil_at_plant': 'Torso Coil at Plant',
    'pelvis_speed': 'Peak Pelvis Speed',
    'torso_speed': 'Peak Torso Speed',
    'stride_length': 'Stride Length',
    'forward_move': 'Forward Move',
    'max_hip_shoulder_separation': 'Max Hip-Shoulder Separation',
    'pelvis_rotation_range': 'Pelvis Total Rotation Range',
    'upper_torso_rotation_range': 'Upper Torso Total Rotation Range',
    'pelvis_direction_at_contact': 'Pelvis Direction at Contact',
    'upper_torso_direction_at_contact': 'Upper Torso Direction at Contact',
    'kinetic_chain_efficiency': 'Energy Transfer',
    'sequence_quality': 'Sequence Quality',
    'hand_speed': 'Hand / Bat Speed',
    'follow_through_quality': 'Follow-Through Quality',
    'lead_leg_block': 'Lead-Leg Block',
}

SWING_PHASES = {
    # Key kept as 'balance_load' so saved histories and the UI keep their order.
    'balance_load': {
        'label': 'Balance & Head Movement',
        'icon': '',
        'dimensions': ['head_movement_load', 'head_movement_swing', 'com_balance', 'finish_balance'],
    },
    'stride': {
        'label': 'Stride',
        'icon': '',
        # Torso coil is read at foot plant, so it sits with the stride.
        'dimensions': ['negative_move', 'stride_length', 'forward_move', 'torso_coil_at_plant'],
    },
    'power_move': {
        'label': 'Power Move',
        'icon': '',
        'dimensions': ['max_hip_shoulder_separation', 'pelvis_speed', 'torso_speed', 'pelvis_rotation_range', 'upper_torso_rotation_range'],
    },
    'contact': {
        'label': 'Contact & Follow-Through',
        'icon': '',
        'dimensions': ['pelvis_direction_at_contact', 'upper_torso_direction_at_contact', 'lead_leg_block', 'kinetic_chain_efficiency', 'sequence_quality', 'hand_speed', 'follow_through_quality'],
    },
}

# Dimensions where a LOWER value is better (deviation-from-square metrics).
INVERT_DIMS = {'pelvis_direction_at_contact', 'upper_torso_direction_at_contact',
               'head_movement_load', 'head_movement_swing', 'com_balance', 'finish_balance'}

# Balance dimensions: coaching-consensus only (weight 0 in the Swing Score) but coaches
# still want a drill for them, so they are prescribed after the research-backed ones.
BALANCE_DIMS = ('head_movement_load', 'head_movement_swing', 'com_balance', 'finish_balance')
BALANCE_PRESCRIPTION_WEIGHT = 0.01

# Prescription library — each weak dimension maps to a concrete cue + drill + rationale.
# Modeled on Driveline's "constraint → intent → drill" coaching structure.
DRILL_LIBRARY = {
    'head_movement_load': {
        'cue': 'Stride without the head drifting: keep it over the back hip into foot plant',
        'drill': 'Stride-to-hold: load, stride and freeze at foot plant with the head still over the back hip; a partner checks it against a fixed line behind the hitter.',
        'why': 'A head that travels forward with the stride starts the swing already lunging, and moves the eyes before the pitch is read.',
    },
    'head_movement_swing': {
        'cue': 'Keep the head quiet: let the body turn under it',
        'drill': 'Stride-and-hold reps with a partner\'s hand resting on the cap, then tee work watching the ball off a fixed spot with the head still at contact.',
        'why': 'Every inch the head drifts forward or drops moves the eyes off the ball and usually means the body is lunging rather than rotating.',
    },
    'com_balance': {
        'cue': 'Stay centred: land and turn between your feet',
        'drill': 'Stride to a balance hold (front foot down, freeze 2 s), then swing from the hold; on the tee, finish with weight between the feet, not over the front toe.',
        'why': 'A centre of mass past the front foot at contact is a lunge (no base to rotate on); one stuck near the back foot is hanging back. Rotation needs a base under it.',
    },
    'finish_balance': {
        'cue': 'Hold your finish for two seconds',
        'drill': 'Finish-and-freeze swings: every rep ends in a balanced hold; a stumble or a step out means the swing gets redone at 70 % effort.',
        'why': 'A body still drifting, or a lead foot stepping out after contact, shows the swing was not controlled over its base.',
    },
    'negative_move': {
        'cue': 'Gather back before you go forward',
        'drill': 'Slow "load-and-hold" reps: coil into the rear hip, pause 1s, then stride. Builds a repeatable rearward load.',
        'why': 'Without a rearward gather there is no stretch to unload — you start the swing already leaking forward.',
    },
    'torso_coil_at_plant': {
        'cue': 'Land with the shoulders still closed',
        'drill': 'Counter-rotation "show-the-number" drills against a light band, then stride and hold the shoulders closed as the front foot lands.',
        'why': 'Skilled hitters land with the shoulders about 13-14 deg closed to the hips (Escamilla 2009); landing open leaves no stretch for the torso to release.',
    },
    'pelvis_speed': {
        'cue': 'Turn the hips hard once the front foot lands',
        'drill': 'Rear-hip loaded med-ball scoop tosses and step-behind rotational throws.',
        'why': 'Skilled hitters reach roughly 630-715 deg/s at the pelvis; beyond that, pelvis speed barely separates levels, so treat it as a base to reach rather than a number to chase.',
    },
    'torso_speed': {
        'cue': 'Let the chest whip through after the hips',
        'drill': 'Hip-hold rotational med-ball throws (hips braced, chest turns) and overload/underload bat swings.',
        'why': 'Upper-torso speed is what separates adult from youth hitters (857 vs 717 deg/s, Escamilla 2009) and feeds the hands and barrel.',
    },
    'stride_length': {
        'cue': 'Stride to a firm, athletic base',
        'drill': 'Line/tee stride-length drill: mark a target ~45-50% of height, ankle to ankle, and repeat the stride to plant.',
        'why': 'Stride length sets how much forward momentum you can convert into ground force and rotation.',
    },
    'forward_move': {
        'cue': 'Move forward, then stop hard',
        'drill': 'Walk-through swings that decelerate into a braced front side at plant.',
        'why': 'Momentum that never stops never converts to rotation — the front side must catch and redirect it.',
    },
    'max_hip_shoulder_separation': {
        'cue': 'Let the hips open while the shoulders wait',
        'drill': 'Hip-lead separation drill with a dowel across the shoulders; fire the pelvis first, feel the X-Factor stretch.',
        'why': 'Hip-shoulder separation stores elastic energy in the trunk — the biggest single lever on rotational speed.',
    },
    'pelvis_rotation_range': {
        'cue': 'Clear the hips fully to contact',
        'drill': '90/90 hip mobility work + rotational cable chops to expand usable pelvis rotation range.',
        'why': 'A short pelvis arc limits the runway the torso and arms have to accelerate over.',
    },
    'upper_torso_rotation_range': {
        'cue': 'Finish the shoulder turn through the ball',
        'drill': 'Thoracic rotation drills (open-book, side-lying windmills) plus full-turn dry swings.',
        'why': 'Restricted trunk rotation truncates the whip and pulls the barrel off the ball early.',
    },
    'pelvis_direction_at_contact': {
        'cue': 'Get the hips open (square to the pitcher) at contact',
        'drill': 'Front-hip "clearance" reps against a wall; feel the belt buckle face the pitcher at contact.',
        'why': 'Blocked, closed hips at contact trap energy in the lower half instead of releasing it into the barrel.',
    },
    'upper_torso_direction_at_contact': {
        'cue': 'Let the chest arrive slightly behind the hips',
        'drill': 'Connection-ball tee work to keep the torso stacked and sequenced behind the pelvis into contact.',
        'why': 'Shoulders that fly open early spend separation too soon; too closed and the barrel drags.',
    },
    'lead_leg_block': {
        'cue': 'Post up on a firm, straightening front leg',
        'drill': 'Rear-foot-elevated split squats for front-leg strength + "step-back / walkaway" swings to feel the lead knee brace and extend into contact.',
        'why': 'Faster hitters extend the lead knee more into contact (Escamilla 2009; Perrett 2024) — a soft front leg leaks energy that should whip into the barrel.',
    },
    'kinetic_chain_efficiency': {
        'cue': 'Slow the hips so the hands can fly',
        'drill': 'Overload/underload rotational throws that train proximal deceleration and distal acceleration (the "whip").',
        'why': 'Efficiency is about the hand-off: energy must pass hips → torso → hands, not stall in the big segments.',
    },
    'sequence_quality': {
        'cue': 'Fire from the ground up: hips, then torso, then hands',
        'drill': 'Step-behind and pause-load drills that exaggerate pelvis-first sequencing with a clean 30-60ms lag.',
        'why': 'Out-of-order or simultaneous firing collapses the kinetic chain — pelvis then torso is the order skilled hitters show (Welch 1995; Escamilla 2009).',
    },
    'hand_speed': {
        'cue': 'Whip the barrel, don’t push it',
        'drill': 'Overload/underload bat speed training (heavy + light bats) plus max-intent dry swings.',
        'why': 'Hand speed is the primary output of the kinetic chain and the most reliable proxy for power.',
    },
    'follow_through_quality': {
        'cue': 'Let the finish be long and loose',
        'drill': 'Full-extension finish swings; exhale and decelerate smoothly rather than stopping the barrel abruptly.',
        'why': 'An abrupt stop after contact means energy was braked by the body instead of delivered to the ball.',
    },
}

# ---------------------------------------------------------------------------
# Empirical cohort-percentile model (optional).
# Built by build_cohort.py from the user's OWN library of swings, grouped by
# level. When present, percentiles are computed against real swings at the same
# level instead of being estimated from research benchmarks.
# ---------------------------------------------------------------------------
# Stride detection. These trials cover a whole at-bat (several seconds), so the
# stride is searched for only in the window just before contact; a "stride"
# below the minimum ratio is stance jitter or a capture that began after front
# foot plant, and is reported as not-measured rather than as a bad stride.
STRIDE_LOOKBACK_S = 1.2
STRIDE_QUIET_MPS = 0.10
STRIDE_MIN_RATIO = 0.15

COHORT_MIN_N = 5  # minimum swings in a level before its empirical data is blended in at all
# Empirical-Bayes shrinkage constant. The user's cohort gets weight n/(n+K) and the
# research benchmark gets the remainder, so research guidance anchors small cohorts and
# is never fully abandoned. K=25 => a 25-swing cohort is a 50/50 blend.
COHORT_SHRINKAGE = 25.0
_COHORT_MODEL = None
_COHORT_LOADED = False


def load_cohort_model(path: str = None):
    """Load the level-grouped cohort-percentile model, if present. Idempotent."""
    global _COHORT_MODEL, _COHORT_LOADED
    import json
    p = path or os.environ.get('COHORT_MODEL_PATH') or os.path.join(os.path.dirname(__file__), 'cohort_percentiles.json')
    try:
        with open(p) as f:
            _COHORT_MODEL = json.load(f)
    except Exception:
        _COHORT_MODEL = None
    _COHORT_LOADED = True
    return _COHORT_MODEL


def get_cohort_model():
    if not _COHORT_LOADED:
        load_cohort_model()
    return _COHORT_MODEL


# sequence_timing_ms: pelvis peak to torso peak, full-credit window. Skilled
# adult batters, published: 19 ms (Nakata et al. 2014, ex-college, n=8),
# 28 ms (Morishita et al., ISBS, n=2), 52 ± 30 ms (Taguchi et al. 2023, D1,
# n=11), ~37 ms from the mean peak times in Escamilla et al. 2009 (adults).
# Youth and high school have no direct published value; their windows are
# extrapolated slightly shorter, as Escamilla's youth peaks were closer together.
SKILL_LEVEL_BENCHMARKS = {
    'youth': {
        # Power: Blast Motion database (blastconnect.com): Youth 900-2,500 W
        'power_range_W': (900, 2500),
        'hip_power_per_kg_elite': 8.0,
        'ke_per_kg_elite': 2.0,
        'chain_efficiency_elite': 25.0,
        'torso_pelvis_ratio_optimal': (0.8, 1.1),
        'x_factor_optimal': (12, 32),
        'sequence_timing_ms': (10, 45),
        # Hand speed: Blast Motion database: Youth 17-23 mph (Peak Hand Speed)
        'max_hand_speed_mph': (17, 23),
        # Time to Contact: Blast Motion database: Youth 0.17-0.23 s
        'time_to_contact_range_s': (0.17, 0.23),
        # Body Rotation Ratio: Blast Motion: optimal 40-50% for all levels
        'pelvis_torso_contribution_pct': (40, 50),
    },
    'high_school': {
        # Power: Blast Motion database: HS Varsity 2,300-4,300 W
        'power_range_W': (2300, 4300),
        'hip_power_per_kg_elite': 12.0,
        'ke_per_kg_elite': 3.5,
        'chain_efficiency_elite': 35.0,
        'torso_pelvis_ratio_optimal': (1.0, 1.2),
        'x_factor_optimal': (20, 42),
        'sequence_timing_ms': (12, 50),
        # Hand speed: Blast Motion database: HS Varsity 20-26 mph
        'max_hand_speed_mph': (20, 26),
        # Time to Contact: Blast Motion database: HS Varsity 0.14-0.18 s
        'time_to_contact_range_s': (0.14, 0.18),
        'pelvis_torso_contribution_pct': (40, 50),
    },
    'college': {
        # Power: Blast Motion database: College 2,750-4,750 W
        'power_range_W': (2750, 4750),
        'hip_power_per_kg_elite': 16.0,
        'ke_per_kg_elite': 5.0,
        'chain_efficiency_elite': 40.0,
        'torso_pelvis_ratio_optimal': (1.1, 1.3),
        'x_factor_optimal': (25, 50),
        'sequence_timing_ms': (15, 55),
        # Hand speed: Blast Motion database: College 21-27 mph
        'max_hand_speed_mph': (21, 27),
        # Time to Contact: Blast Motion database: College 0.14-0.18 s
        'time_to_contact_range_s': (0.14, 0.18),
        'pelvis_torso_contribution_pct': (40, 50),
    },
    'professional': {
        # Power: Blast Motion database: Professional MLB 3,650-5,650 W
        'power_range_W': (3650, 5650),
        'hip_power_per_kg_elite': 20.0,
        'ke_per_kg_elite': 7.0,
        'chain_efficiency_elite': 45.0,
        'torso_pelvis_ratio_optimal': (1.2, 1.5),
        'x_factor_optimal': (37, 55),
        'sequence_timing_ms': (15, 55),
        # Hand speed: Blast Motion database: Professional MLB 23-29 mph
        'max_hand_speed_mph': (23, 29),
        # Time to Contact: Blast Motion database: Professional 0.13-0.17 s
        'time_to_contact_range_s': (0.13, 0.17),
        'pelvis_torso_contribution_pct': (40, 50),
    },
}

from mechanics_score import compute_mechanics_score
from swing_score import compute_swing_score, gate_phase_report

try:
    from metric_evidence import build_metric_evidence, detect_ik_branch_jumps, TIER_LABELS
    _HAS_EVIDENCE = True
except ImportError:
    _HAS_EVIDENCE = False

@dataclass
class RefinedSwingMetrics:
    peak_hip_torque_Nm: float
    peak_shoulder_torque_Nm: float
    peak_hip_power_W: float
    peak_shoulder_power_W: float
    hip_inertia_kg_m2: float
    shoulder_inertia_kg_m2: float
    inertia_ratio: float
    hip_power_per_kg: float
    shoulder_power_per_kg: float
    max_separation_deg: float
    sequence_timing_ms: float
    proper_sequence: bool
    stride_length_m: float
    stride_ratio: float
    stride_efficiency_pct: float
    plant_frame: int
    plant_method: str
    estimated_hand_speed_mph: float
    # Internal composite grade, not a literature metric. Formula documented in
    # METRICS.md; versioned so the number can be compared across releases.
    swing_composite_score_v1: int
    # Driveline-inspired Energy Transfer Metrics
    pelvis_ke_J: float = 0.0
    torso_ke_J: float = 0.0
    arm_ke_J: float = 0.0
    forearm_ke_J: float = 0.0
    total_energy_transfer_J: float = 0.0
    torso_to_arm_transfer_ratio: float = 0.0
    pelvis_to_torso_transfer_ratio: float = 0.0
    torso_to_pelvis_rot_ratio: float = 0.0
    # Share of chain energy reaching the distal segments. "Efficiency" has no
    # standard definition in the literature — this is our own ratio, hence _proxy_.
    energy_transfer_proxy_pct: float = 0.0
    # Full 6-DOF Pelvis
    pelvis_tilt_range_deg: float = 0.0
    pelvis_list_range_deg: float = 0.0
    pelvis_tz_range_m: float = 0.0
    # Lower-body kinematics (bilateral peak values)
    peak_hip_flexion_r_deg: float = 0.0
    peak_hip_flexion_l_deg: float = 0.0
    peak_knee_flexion_r_deg: float = 0.0
    peak_knee_flexion_l_deg: float = 0.0
    peak_ankle_dorsiflexion_r_deg: float = 0.0
    peak_ankle_dorsiflexion_l_deg: float = 0.0
    hip_flexion_asymmetry_deg: float = 0.0
    knee_flexion_asymmetry_deg: float = 0.0
    # Lower-body kinetics (Newton-Euler)
    peak_knee_torque_r_Nm: float = 0.0
    peak_knee_torque_l_Nm: float = 0.0
    peak_ankle_torque_r_Nm: float = 0.0
    peak_ankle_torque_l_Nm: float = 0.0
    peak_knee_power_r_W: float = 0.0
    peak_knee_power_l_W: float = 0.0
    # Linear inverse dynamics (pelvis segment F=ma).
    # PROXY, not a true joint reaction force: derived from segment kinematics with
    # no measured ground reaction force, so the ground-contact term is absent.
    # Use for relative/between-swing comparison, not absolute load. See METRICS.md.
    peak_pelvis_force_ap_N: float = 0.0   # anterior-posterior (tx)
    peak_pelvis_force_vert_N: float = 0.0  # vertical (ty)
    peak_pelvis_force_lat_N: float = 0.0   # lateral (tz)
    peak_pelvis_force_resultant_N: float = 0.0
    # Weight shift / lateral balance
    lateral_sway_range_m: float = 0.0
    lateral_sway_at_plant_m: float = 0.0
    weight_shift_timing_pct: float = 0.0   # % of swing when peak lateral shift occurs
    # Bilateral arm kinematics
    peak_arm_flex_l_deg: float = 0.0
    peak_elbow_flex_l_deg: float = 0.0
    arm_flex_asymmetry_deg: float = 0.0
    peak_prosup_r_deg: float = 0.0
    peak_prosup_l_deg: float = 0.0
    # Blast Motion-aligned metrics
    time_to_contact_s: float = 0.0
    rotational_acceleration_deg_s2: float = 0.0
    pelvis_torso_contribution_pct: float = 0.0
    max_hand_speed_mph: float = 0.0
    peak_pelvis_omega_3d_deg_s: float = 0.0
    # ── Pelvis / lower-half metrics (see METRICS.md for citations) ──────────
    # X-Factor Stretch: separation gained AFTER transition begins, over and above
    # the separation already held at the top. Cheetham et al. (2001, 2008) found
    # stretch — not static X-Factor — is the stronger clubhead/bat-speed correlate.
    x_factor_stretch_deg: float = 0.0
    # Second link of the kinetic chain. sequence_timing_ms covers pelvis→torso;
    # this covers torso→lead arm. Kwon et al. (2013).
    torso_arm_sequence_gap_ms: float = 0.0
    # One swing's marker-timed torso-to-lead-arm gap. Too scattered to show for a
    # single swing; subject_profile turns it into the player's median.
    torso_arm_burst_gap_ms: Optional[float] = None
    # 'video' when the hip turn was read from the video (hip_video.py), else ''.
    sequence_method: str = ''
    # Pelvis rotation opened from swing start to contact. Single-frame read, so it
    # carries no derivative noise — the most robust metric in this group on
    # markerless data. Welch et al. (1995); Fortenbaugh et al. (2011): 40–75° in pros.
    pelvis_rotation_at_contact_deg: float = 0.0
    # Rotation swept from the top of the backswing to contact. Invariant to how the
    # athlete was oriented to the cameras, so it compares across setups where the
    # absolute angle above does not.
    pelvis_rotation_excursion_deg: float = 0.0
    # How the contact frame was found: peak_hand_speed, hand_deceleration_impact,
    # or peak_pelvis_omega_fallback. Surfaced because every "at contact" number
    # inherits the accuracy of this event.
    contact_detection_method: str = "none"
    # Peak lead-hip internal-rotation torque — the drive behind pelvis rotation.
    # Ae et al. (2017); Talmage et al. (2024).
    peak_lead_hip_ir_torque_Nm: float = 0.0
    # Rate the pelvis sheds angular velocity after its peak. Putnam (1993): rapid
    # proximal deceleration is what transfers momentum distally. A pelvis that stays
    # fast is a pelvis that never handed its energy up the chain.
    pelvis_decel_rate_deg_s2: float = 0.0
    # Time from swing start to peak pelvis angular velocity.
    time_to_peak_pelvis_ms: float = 0.0
    # Same, measured from front-foot plant — the form reported in the literature.
    # Welch et al. (1995): elite hitters peak ~50–100 ms after plant.
    time_to_peak_pelvis_from_plant_ms: float = 0.0
    # ── Bat-ball contact force (kinematics-derived) ─────────────────────────
    # Order-of-magnitude estimate from the hand deceleration spike at contact;
    # at 60 Hz with a 15 Hz filter the true 1 ms impact transient is largely
    # smoothed away, so real peak forces (4-9 kN) will read lower.
    peak_contact_force_N: float = 0.0
    contact_impulse_Ns: float = 0.0
    # ── Whole-body ground reaction force (CoM-derived, requires .trc) ───────
    # Newton's second law on the whole-body centre of mass built from de Leva
    # segment fractions. Fluit et al. 2014 report ~10-15% BW vertical MAE vs
    # a force plate; 0.0 when no .trc is supplied.
    peak_grf_vert_N: float = 0.0
    peak_grf_vert_BW: float = 0.0    # peak vertical GRF as fraction of body weight
    peak_grf_ap_N: float = 0.0
    peak_grf_ml_N: float = 0.0
    # ── Bottom-up inverse dynamics (per-joint moments) ──────────────────────
    # Newton-Euler chain from GRF up through foot → shank → thigh, per leg.
    # Includes gravity through the leg and the ground reaction path, which
    # τ = I·α alone did not. Populated only when both .trc and GRF succeed;
    # 0.0 otherwise. See backend/bottom_up_id.py for the derivation.
    peak_ankle_moment_id_l_Nm: float = 0.0
    peak_ankle_moment_id_r_Nm: float = 0.0
    peak_knee_moment_id_l_Nm:  float = 0.0
    peak_knee_moment_id_r_Nm:  float = 0.0
    peak_hip_moment_id_l_Nm:   float = 0.0
    peak_hip_moment_id_r_Nm:   float = 0.0
    peak_ankle_force_id_l_N: float = 0.0
    peak_ankle_force_id_r_N: float = 0.0
    peak_knee_force_id_l_N:  float = 0.0
    peak_knee_force_id_r_N:  float = 0.0
    peak_hip_force_id_l_N:   float = 0.0
    peak_hip_force_id_r_N:   float = 0.0
    # Per-foot peak vertical GRF from the sigmoid split — the quantity a force
    # plate measures directly, so the cleanest single check against Cortex.
    peak_grf_vert_l_N: float = 0.0
    peak_grf_vert_r_N: float = 0.0

def _gate_findings(findings: List[str], recommendations: List[str], blocks: list,
                   evidence: dict):
    """Drop findings and recommendations built on a measure flagged unreliable.

    blocks: (findings_start, recommendations_start, label, metric_keys) in order;
    each block runs until the next one starts. Dropped blocks are replaced by one
    line naming what could not be assessed, so the reader knows why.
    """
    bad = {k for k, v in (evidence or {}).items() if isinstance(v, dict) and v.get('reliable') is False}
    if not bad or not blocks:
        return findings, recommendations
    ends = blocks[1:] + [(len(findings), len(recommendations), None, ())]
    keep_f, keep_r, dropped = [], [], []
    for (f0, r0, label, keys), (f1, r1, _, _) in zip(blocks, ends):
        if keys and bad & set(keys):
            if f1 > f0 or r1 > r0:
                dropped.append(label)
            continue
        keep_f += findings[f0:f1]
        keep_r += recommendations[r0:r1]
    # anything appended before the first block
    keep_f = findings[:blocks[0][0]] + keep_f
    keep_r = recommendations[:blocks[0][1]] + keep_r
    if dropped:
        keep_f.insert(0, 'Not assessed on this capture (tracking was not reliable enough): '
                      + ', '.join(dropped) + '.')
    return keep_f, keep_r


def _metric_evidence_block(metrics: dict, rotation_ctx: dict) -> dict:
    """Per-metric evidence tier + per-capture reliability. Degrades to {} if the
    registry is unavailable, so a missing module cannot break an analysis."""
    if not _HAS_EVIDENCE:
        return {}
    try:
        return build_metric_evidence({'metrics': metrics, '_rotation_context': rotation_ctx})
    except Exception:
        return {}


def _build_data_quality(trc_metrics: dict, has_grf: bool = False) -> dict:
    """
    Returns a data quality and validation context block for the API response.
    """
    has_trc = trc_metrics.get('max_hand_speed_mps', 0.0) > 0

    grf_status = {
        'force_plates_used': False,
        'grf_source': (
            'whole_body_CoM_Newton (F=ma_com from TRC markers); peak vertical within ~0.10 BW of force plates'
            if has_grf else
            'none — no TRC markers available for CoM estimation'
        ),
        'impact': (
            'CoM-derived GRFs reduce pelvis residuals and improve lower-extremity torque accuracy. '
            'Peak vertical force checked on 74 swings from 8 hitters. Sideways force has not been validated.'
            if has_grf else
            'Lower-extremity joint torques (knee, ankle) are less accurate without GRFs. '
            'Upper-body torques (shoulder, elbow, lumbar) are less GRF-dependent and more reliable.'
        ),
    }

    return {
        "opencap_validation": {
            "source": "Uhlrich et al. 2023, PLOS Computational Biology",
            "finding": "OpenCap kinematics validated against force plates: GRF MAE = 6.2% BW",
            "implication": (
                "The .mot kinematics driving this analysis are from the same validated pipeline. "
                "Joint angle accuracy is the primary input quality metric."
            ),
        },
        "grf_status": grf_status,
        "metric_reliability": {
            "high": [
                "pelvis_rotation_range_deg",
                "max_separation_deg (X-Factor)",
                "sequence_timing_ms",
                "peak_pelvis_omega_rad_s",
                "peak_shoulder_torque_Nm (OpenSim ID)",
                "peak_elbow_torque_Nm (OpenSim ID)",
                "peak_lumbar_torque_Nm (OpenSim ID)",
            ],
            "moderate": [
                "peak_hip_torque_Nm (no GRF)",
                "peak_knee_torque_Nm (no GRF)",
                "energy_transfer_proxy_pct",
                "estimated_hand_speed_mph (angular velocity method)" if not has_trc
                else "max_hand_speed_mph (TRC wrist markers — valid, but monocular reconstruction has high geometric sensitivity: accuracy degrades when wrist trajectory has large depth component relative to camera axis. Cross-session comparisons unreliable; use within-session trends only.)",
            ],
            "low_or_data_dependent": [
                "stride_length_m (unreliable for long trials >2s)",
                "pelvis_residual_force_N (expected to be large without GRFs)",
                "negative_move_m (no published hitting normative data)",
                "pelvis_ke_J / torso_ke_J (no published hitting normative data)",
            ],
        },
        "trc_markers_used": has_trc,
        "bat_ke_method": (
            "TRC wrist marker velocity (½mv²) — directly measured"
            if has_trc else
            "Angular velocity × lever arm estimate (½mv² with v = ω × forearm_length)"
        ),
        "threshold_evidence": {
            "literature_supported": [
                "max_hip_shoulder_separation (Fleisig et al. 2013, Sports Biomech, n=40 pro batters)",
                "sequence_timing_ms (Taguchi et al. 2023, Fukushima J Med Sci, n=18 Div I batters)",
                "pelvis_rotation_range (Welch et al. 1995, JOSPT)",
                "upper_torso_rotation_range (Welch 1995; Taguchi 2023)",
                "stride_length (Escamilla et al. 2009)",
                "lead_leg_block (Escamilla et al. 2009; Perrett 2024)",
                "torso_coil_at_plant (Escamilla et al. 2009)",
                "pelvis_speed (Escamilla et al. 2009; Welch 1995; Nakata 2014; Punchihewa 2020)",
                "torso_speed (Escamilla et al. 2009; Welch 1995; Nakata 2014)",
            ],
            "coaching_consensus_only": [
                "negative_move", "forward_move", "follow_through_quality",
                "kinetic_chain_efficiency",
            ],
        },
    }


# Below this score a trial is treated as degraded: it still appears in the report
# and stays individually selectable, but it is kept out of multi-swing averages
# so one bad capture can't move an athlete's numbers.
CAPTURE_QUALITY_MIN = 55


def assess_capture_quality(rotation: dict, dims: dict, has_markers: bool,
                           dt: float = None) -> dict:
    """Score how much this capture can be trusted (0-100), with reasons.

    Some trials contain a check swing, a practice move, or a mistracked capture
    rather than a real swing — a 5-star pelvis rotation alongside 3 mph hands is
    contradictory, not talent. Scoring the *capture* separately from the swing
    lets degraded trials be held out of averages instead of silently dragging
    them, and gives the athlete a reason rather than a mysterious number.
    """
    score = 100
    reasons = []

    peak_dgs = float((rotation or {}).get('peak_pelvis_omega_3d_deg_s') or 0.0)
    if peak_dgs <= 0:
        score -= 50
        reasons.append("pelvis rotation could not be measured")
    elif peak_dgs < 150:
        # Disqualifying on its own: no competitive swing turns the pelvis this
        # slowly, so this must not depend on a second flag to be excluded.
        score -= 60
        reasons.append(f"very little pelvis rotation ({peak_dgs:.0f}°/s) — likely a check swing or practice move")
    elif peak_dgs < 250:
        score -= 20
        reasons.append(f"weak pelvis rotation ({peak_dgs:.0f}°/s) for a full swing")

    # Peaks that come together are a finding about the swing, not a poor capture,
    # when the timing was read from markers.
    if ((rotation or {}).get('sequence_indeterminate')
            and rotation.get('sequence_source') not in ('trc_markers', 'video')):
        score -= 15
        reasons.append("sequence order is indeterminate at this capture rate")

    if not has_markers:
        score -= 15
        reasons.append("no marker data — several metrics can't be measured")

    unavailable = [d.get('label', k) for k, d in (dims or {}).items()
                   if d.get('available') is False]
    if unavailable:
        score -= min(20, 5 * len(unavailable))
        reasons.append(f"{len(unavailable)} metric(s) not measurable: {', '.join(unavailable)}")

    # A swing takes roughly 100-400 ms; a window far outside that means the
    # segmentation latched onto the wrong movement.
    swing_ms = None
    if rotation is not None and dt:
        pom = rotation.get('pelvis_omega')
        start = rotation.get('swing_start_frame')
        pk = rotation.get('peak_pelvis_frame')
        if pk is None and pom is not None and len(pom):
            pk = int(np.argmax(np.abs(pom)))
        if pk is not None and start is not None:
            swing_ms = float((float(pk) - int(start)) * dt * 1000.0)
            if swing_ms < 60 or swing_ms > 600:
                score -= 20
                reasons.append(f"implausible swing window ({swing_ms:.0f} ms) — segmentation may have misfired")

    # The hands reached contact before the pelvis started the swing: whatever
    # was segmented is not this swing, so nothing measured on it can be used.
    contact_first = bool((rotation or {}).get('contact_before_swing_start'))
    if contact_first:
        score -= 60
        reasons.append("contact (hand speed) came before the swing started — the swing "
                       "could not be segmented on this capture")

    score = int(max(0, min(100, score)))
    return {
        'score': score,
        'usable': score >= CAPTURE_QUALITY_MIN and not contact_first,
        'reasons': reasons,
        'peak_pelvis_omega_deg_s': round(peak_dgs, 1),
        'swing_window_ms': round(swing_ms, 1) if swing_ms is not None else None,
        'has_markers': bool(has_markers),
    }


class RefinedHittingOptimizer:
    def __init__(self, body_mass_kg: float, body_height_m: float, skill_level: str = 'high_school',
                 bat_mass_kg: float = 0.88, bat_length_m: float = 0.864,
                 instrument: str = None, instrument_note: str = None,
                 handedness: str = None):
        self.body_mass_kg = float(body_mass_kg)
        self.body_height_m = float(body_height_m)
        self.skill_level = skill_level if skill_level in SKILL_LEVEL_BENCHMARKS else 'high_school'
        self.bat_mass_kg = float(bat_mass_kg)
        self.bat_length_m = float(bat_length_m)
        self.instrument = instrument          # e.g. 'wood_stick', 'aluminum_bat', None
        self.instrument_note = instrument_note  # free-text caveat for this session
        # Which side the athlete bats from. The .mot carries no handedness, so
        # without this the lead leg has to be guessed from the pose — which fails
        # on check swings and short captures. 'right' | 'left' | None.
        hd = str(handedness).lower().strip() if handedness else None
        self.handedness = hd if hd in ('right', 'left') else None
        self.g = 9.81
        self.calculate_segment_properties()
        
    def calculate_segment_properties(self):
        self.segments = {}
        for segment_name, params in SEGMENT_PARAMS.items():
            self.segments[segment_name] = {
                'mass': self.body_mass_kg * params['mass_pct'],
                'length': self.body_height_m * params['length_pct'],
                'com_dist': self.body_height_m * params['length_pct'] * params['com_pct'],
                'I': self.body_mass_kg * params['mass_pct'] * 
                     (self.body_height_m * params['length_pct'] * params['rg_pct'])**2
            }
            
    def load_mot_file(self, filepath: str) -> pd.DataFrame:
        with open(filepath, 'r') as f:
            lines = f.readlines()
        header_end = 0
        event_times = {}
        in_degrees = True
        for i, line in enumerate(lines):
            if 'endheader' in line.lower():
                header_end = i + 1
                break
            if line.strip().lower().startswith('indegrees='):
                in_degrees = line.split('=', 1)[1].strip().lower() == 'yes'
            if '=' in line and any(k in line for k in ('fp_10_time', 'contact_time')):
                key, val = line.strip().split('=', 1)
                event_times[key.strip()] = float(val.strip())
        data = pd.read_csv(filepath, sep='\t', skiprows=header_end, skipinitialspace=True)
        data.columns = data.columns.str.strip()
        # Everything downstream assumes degrees. A radian file (inDegrees=no, e.g.
        # from an OpenSim tool or a script) would otherwise be read 57x too small.
        # Translations (pelvis_tx/ty/tz) are in metres either way.
        if not in_degrees:
            rot = [c for c in data.columns
                   if c != 'time' and not c.endswith(('_tx', '_ty', '_tz'))]
            data[rot] = np.degrees(data[rot])
        # Attach event times as metadata via attrs (pandas 1.0+)
        data.attrs.update(event_times)
        return fill_gaps(data)
        
    def load_trc_file(self, filepath: str) -> pd.DataFrame:
        """Parse native .trc file with OpenSim header stripping and flatten columns"""
        try:
            with open(filepath, 'r') as f:
                lines = f.readlines()
        except Exception:
            return None
            
        start_row = 0
        header_line = ""
        # Line 1 is the file name (which may itself contain "time"), so the
        # column header is searched from line 2.
        for i in range(1, min(20, len(lines))):
            if 'Frame#' in lines[i] or 'Time' in lines[i] or 'time' in lines[i].lower() or 'frame#' in lines[i].lower():
                start_row = i
                header_line = lines[i]
                break
                
        if start_row == 0:
            return None
            
        main_cols = [c.strip() for c in header_line.split('\t') if c.strip() != '']
        data_start = start_row + 2
        # Units from the DataRate block (the row after the one naming "Units"):
        # OpenCap writes metres, Cortex and most labs write millimetres. Every
        # downstream speed and force assumes metres.
        scale = 1.0
        for i in range(1, start_row):
            fields = [c.strip() for c in lines[i].split('\t')]
            if 'Units' in fields and i + 1 < len(lines):
                vals = [c.strip() for c in lines[i + 1].split('\t')]
                try:
                    unit = vals[fields.index('Units')].lower()
                    scale = {'mm': 0.001, 'cm': 0.01, 'm': 1.0}.get(unit, 1.0)
                except (IndexError, ValueError):
                    pass
                break
        
        try:
            df = pd.read_csv(filepath, sep='\t', skiprows=data_start, header=None)
            flat_cols = ["Frame", "Time"]
            marker_idx = 2
            for col_idx in range(2, len(df.columns)):
                if marker_idx < len(main_cols):
                    marker_name = main_cols[marker_idx]
                else:
                    marker_name = f"M{marker_idx}"
                    
                axis_idx = (col_idx - 2) % 3
                if axis_idx == 0: axis = 'X'
                elif axis_idx == 1: axis = 'Y'
                else: 
                    axis = 'Z'
                    marker_idx += 1 
                flat_cols.append(f"{marker_name}_{axis}")
                
            df.columns = flat_cols[:len(df.columns)]
            if scale != 1.0:
                df.iloc[:, 2:] = df.iloc[:, 2:].astype(float) * scale
            return fill_gaps(df)
        except Exception:
            return None
            
    def calculate_trc_metrics(self, trc_data: pd.DataFrame) -> Dict:
        """Extract spatial metrics (e.g. hand speed) from 3D marker coordinates"""
        if trc_data is None or len(trc_data) == 0:
            return {'max_hand_speed_mph': 0.0}
        trc_data = fill_gaps(trc_data)

        dt = trc_data['Time'].diff().mean()
        if dt <= 0 or np.isnan(dt): dt = 1/60.0
        fs = 1.0 / dt
        
        max_hand_speed = 0.0
        peak_time = 0.0
        contact_time = 0.0
        contact_impulse = 0.0
        contact_force = 0.0
        times = trc_data['Time'].values.astype(float)
        # Hand speed from both wrists (both hands hold the bat): each marker is
        # despiked, the swing moment is found from the two wrists together (see
        # below), and hand speed is the fastest wrist within 30 ms of it, so a
        # tracking jump or follow-through burst on one wrist cannot become
        # "hand speed". Previously the fastest marker anywhere in the clip was
        # taken, and a lead-wrist burst in the follow-through read 40+ mph.
        # Previously the single fastest marker anywhere in the clip was taken, and
        # a lead-wrist jump in the follow-through read 40+ mph.
        sides = {'R': ['RWrist', 'r_lwrist_study', 'r_mwrist_study', 'r_wrist_radius', 'r_wrist_ulna', 'RWRA', 'RWRB'],
                 'L': ['LWrist', 'L_lwrist_study', 'L_mwrist_study', 'l_wrist_radius', 'l_wrist_ulna', 'LWRA', 'LWRB']}
        marker_speed = {}
        n_fixed = 0
        for sd, names in sides.items():
            for wrist in names:
                if f'{wrist}_X' not in trc_data.columns:
                    continue
                xyz = trc_data[[f'{wrist}_{a}' for a in 'XYZ']].values.astype(float)
                xyz, k = despike_marker(xyz, times)
                n_fixed += k
                if HAS_SCIPY:
                    xyz = np.column_stack([butter_lowpass_filter(xyz[:, i], 15.0, fs) for i in range(3)])
                marker_speed[(sd, wrist)] = np.linalg.norm(np.gradient(xyz, dt, axis=0), axis=1)
        side_speed = {}
        for sd, names in sides.items():
            # Timing per side from its first (primary) marker present.
            for wrist in names:
                if (sd, wrist) in marker_speed:
                    side_speed[sd] = marker_speed[(sd, wrist)]
                    break
        if side_speed:
            # When is the swing? Both hands hold one bat, so the swing is where
            # the two wrists move fast TOGETHER: the peak of the slower wrist, the
            # same timing the crop uses (hand_peak_time). A burst on one wrist alone is
            # tracking: OpenCap loses the lead arm as it wraps behind the body in
            # the follow-through (35-40 mph for ~0.1 s), and on Talen 1007 the
            # right wrist read 26.6 mph ~0.5 s before the swing while the left
            # read 0.6. Taking "the earlier of two disagreeing peaks" reported
            # that burst as hand speed on 5 of his 10 trials.
            _hp = hand_peak_time(trc_data)
            if _hp is not None:
                pk0 = int(np.argmin(np.abs(times - _hp)))
            elif len(side_speed) == 2:
                pk0 = int(np.argmax(np.min(np.vstack(list(side_speed.values())), axis=0)))
            else:
                pk0 = int(np.argmax(next(iter(side_speed.values()))))
            # Hand speed: the fastest wrist marker within 30 ms of that moment.
            w0, w1 = max(0, pk0 - int(0.03 * fs)), min(len(times), pk0 + int(0.03 * fs) + 1)
            best = max(marker_speed.values(), key=lambda v: float(np.max(v[w0:w1])))
            pk = w0 + int(np.argmax(best[w0:w1]))
            max_hand_speed = float(best[pk])
            peak_time = float(times[pk])
            speed = best

            # Contact is the sharpest DECELERATION after the speed peak, not
            # the peak itself. The wrists top out while the barrel is still
            # whipping past them, so wrist peak speed leads bat-ball contact
            # by a few frames; the hands then get braked as the barrel meets
            # the ball. Validated on Emilio_1_10 against video: peak speed
            # 0.667s, deceleration 0.717s, visible contact ~0.730s.
            contact_time = peak_time
            hi = min(len(speed), pk + int(0.15 * fs) + 1)
            if hi - pk >= 3:
                acc = np.gradient(speed, dt)
                _decel_frame = int(np.argmin(acc[pk:hi])) + pk
                contact_time = float(times[_decel_frame])
                # Contact-force estimate (order of magnitude): hand+bat braked by
                # the ball, F ~ m_effective * peak deceleration, J = m * dv.
                _m_forearm = self.body_mass_kg * SEGMENT_PARAMS['forearm']['mass_pct']
                m_eff = 2.0 * _m_forearm + getattr(self, 'bat_mass_kg', 0.85)
                _lo = max(0, _decel_frame - 1)
                _hi = min(len(speed) - 1, _decel_frame + 1)
                dv = float(speed[_lo] - speed[_hi])
                contact_impulse = float(m_eff * max(0.0, dv))
                contact_force = float(m_eff * abs(np.min(acc[pk:hi])))

        metrics = {
            'max_hand_speed_mps': float(max_hand_speed),
            'max_hand_speed_mph': float(max_hand_speed) * 2.23694,
            'hand_speed_peak_time_s': peak_time,
            'hand_contact_time_s': contact_time,
            'contact_impulse_Ns': contact_impulse,
            'peak_contact_force_N': contact_force,
            'wrist_frames_despiked': n_fixed,
        }
        return metrics
        
    def calculate_marker_separation(self, trc_data: pd.DataFrame) -> Optional[Dict]:
        """Thorax-vs-pelvis axial separation (X-Factor) computed from markers.

        OpenSim's lumbar_rotation coordinate is not usable for this on OpenCap
        output: it clips at exactly 90.0 deg (the joint's stop) on 3 of 4 Emilio
        trials, and where it does not clip it still roughly doubles the true value
        — 74.0 deg against a marker-derived 38.3 deg on Emilio_1_10, versus an
        anatomical ceiling near 50-70 deg. Torso markers were checked and are clean,
        so the inflation is in the model/IK, not the capture.

        Each shoulder/pelvis line is projected onto the plane normal to the TRUNK's
        own long axis before the angle is taken. Projecting onto the global
        horizontal instead lets forward trunk tilt leak into the axial measure,
        which is what produced a 132 deg reading on the same trial.

        Returns None when the required markers are absent.
        """
        if trc_data is None or len(trc_data) == 0:
            return None

        # OpenCap emits two different marker vocabularies: the monocular pipeline
        # uses sternum/r_shoulder/r_ASIS, while the standard multi-camera
        # PostAugmentation set uses Neck/RShoulder/r.ASIS_study. Resolve either.
        def pick(*candidates):
            for c in candidates:
                if f'{c}_X' in trc_data.columns:
                    return c
            return None

        n_lsh = pick('L_shoulder_study', 'l_shoulder', 'LShoulder', 'L_shoulder')
        n_rsh = pick('r_shoulder_study', 'r_shoulder', 'RShoulder', 'R_shoulder')
        n_las = pick('L.ASIS_study', 'l_ASIS', 'LASI', 'LHip')
        n_ras = pick('r.ASIS_study', 'r_ASIS', 'RASI', 'RHip')
        n_top = pick('C7_study', 'C7', 'Neck', 'sternum')
        # PSIS pair is optional but strongly preferred: with all four pelvis markers
        # the transverse plane is defined anatomically instead of being inferred from
        # the ASIS line plus a trunk vector.
        n_lps = pick('L.PSIS_study', 'l_PSIS', 'LPSI')
        n_rps = pick('r.PSIS_study', 'r_PSIS', 'RPSI')
        if not all([n_lsh, n_rsh, n_las, n_ras, n_top]):
            return None

        dt = trc_data['Time'].diff().mean()
        if dt <= 0 or np.isnan(dt):
            dt = 1 / 60.0
        fs = 1.0 / dt

        def M(n):
            cols = [trc_data[f'{n}_{a}'].values for a in 'XYZ']
            if HAS_SCIPY:
                cols = [butter_lowpass_filter(c, 15.0, fs) for c in cols]
            return np.column_stack(cols)

        def unit(v):
            n = np.linalg.norm(v, axis=1, keepdims=True)
            n[n == 0] = 1.0
            return v / n

        asis_mid = (M(n_ras) + M(n_las)) / 2.0
        pel_ml = unit(M(n_las) - M(n_ras))          # pelvis medio-lateral axis

        # Pelvis superior axis. With the PSIS pair the transverse plane is defined
        # anatomically (ISB convention): the ASIS-PSIS plane sets it, independent of
        # how the trunk above happens to be leaning. Without PSIS we fall back to the
        # trunk vector, which is the weaker definition the earlier version used
        # throughout — it lets trunk lean contaminate the axial measure.
        if n_lps and n_rps:
            psis_mid = (M(n_rps) + M(n_lps)) / 2.0
            fwd = unit(asis_mid - psis_mid)          # pelvis anterior axis
            pel_sup = unit(np.cross(pel_ml, fwd))
            frame_basis = 'asis_psis'
        else:
            pel_sup = unit(M(n_top) - asis_mid)
            frame_basis = 'trunk_vector'

        # Re-orthogonalise the ML axis against the superior axis so the pair forms a
        # genuine frame rather than two nearly-parallel vectors.
        pel_ml = unit(pel_ml - np.sum(pel_ml * pel_sup, axis=1, keepdims=True) * pel_sup)

        # Thorax orientation is taken about the C7-to-shoulder-midpoint axis rather
        # than from the raw shoulder line alone. The shoulder line carries scapular
        # protraction/retraction on top of thoracic rotation — the lead shoulder
        # protracts while the trail retracts through a swing — which inflated the
        # earlier reading to 91.8 deg on the multi-camera trial, past the ~70 deg
        # anatomical ceiling. Referencing C7 removes the part of that motion that
        # translates the shoulders without rotating the thorax.
        sh_mid = (M(n_lsh) + M(n_rsh)) / 2.0
        c7 = M(n_top)
        thx_sup = unit(sh_mid - asis_mid)
        thx_ml = unit(M(n_lsh) - M(n_rsh))
        thx_ml = unit(thx_ml - np.sum(thx_ml * thx_sup, axis=1, keepdims=True) * thx_sup)

        # Axial separation: thorax ML axis expressed in the PELVIS transverse plane.
        # Projecting into the pelvis's own plane — not a global horizontal and not a
        # generic trunk-normal plane — is what makes this an axial measure rather
        # than a mixture of twist, lean and tilt.
        proj = unit(thx_ml - np.sum(thx_ml * pel_sup, axis=1, keepdims=True) * pel_sup)
        pel_fwd = unit(np.cross(pel_sup, pel_ml))
        sep = np.degrees(np.arctan2(np.sum(proj * pel_fwd, axis=1),
                                    np.sum(proj * pel_ml, axis=1)))
        # Express as deviation from the athlete's own neutral stance rather than as a
        # raw geometric angle, which carries an arbitrary offset from marker placement.
        sep = np.unwrap(np.radians(sep)) * 180.0 / np.pi
        sep = sep - np.median(sep[:max(3, int(0.25 * fs))])

        return {
            'separation_deg': sep,
            'time': trc_data['Time'].values,
            'max_separation_deg': float(np.max(np.abs(sep))),
            'frame_basis': frame_basis,
            'markers_used': {'shoulders': [n_lsh, n_rsh], 'asis': [n_las, n_ras],
                             'psis': [n_lps, n_rps], 'top': n_top},
        }

    def calculate_rotational_torques_refined(self, data: pd.DataFrame, wrist_speed_mps: float = 0.0,
                                             hand_speed_peak_time_s: float = 0.0,
                                             marker_separation: Optional[Dict] = None,
                                             marker_sequence: Optional[Dict] = None,
                                             hip_video=None) -> Dict:
        data = fill_gaps(data)
        dt = data['time'].diff().mean()
        fs = 1.0 / dt if dt > 0 else 60.0
        
        # OpenCap generates jumping angles across -180/180 boundaries. We must UNWRAP them!
        if 'pelvis_rotation' not in data.columns or 'lumbar_rotation' not in data.columns:
            return None
            
        pelvis_angle_raw = np.deg2rad(data['pelvis_rotation'].values)
        pelvis_angle_unwrapped = np.unwrap(pelvis_angle_raw)

        # BUG 4 FIX: lumbar_rotation hits OpenSim's ±90° joint limit and can jump 174° in
        # one frame. np.unwrap only handles ±180° wraps so it misses this.
        # Detect frames where the signal is clamped at the joint limit and interpolate over
        # them before filtering — this prevents the Butterworth filter from smoothing through
        # the discontinuity and creating spurious high-velocity artifacts.
        lumbar_raw_deg = data['lumbar_rotation'].values.copy()
        # Repair IK joint-limit artifacts in lumbar_rotation:
        # OpenSim's Rajagopal model clamps lumbar_rotation at ±90°. When the IK hits the
        # limit, the angle saturates for several frames then snaps back. The saturation
        # frames AND the release frame immediately after are both artifacts.
        # Strategy:
        #  1. Flag frames stuck at the joint limit (|angle| >= 89.5°).
        #  2. Also flag the frame *after* any clamped run (the release/snap frame).
        #  3. Linearly interpolate over all flagged frames.
        # Secondary check: any single-frame jump faster than LUMBAR_SNAP_DEG_S (30° per
        # frame at 120 Hz; a rate, so the rule does not change with the frame rate)
        # that isn't already flagged is also
        # a discontinuity artifact — extend the mask to cover it.
        limit = 89.5  # deg — just inside the ±90° OpenSim joint limit
        bad = np.abs(lumbar_raw_deg) >= limit
        # Dilate by 1 frame to the right (mask release frame after each saturated run)
        bad_dilated = bad.copy()
        bad_dilated[1:] |= bad[:-1]
        # Also mask frames with single-frame jumps > 30° that aren't yet masked
        jumps = np.abs(np.diff(lumbar_raw_deg)) / max(dt, 1e-9)   # deg/s
        jump_frames = np.where(jumps > LUMBAR_SNAP_DEG_S)[0] + 1  # frame where the snap appears
        for jf in jump_frames:
            bad_dilated[max(0, jf-1):min(len(bad_dilated), jf+2)] = True
        # Interpolate over bad frames using surrounding valid values
        if np.any(bad_dilated):
            good = ~bad_dilated
            if good.sum() >= 2:  # need at least 2 valid points to interpolate
                idx = np.arange(len(lumbar_raw_deg))
                lumbar_raw_deg = np.interp(idx, idx[good], lumbar_raw_deg[good])
        lumbar_angle_unwrapped = np.unwrap(np.deg2rad(lumbar_raw_deg))

        # Hips read from the swing video (hip_video.py): the model's pelvis follows
        # OpenCap's hip markers, which miss the start of the turn. The pelvis angle is
        # corrected here, once, so speed, turn, direction and energy all follow; the
        # same angle is taken off the trunk twist, so the torso itself is unchanged.
        _uncorrected = None
        if isinstance(hip_video, dict) and HAS_SCIPY:
            _shift = hip_video_shift(data['time'].values, np.gradient(
                butter_lowpass_filter(pelvis_angle_unwrapped, 15.0, fs), dt), hip_video)
            _uncorrected = pelvis_angle_unwrapped
            pelvis_angle_unwrapped = pelvis_angle_unwrapped + _shift
            lumbar_angle_unwrapped = lumbar_angle_unwrapped - _shift

        # shoulder_angle = absolute thorax orientation (pelvis + lumbar relative twist)
        shoulder_angle_unwrapped = pelvis_angle_unwrapped + lumbar_angle_unwrapped
        
        if HAS_SCIPY:
            # 1. Zero-lag Butterworth filter (Cutoff: 15Hz) to remove OpenCap high-frequency noise
            cutoff_hz = 15.0
            pelvis_angle = butter_lowpass_filter(pelvis_angle_unwrapped, cutoff_hz, fs)
            lumbar_angle = butter_lowpass_filter(lumbar_angle_unwrapped, cutoff_hz, fs)
            # Absolute thorax orientation = pelvis + lumbar (for shoulder kinetics)
            shoulder_angle = pelvis_angle + lumbar_angle

            # 2. Dynamic Savitzky-Golay window based on actual framerate (~100ms window)
            window_size = int(0.10 * fs)
            if window_size % 2 == 0:
                window_size += 1
            window_size = max(11, window_size)

            pelvis_omega = savgol_smooth_and_diff(pelvis_angle, window=window_size, polyorder=3, deriv=1, dt=dt)
            pelvis_alpha = savgol_smooth_and_diff(pelvis_angle, window=window_size, polyorder=3, deriv=2, dt=dt)

            lumbar_omega = savgol_smooth_and_diff(lumbar_angle, window=window_size, polyorder=3, deriv=1, dt=dt)

            # BUG 4 FIX: Use absolute thorax omega/alpha for shoulder kinetics.
            # shoulder_omega = d/dt(pelvis + lumbar) = pelvis_omega + lumbar_omega.
            # This is correct physics. The inflated values in the original code were caused
            # by the joint-limit artifact in lumbar_rotation (now fixed by interpolation above).
            shoulder_omega = savgol_smooth_and_diff(shoulder_angle, window=window_size, polyorder=3, deriv=1, dt=dt)
            shoulder_alpha = savgol_smooth_and_diff(shoulder_angle, window=window_size, polyorder=3, deriv=2, dt=dt)
        else:
            pelvis_angle  = pelvis_angle_unwrapped
            lumbar_angle  = lumbar_angle_unwrapped
            shoulder_angle = pelvis_angle + lumbar_angle

            pelvis_smooth  = smooth_data(pelvis_angle, window=11)
            pelvis_omega   = np.gradient(pelvis_smooth, dt)
            pelvis_alpha   = np.gradient(pelvis_omega, dt)

            lumbar_smooth  = smooth_data(lumbar_angle, window=11)
            lumbar_omega   = np.gradient(lumbar_smooth, dt)

            shoulder_smooth = smooth_data(shoulder_angle, window=11)
            shoulder_omega  = np.gradient(shoulder_smooth, dt)
            shoulder_alpha  = np.gradient(shoulder_omega, dt)
        
        # The swing's landmarks (start, hip peak as the end of "up to contact") always come
        # from the uncorrected hips. The video moves the hip peak earlier; when it moved
        # the landmarks too, every window ending there was cut short, and lead-leg
        # block, torso direction and follow-through changed although nothing about
        # them had been measured differently.
        ev_angle, ev_omega = pelvis_angle, pelvis_omega
        if _uncorrected is not None:
            ev_angle = butter_lowpass_filter(_uncorrected, cutoff_hz, fs)
            ev_omega = savgol_smooth_and_diff(ev_angle, window=window_size, polyorder=3, deriv=1, dt=dt)

        trunk_I = self.segments['trunk']['I']
        hip_inertia = trunk_I
        hip_torque = hip_inertia * pelvis_alpha
        
        upper_arm_I = self.segments['upper_arm']['I']
        forearm_I = self.segments['forearm']['I']
        bat_mass = self.bat_mass_kg
        # Bat modelled as uniform rod: I = (1/12)*m*L^2 about CoM, then parallel axis to handle
        # Simplified: use (1/3)*m*L^2 (rod rotating about one end — grip end)
        bat_I = (1.0 / 3.0) * bat_mass * (self.bat_length_m ** 2)
        
        shoulder_inertia = trunk_I + 2 * (upper_arm_I + forearm_I) + bat_I
        shoulder_torque = shoulder_inertia * shoulder_alpha

        inertia_ratio = shoulder_inertia / hip_inertia
        hip_power     = hip_torque * pelvis_omega
        shoulder_power = shoulder_torque * shoulder_omega

        # Detect swing start: find the last quiet frame before the sustained ramp to peak.
        # 
        # Design: a baseball swing has a clear signature — pelvis omega is near-zero for
        # most of the trial, then ramps monotonically to a single dominant peak over 100-400ms.
        # The swing start is the last frame below an onset threshold before that ramp begins.
        #
        # Algorithm: walk backward from peak_pelvis_frame.
        #   - onset_threshold = max(20 deg/s, 12% of peak omega)
        #   - When we drop below threshold after having been above it, that crossing IS the
        #     swing start (the bottom of the ramp). Stop there.
        #   - Hard bound: never search more than 600ms before peak.
        #     600ms chosen to handle slow/deliberate practice swings (all real swings < 500ms).
        #
        # Edge cases handled:
        #   - Long trials (4-8s of setup): the backward scan terminates at the ramp bottom,
        #     not at a sign reversal 3 seconds earlier.
        #   - Multiple movements before the swing: the ramp-finding scan stops at the quiet
        #     period between the last preparatory movement and the swing ramp.
        #   - Drill files (upper_first, lower_first): if the preceding drill movement has
        #     already decayed to quiet before the actual swing ramp, the detector finds the
        #     correct quiet gap between them.
        # The pelvis peak is the one that drives the hands. Taken anywhere in the
        # clip, |omega| let a faster turn while walking off or a reverse unwind
        # after the finish win (Keller 1002: a -289 deg/s unwind 667 ms after the
        # swing), and a peak after the hands pushed swing start past contact. With
        # a hand (marker) contact time, the peak is searched from 0.4 s before it
        # to 0.1 s after, in the direction the pelvis turned on the way to contact.
        def _window_peak(sig, lo, hi):
            # A peak, not the window's edge: a turn still speeding up at the last
            # frame searched is the next movement (Sean 1011: a burst starting
            # 100 ms after contact outranked the 364 deg/s swing peak before it).
            w = np.asarray(sig[lo:hi], dtype=float)
            if len(w) == 0:
                return lo
            inner = [i for i in range(1, len(w) - 1)
                     if w[i] > 0 and w[i] >= w[i - 1] and w[i] >= w[i + 1]]
            return lo + (max(inner, key=lambda i: w[i]) if inner else int(np.argmax(w)))

        _n = len(pelvis_omega)
        _times = data['time'].values.astype(float)
        hand_frame = None
        if hand_speed_peak_time_s and hand_speed_peak_time_s > 0:
            hand_frame = int(np.argmin(np.abs(_times - hand_speed_peak_time_s)))
        if hand_frame is not None:
            pk_lo = max(0, hand_frame - int(round(0.40 * fs)))
            pk_hi = min(_n, hand_frame + int(round(0.10 * fs)) + 1)
            _turn = float(ev_angle[hand_frame] - ev_angle[pk_lo])
            swing_dir = 1.0 if _turn >= 0 else -1.0
            peak_pelvis_frame_global = _window_peak(swing_dir * ev_omega, pk_lo, pk_hi)
        else:
            pk_lo, pk_hi = 0, _n
            peak_pelvis_frame_global = int(np.argmax(np.abs(ev_omega)))
            swing_dir = 1.0 if ev_omega[peak_pelvis_frame_global] >= 0 else -1.0
        swing_start = 0
        _max_swing_frames = int(0.60 * fs)   # 600ms hard bound

        # Use Driveline event timestamp (fp_10_time) when available — eliminates detection variability
        if 'fp_10_time' in data.attrs:
            fp_time = data.attrs['fp_10_time']
            times = data['time'].values
            swing_start = int(np.argmin(np.abs(times - fp_time)))
        else:
            pk = peak_pelvis_frame_global
            peak_omega_dgs = abs(ev_omega[pk]) * 180.0 / np.pi
            onset_thr_dgs = max(20.0, peak_omega_dgs * 0.12)   # deg/s
            onset_thr_rad = onset_thr_dgs * np.pi / 180.0      # rad/s
            search_lo = max(0, pk - _max_swing_frames)

            # Walk backward: track whether we've crossed above the onset threshold.
            # The first time we drop back below it (going backward) is the swing start.
            above = False
            ss_found = False
            for i in range(pk - 1, search_lo - 1, -1):
                if abs(ev_omega[i]) >= onset_thr_rad:
                    above = True
                else:
                    if above:
                        # Just crossed below threshold going backward — this is the
                        # bottom of the ramp: the last quiet frame before the swing.
                        swing_start = i
                        ss_found = True
                        break
                    # Still in quiet zone before the ramp — keep tracking
                    swing_start = i

            # Fallback: if the whole 600ms window is above threshold (very short trial
            # that starts mid-swing), use the first frame of the search window.
            if not ss_found or swing_start == 0:
                swing_start = search_lo

        sw = slice(swing_start, None)
        peak_hip_torque      = float(np.max(np.abs(hip_torque[sw])))
        peak_shoulder_torque = float(np.max(np.abs(shoulder_torque[sw])))
        peak_hip_power       = float(np.max(np.abs(hip_power[sw])))
        peak_shoulder_power  = float(np.max(np.abs(shoulder_power[sw])))

        hip_power_per_kg      = peak_hip_power / self.body_mass_kg
        shoulder_power_per_kg = peak_shoulder_power / self.body_mass_kg

        # X-Factor = max hip-shoulder separation BEFORE peak pelvis omega.
        # Use lumbar_angle (relative trunk twist) as the separation signal, measured
        # only in the window from swing_start to peak_pelvis_frame.
        separation_full = lumbar_angle * 180.0 / np.pi
        separation_source = 'model_lumbar_rotation'
        _sep_raw_peak = 0.0
        # Markers win when available: the model coordinate clips at its joint stop
        # and inflates axial separation roughly 2x (see calculate_marker_separation).
        if marker_separation is not None:
            _ms = np.interp(data['time'].values,
                            marker_separation['time'],
                            marker_separation['separation_deg'])
            separation_full = _ms
            separation_source = 'trc_markers'
            # Peak over the WHOLE signal, kept alongside the windowed value so the
            # plausibility check sees the raw excursion. A windowed number can sit
            # under the anatomical ceiling while the signal it came from is wildly
            # past it — which is exactly how the monocular trial passed.
            _sep_raw_peak = float(marker_separation.get('max_separation_deg', 0.0))
        # The hips' own peak, video-corrected when there is one (this is a hip measure).
        _pw = (peak_pelvis_frame_global if _uncorrected is None
               else max(swing_start, _window_peak(swing_dir * pelvis_omega, pk_lo, pk_hi)))
        pre_peak_sep = separation_full[swing_start:_pw + 1]
        max_separation = float(np.max(np.abs(pre_peak_sep))) if len(pre_peak_sep) > 0 else float(np.max(np.abs(separation_full[swing_start:])))
        
        # Incorporating the Arms and Elbow details for Kinematics.
        # The LEAD arm is the front arm: left for a right-handed hitter, right for
        # a lefty. This was previously hardcoded to the right arm, so every
        # right-handed hitter had their TRAIL arm reported as "Lead Arm" — which
        # peaks at a different time and made the kinematic sequence look reversed.
        lead_arm_side = 'l' if (self.handedness or 'right') == 'right' else 'r'

        def _joint_omega(col):
            out = np.zeros_like(pelvis_omega)
            if col not in data.columns:
                return out
            unwrapped = np.unwrap(np.deg2rad(data[col].values))
            if HAS_SCIPY:
                filtered = butter_lowpass_filter(unwrapped, cutoff_hz, fs)
                return savgol_smooth_and_diff(filtered, window=window_size, polyorder=3, deriv=1, dt=dt)
            return np.gradient(smooth_data(unwrapped, window=11), dt)

        arm_col = f'arm_flex_{lead_arm_side}'
        elb_col = f'elbow_flex_{lead_arm_side}'
        # Fall back to the other side if the lead-side column is missing.
        if arm_col not in data.columns:
            arm_col = 'arm_flex_r' if 'arm_flex_r' in data.columns else arm_col
        if elb_col not in data.columns:
            elb_col = 'elbow_flex_r' if 'elbow_flex_r' in data.columns else elb_col
        arm_omega = _joint_omega(arm_col)
        elb_omega = _joint_omega(elb_col)

        # Slice arm/elbow to swing window
        arm_omega_sw  = arm_omega[swing_start:]
        elb_omega_sw  = elb_omega[swing_start:]
        p_omega_sw    = pelvis_omega[swing_start:]
        s_omega_sw    = shoulder_omega[swing_start:]
        lumbar_omega_sw = lumbar_omega[swing_start:]

        # Proximal-to-Distal Sequencing — within swing window only.
        # Use 3D pelvis omega magnitude for pelvis peak (matches Driveline pipeline).
        # Validated ground truth: ~50ms pelvis-before-torso (Driveline landmarks).
        def _om1d(col):
            if col not in data.columns: return np.zeros(len(pelvis_omega))
            # lumbar_rotation is read from the joint-limit-repaired angle, never the
            # raw column: a repaired flip would otherwise come back as a 3000 deg/s
            # spike in every torso signal built here.
            arr = (lumbar_angle_unwrapped if col == 'lumbar_rotation'
                   else np.unwrap(np.deg2rad(data[col].values)))
            if HAS_SCIPY:
                return savgol_smooth_and_diff(butter_lowpass_filter(arr, cutoff_hz, fs), window=window_size, polyorder=3, deriv=1, dt=dt)
            return np.gradient(smooth_data(arr, 11), dt)

        pelvis_om3d = np.sqrt(pelvis_omega**2 + _om1d('pelvis_tilt')**2 + _om1d('pelvis_list')**2)
        # Absolute thorax angular velocity = pelvis_rotation + lumbar_rotation (additive in planar approx).
        # Using relative lumbar alone is WRONG — it peaks early relative to pelvis because the
        # lumbar joint reaches its fastest twist while the pelvis is still accelerating.
        # Absolute thorax correctly peaks AFTER the pelvis, which is what sequence timing measures.
        thorax_abs_omega = pelvis_omega + _om1d('lumbar_rotation')
        torso_om3d = np.sqrt(thorax_abs_omega**2 + _om1d('lumbar_bending')**2)

        # Sub-frame peak interpolation via quadratic fit around argmax.
        # At 60Hz each frame is 17ms, so raw argmax has ±8ms quantization error that
        # produces apparent sequence reversals even when the hitter is sequencing correctly.
        # Fitting a parabola to the 3 samples around the peak gives ~1ms resolution.
        def _subframe_peak(arr, offset):
            """Return fractional frame index of the peak of arr[offset:], offset from start.
            Falls back to integer argmax if the parabola is ill-conditioned."""
            idx = int(np.argmax(arr[offset:]))
            i = idx + offset
            if i == 0 or i >= len(arr) - 1:
                return float(i)
            y0, y1, y2 = arr[i-1], arr[i], arr[i+1]
            denom = y0 - 2*y1 + y2
            if abs(denom) < 1e-12:
                return float(i)
            frac = 0.5 * (y0 - y2) / denom
            frac = max(-1.0, min(1.0, frac))   # clamp to ±1 frame
            return float(i) + frac

        # Pelvis peak first — used to constrain the thorax search. Same window as
        # the axial peak above (tied to the hands), and only while the pelvis turns
        # in the swing direction, so a reverse unwind cannot be the "peak".
        _pel_lo = max(swing_start, pk_lo)
        _pel_hi = max(_pel_lo + 1, pk_hi)
        _pel_fwd = np.where(swing_dir * pelvis_omega > 0, pelvis_om3d, 0.0)
        _ph = _window_peak(_pel_fwd, _pel_lo, _pel_hi)
        peak_hip_frac = _subframe_peak(_pel_fwd[:_ph + 2], _ph)
        peak_hip_frame = int(round(peak_hip_frac))
        event_hip_frac = peak_hip_frac
        if _uncorrected is not None:
            _ev_fwd = np.where(swing_dir * ev_omega > 0, np.sqrt(
                ev_omega**2 + _om1d('pelvis_tilt')**2 + _om1d('pelvis_list')**2), 0.0)
            _ev = _window_peak(_ev_fwd, _pel_lo, _pel_hi)
            event_hip_frac = _subframe_peak(_ev_fwd[:_ev + 2], _ev)

        # Thorax peak: search only within ±200ms of the pelvis peak.
        # This prevents large pre-swing setup movements (arms loading, etc.) from
        # stealing the global argmax and producing -200 to -700ms phantom lags.
        _search_half = int(0.20 * fs)   # 200ms each side
        # The two signals whose peaks are timed: hip line and shoulder line from the
        # markers when there are any, OpenSim joint angles otherwise. Same search
        # windows either way, and only while the segment turns with the swing.
        seq_pelvis, seq_torso = _pel_fwd, torso_om3d
        seq_hip_frac, sequence_source = peak_hip_frac, 'joint_angles'
        if marker_sequence is not None:
            _on_mot = lambda k: np.interp(_times, marker_sequence['time'], marker_sequence[k])
            _mp = np.maximum(swing_dir * _on_mot('pelvis_omega'), 0.0)
            _mt = np.maximum(swing_dir * _on_mot('torso_omega'), 0.0)
            # Markers and angles describe the same hips. If the marker hip line barely
            # turns while the model's does, the files don't match: keep the angles.
            if (_mp[_pel_lo:_pel_hi].max(initial=0.0) > 0.4 * _pel_fwd[_ph]
                    and _mt[_pel_lo:_pel_hi].max(initial=0.0) > 0.0):
                seq_pelvis, seq_torso, sequence_source = _mp, _mt, 'trc_markers'
                _sh = _window_peak(seq_pelvis, _pel_lo, _pel_hi)
                seq_hip_frac = _subframe_peak(seq_pelvis[:_sh + 2], _sh)
        # The video's hip turn replaces the marker one: OpenCap's hip markers miss the
        # early part of the turn (see hip_video.py). It is timed by when each turn
        # starts (half its peak speed), because the true hip speed has a flat top.
        video_lead_ms = None
        if sequence_source == 'trc_markers' and isinstance(hip_video, dict):
            seq_pelvis = np.radians(np.maximum(np.interp(
                _times, hip_video['t'], hip_video['hip'], left=0.0, right=0.0), 0.0))
            _vh = _window_peak(seq_pelvis, _pel_lo, _pel_hi)
            seq_hip_frac = _subframe_peak(seq_pelvis[:_vh + 2], _vh)
            video_lead_ms, sequence_source = float(hip_video['lead_ms']), 'video'
        elif hip_video == 'missing':
            sequence_source = 'video_missing'
        from_markers = sequence_source in ('trc_markers', 'video', 'video_missing') and seq_torso is not torso_om3d
        seq_hip_frame = int(round(seq_hip_frac))
        thr_lo = max(swing_start, seq_hip_frame - _search_half)
        thr_hi = min(len(seq_torso), seq_hip_frame + _search_half + 1)
        peak_shoulder_frac = _subframe_peak(seq_torso[thr_lo:thr_hi], 0) + thr_lo

        peak_shoulder_frame = int(round(peak_shoulder_frac))
        # Bound the arm peak the same way as the thorax. Left unbounded it caught
        # arbitrary local maxima anywhere in the trial (observed 129-640ms on
        # consecutive swings from one athlete), which is noise, not sequencing.
        # OpenCap's shoulder model has no arm_flex coordinate. The fallback of
        # "torso + 1 frame" was then reported as a measured 16.7 ms gap on every
        # swing. The chart now draws the lead arm from its markers. No gap is reported
        # for a single swing (one hitter's eleven swings ran from -53 to +151 ms);
        # subject_profile reports the median when a player's swings agree.
        _marker_arm = (marker_sequence or {}).get(f'arm_omega_{lead_arm_side}')
        seq_arm = None
        if from_markers and _marker_arm is not None:
            seq_arm = np.interp(_times, marker_sequence['time'], _marker_arm)
        elif np.sum(np.abs(arm_omega_sw)) > 0:
            seq_arm = np.abs(arm_omega)
        if seq_arm is not None:
            _arm_abs = seq_arm
            arm_lo = max(swing_start, peak_hip_frame - _search_half)
            arm_hi = min(len(_arm_abs), peak_hip_frame + _search_half + 1)
            if from_markers and hand_frame is not None:
                # The lead arm bursts twice: just before the hands are fastest and
                # again ~200 ms later in the follow-through (67 of 85 Cuesta swings).
                # Only the first belongs to the swing.
                arm_lo = max(swing_start, seq_hip_frame - int(0.05 * fs))
                arm_hi = min(len(_arm_abs), hand_frame + int(0.05 * fs) + 1)
            if from_markers and arm_hi - arm_lo >= 3:
                _ab = _window_peak(_arm_abs, arm_lo, arm_hi)
                peak_arm_frac = _subframe_peak(_arm_abs[:_ab + 2], _ab)
            else:
                peak_arm_frac = (_subframe_peak(_arm_abs[arm_lo:arm_hi], 0) + arm_lo
                                 if arm_hi > arm_lo else peak_shoulder_frac + 1.0)
        else:
            peak_arm_frac = peak_shoulder_frac + 1.0

        sequence_timing_ms = float((peak_shoulder_frac - seq_hip_frac) * dt * 1000.0)
        if video_lead_ms is not None:
            sequence_timing_ms = video_lead_ms

        # A segment speeds up once and slows once in a swing. A signal that surges,
        # nearly stops and surges again inside the swing is tracking, not motion:
        # on a 120 Hz capture (1001_120fps) the torso read 785 -> 71 -> 772 -> 219
        # -> 848 deg/s within 250 ms, and the last spike, on the edge of the search
        # window, was reported as the torso, arm and hand peak together.
        def _surges(sig, lo, hi, high=0.6, low=0.35, half=None):
            if half is None:
                half = max(1, int(round(SURGE_HALF_S * fs)))
            s = np.abs(np.asarray(sig[lo:hi], dtype=float))
            if len(s) < 2 * half + 3 or s.max() <= 0:
                return False
            top = s.max()
            peaks = [i for i in range(half, len(s) - half)
                     if s[i] >= high * top and s[i] == s[i - half:i + half + 1].max()]
            return any(s[a:b + 1].min() < low * top for a, b in zip(peaks, peaks[1:]))

        # (The surge check itself runs below, once contact is known.)
        # A torso peak on the last frame searched is the window's edge, not a peak.
        _edge = max(1, int(round(SEQUENCE_TOL_S * fs)))
        torso_peak_at_edge = bool(peak_shoulder_frame >= thr_hi - 1 - _edge)

        # Resolution uncertainty flags:
        # 1. Timing within the tolerance (15 ms from markers, ~8 ms from angles; was ±1 frame, so it depended on
        #    the frame rate) → order cannot be distinguished.
        # 2. Peak pelvis omega < 120 deg/s → too weak a movement to sequence-analyze
        #    (check swing, practice move, or noisy capture).
        _seq_tol_s = SEQUENCE_TIE_S if from_markers else SEQUENCE_TOL_S
        _tol_ms = _seq_tol_s * 1000.0
        _peak_pelvis_dgs = float(_pel_fwd[_ph]) * 180.0 / np.pi
        sequence_indeterminate = bool(
            abs(sequence_timing_ms) < _tol_ms or
            _peak_pelvis_dgs < 120.0
        )

        frame_tol = _seq_tol_s * fs   # in frames, for the fractional peak indices
        proper_sequence = bool(
            sequence_timing_ms >= -_tol_ms and
            # Arm timing decides nothing when read from markers: it is shown, but
            # too scattered at phone frame rates to fail a swing on.
            (from_markers or peak_shoulder_frac <= (peak_arm_frac + frame_tol))
        )

        # =========================================================================
        # DRIVELINE-INSPIRED: Segmental Kinetic Energy Transfer Analysis
        # =========================================================================
        eps = 1e-6

        # Axial pelvis speed in the swing direction, inside the hand-tied window.
        peak_pelvis_w = float(max(0.0, swing_dir * pelvis_omega[_pw]))

        # Constrain lumbar (torso) omega search to ±200ms around the pelvis peak.
        # Searching the full post-swing window (swing_start to end) picks up post-impact
        # oscillations and marker noise that can be 2–3× larger than the actual swing peak.
        _ke_half = int(0.20 * fs)
        _ke_lo = max(swing_start, peak_hip_frame - _ke_half)
        _ke_hi = min(len(lumbar_omega), peak_hip_frame + _ke_half + 1)
        # Absolute upper-torso rate (pelvis + lumbar twist), which is what the
        # published torso speeds and the torso/pelvis ratio (1.1-1.6, Escamilla
        # 2009; Nakata 2014) refer to. The lumbar twist rate alone peaks early
        # and reads about a third of the real torso speed.
        peak_shoulder_w = float(np.max(np.abs(thorax_abs_omega[_ke_lo:_ke_hi])))

        peak_arm_w_val  = float(np.max(np.abs(arm_omega_sw)))
        peak_elb_w_val  = float(np.max(np.abs(elb_omega_sw)))

        # Segmental Kinetic Energy: KE = 0.5 * I * omega^2
        # All segments use their own angular velocity in their own reference frame.
        # pelvis, torso and arms: absolute rotation rates.
        bat_I = (1.0 / 3.0) * self.bat_mass_kg * (self.bat_length_m ** 2)

        pelvis_ke = 0.5 * hip_inertia * (peak_pelvis_w ** 2)
        # Cap peak_shoulder_w to 2.0× pelvis omega.
        # Empirical calibration on 46 clean Kike swings: mean ratio = 1.22×, p90 = 1.47×,
        # max = 1.90×. A 2.0× cap passes all legitimate values with margin while catching
        # any IK artifact that survived the lumbar_rotation interpolation step above.
        # (Previously 3× — too permissive; Jett's spike at 1692/740=2.3× was passing through.)
        peak_shoulder_w_capped = min(peak_shoulder_w, 2.0 * peak_pelvis_w)
        torso_ke  = 0.5 * trunk_I * (peak_shoulder_w_capped ** 2)
        arm_ke    = 0.5 * (upper_arm_I + forearm_I) * 2 * (peak_arm_w_val ** 2)
        # Forearm segment KE about the elbow. Named for the segment that carries the
        # energy, not the joint it rotates about — the elbow itself has no inertia.
        forearm_ke = 0.5 * forearm_I * 2 * (peak_elb_w_val ** 2)

        # Bat KE = translational (½mv²) + rotational (½Iω²).
        # Translational term uses measured wrist speed from TRC markers when available
        # (most reliable), otherwise falls back to arm angular velocity × lever arm.
        if wrist_speed_mps > 0 and self.bat_mass_kg > 0:
            bat_ke_trans = 0.5 * self.bat_mass_kg * (wrist_speed_mps ** 2)
        else:
            # Fallback: estimate wrist linear speed from arm omega × forearm+hand length
            lever = self.body_height_m * 0.204  # forearm + hand ≈ 20.4% of height
            bat_ke_trans = 0.5 * self.bat_mass_kg * (peak_arm_w_val * lever) ** 2
        bat_ke_rot = 0.5 * bat_I * (peak_arm_w_val ** 2)
        bat_ke = bat_ke_trans + bat_ke_rot

        total_energy_transfer = pelvis_ke + torso_ke + arm_ke + forearm_ke + bat_ke

        torso_to_arm_ratio       = torso_ke / (arm_ke + eps)
        pelvis_to_torso_ratio    = pelvis_ke / (torso_ke + eps)
        torso_to_pelvis_rot_ratio = peak_shoulder_w_capped / (peak_pelvis_w + eps)

        # Fraction of total chain energy that reaches the distal segments (arms + bat).
        # Deliberately NOT called "efficiency": the literature has no agreed formula for
        # kinetic-chain efficiency, and a true one would follow joint-power flow
        # (Robertson & Winter 1980), not a ratio of peak segment energies. This is our
        # own defined proxy — see METRICS.md.
        distal_ke = arm_ke + forearm_ke + bat_ke
        energy_transfer_proxy = (distal_ke / (total_energy_transfer + eps)) * 100.0
        
        # =========================================================================
        # BLAST MOTION-ALIGNED METRICS
        # =========================================================================
        # Time to Contact: swing_start to peak_pelvis_frame (contact proxy) in seconds
        time_to_contact_s = float((peak_pelvis_frame_global - swing_start) * dt)

        # Rotational Acceleration: peak angular acceleration of the shoulder/arm system
        # during the swing window — measures how quickly bat accelerates into swing plane
        # (Blast: higher = better power efficiency, less hand-dominated)
        arm_alpha = np.zeros_like(pelvis_omega)
        if 'arm_flex_r' in data.columns:
            if HAS_SCIPY:
                arm_alpha = savgol_smooth_and_diff(
                    butter_lowpass_filter(np.unwrap(np.deg2rad(data['arm_flex_r'].values)), cutoff_hz, fs),
                    window=window_size, polyorder=3, deriv=2, dt=dt)
            else:
                arm_alpha = np.gradient(arm_omega, dt)
        peak_rotational_accel = float(np.max(np.abs(arm_alpha[swing_start:])) * 180.0 / np.pi)  # deg/s²

        # Pelvis share of total rotational contribution (pelvis vs pelvis + arm) at peak.
        # Conceptually aligned with Blast Motion's "Body Rotation", but NOT that metric:
        # their formula is proprietary and unpublished, so this is our own approximation
        # and the two should not be expected to agree numerically.
        total_omega_at_peak = peak_pelvis_w + peak_arm_w_val + eps
        pelvis_torso_contribution = float((peak_pelvis_w / total_omega_at_peak) * 100.0)

        # ── 3D Angular Velocity Magnitude (matches Driveline's angular_velocity columns) ──
        def _omega_1d(col):
            if col not in data.columns:
                return np.zeros(len(pelvis_omega))
            arr = (lumbar_angle_unwrapped if col == 'lumbar_rotation'
                   else np.unwrap(np.deg2rad(data[col].values)))
            if HAS_SCIPY:
                arr = butter_lowpass_filter(arr, cutoff_hz, fs)
                return savgol_smooth_and_diff(arr, window=window_size, polyorder=3, deriv=1, dt=dt)
            return np.gradient(smooth_data(arr, 11), dt)

        pelvis_omega_x = _omega_1d('pelvis_tilt')
        pelvis_omega_z = _omega_1d('pelvis_list')
        pelvis_omega_3d = np.sqrt(pelvis_omega**2 + pelvis_omega_x**2 + pelvis_omega_z**2)
        torso_omega_x = _omega_1d('lumbar_bending')
        torso_omega_3d = np.sqrt(thorax_abs_omega**2 + torso_omega_x**2)
        # Peaks inside the swing: the pelvis in its hand-tied window, the torso in
        # the window searched for its sequence peak. Taken from swing start to the
        # end of the clip they caught follow-through and walk-off turns.
        peak_pelvis_omega_3d = float(_pel_fwd[_ph])
        peak_torso_omega_3d  = float(np.max(torso_omega_3d[thr_lo:thr_hi])) if thr_hi > thr_lo else 0.0

        # =========================================================================
        # PELVIS / LOWER-HALF METRICS  (citations in METRICS.md)
        # =========================================================================
        # ── Contact frame ────────────────────────────────────────────────────────
        # Anchored to the HANDS, not the pelvis. Peak pelvis omega is systematically
        # early: the pelvis is the first link in the chain and keeps rotating long
        # after it stops accelerating. On Emilio_1_16 the pelvis peaked at t=1.23s
        # while the pelvis angle kept opening until t=1.63s — a 400ms error that made
        # "pelvis rotation at contact" read 26° against a true 54°.
        #
        # The hands are the distal end of the chain, so their speed peaks essentially
        # at ball contact. Falls back to the pelvis only when no arm data exists.
        hands_abs_omega = np.abs(thorax_abs_omega + arm_omega + elb_omega)
        contact_method = 'peak_pelvis_omega_fallback'
        contact_frame = int(min(max(peak_pelvis_frame_global, swing_start),
                                len(pelvis_angle) - 1))

        # Measured contact, when marker data is available. Wrist markers give real
        # hand linear speed, whose peak is bat-ball contact to within a frame or two.
        # Everything below this is inference from joint angles; this is measurement,
        # so it wins outright when present.
        if hand_speed_peak_time_s and hand_speed_peak_time_s > 0:
            _times = data['time'].values
            contact_frame = int(np.argmin(np.abs(_times - hand_speed_peak_time_s)))
            contact_method = 'trc_hand_deceleration'

        elif np.any(hands_abs_omega[swing_start:] > 0):
            # Bound to ±300ms of the pelvis peak so a post-follow-through wobble or a
            # second movement later in the trial cannot masquerade as contact.
            _c_half = int(0.30 * fs)
            c_lo = max(swing_start, peak_pelvis_frame_global - _c_half)
            c_hi = min(len(hands_abs_omega), peak_pelvis_frame_global + _c_half + 1)
            if c_hi > c_lo:
                hands_pk = int(np.argmax(hands_abs_omega[c_lo:c_hi])) + c_lo
                contact_frame = hands_pk
                contact_method = 'peak_hand_speed'

                # Impact refinement. A struck ball puts an impulsive brake on the hands,
                # so the sharpest deceleration just after peak speed marks contact more
                # precisely than the speed peak alone.
                #
                # Only accepted when the spike is distinct (>1.5x the surrounding
                # deceleration), because at 60Hz sampling with a 15Hz filter a real
                # ~1ms impact transient is largely smoothed away. It therefore fires on
                # solid contact and correctly declines to on dry swings and tee work,
                # where there is no impulse to find.
                d_hi = min(len(hands_abs_omega), hands_pk + int(0.08 * fs) + 1)
                if d_hi - hands_pk >= 3:
                    decel = -np.gradient(hands_abs_omega[hands_pk:d_hi], dt)
                    if np.max(decel) > 0:
                        sharp = int(np.argmax(decel)) + hands_pk
                        med = np.median(np.abs(decel))
                        # 3x median, not 1.5x. At 1.5x this fired on a slow rehearsal
                        # swing (peak pelvis 227 deg/s) and placed contact 250ms before
                        # the pelvis finished rotating, which is not a plausible impact.
                        # A struck ball produces a far sharper brake than that.
                        if med > 0 and np.max(decel) > 3.0 * med and sharp > hands_pk:
                            contact_frame = sharp
                            contact_method = 'hand_deceleration_impact'

        contact_frame = int(min(max(contact_frame, 0), len(pelvis_angle) - 1))
        # Contact before the swing started means the segmentation latched onto the
        # wrong movement. It used to be clamped up to swing start (16 of 132 real
        # trials had contact == swing start), which hid the failure and fed a
        # zero-length swing to every metric. Flag it; capture quality then marks
        # the capture unusable.
        contact_before_swing_start = bool(contact_frame < swing_start)

        # ── Transition (top of the backswing) ────────────────────────────────────
        # The instant the pelvis reverses from loading to firing: the last sign change
        # in pelvis angular velocity before its peak (METRIC_FORMULAS.md), searched up
        # to 1 s back.
        #
        # This is a different event from swing_start, which is a speed threshold and is
        # therefore already past the top by the time it triggers, so swing start must
        # not bound the search: bounded by it (and walked back from contact, where the
        # pelvis may already be slowing or reversing) the transition landed on swing
        # start in 117 of 132 real trials and after the pelvis peak in 14, and X-factor
        # stretch read exactly 0 on 31.
        _pk_t = int(min(max(peak_pelvis_frame_global, 0), len(pelvis_omega) - 1))
        _tr_lo = max(0, _pk_t - int(round(1.0 * fs)))
        transition_frame = min(swing_start, _pk_t)   # no reversal within 1 s: no clear top
        for i in range(_pk_t - 1, _tr_lo - 1, -1):
            if swing_dir * ev_omega[i] <= 0:
                transition_frame = i
                break

        # ── X-Factor Stretch (Cheetham et al. 2001, 2008) ────────────────────────
        # Separation gained after the transition, above what was already held at the
        # top. max_separation_deg alone cannot distinguish a hitter who coils to 45°
        # and holds it from one who coils to 45° and stretches to 60° as the pelvis
        # fires — the second is the power pattern, and only stretch sees it.
        # Measured from the transition, per Cheetham: separation at the top vs. its
        # maximum during the early downswing. The gain exists because the pelvis
        # accelerates open faster than the torso follows.
        _sep_win = np.abs(separation_full[transition_frame:contact_frame + 1])
        sep_at_top = float(abs(separation_full[transition_frame]))
        x_factor_stretch = float(max(0.0, (np.max(_sep_win) if len(_sep_win) else 0.0) - sep_at_top))

        # Saturation guard. OpenSim's lumbar_rotation coordinate clips at its joint
        # limit, and thorax-vs-pelvis rotation beyond ~70 deg is not anatomically
        # reachable — both Emilio trials pin at exactly 90.0 deg, which is the solver
        # against the stop rather than the athlete's real coil. Any separation number
        # taken from a clipped signal is meaningless, so report 0 and flag it rather
        # than publish a figure that looks like a measurement.
        # Detect actual clipping rather than large magnitude. A clipped coordinate
        # sits pinned at one value for several consecutive frames; a real rotation
        # passes through its peak. Testing magnitude alone wrongly condemned honest
        # marker data, whose follow-through separation is legitimately large.
        # Only the model coordinate can clip — markers have no joint stop.
        # Tested on the RAW coordinate, not the filtered one: the low-pass rounds the
        # clipped plateau into a smooth peak, so the filtered signal no longer shows
        # the repeated values that identify a clip. Emilio_1_10 sits at exactly 90.0
        # for 29 raw frames and 1_16 for 18, while 1_7 and 1_8 reach their peaks for
        # 2 and 1 frames — real rotations passing through a maximum.
        _sep_saturated = False
        if separation_source == 'model_lumbar_rotation' and 'lumbar_rotation' in data.columns:
            _raw = np.abs(data['lumbar_rotation'].values)
            if len(_raw):
                _pk = float(np.max(_raw))
                _at_pk = int(np.sum(np.abs(_raw - _pk) < 0.05))
                _sep_saturated = bool(_pk >= 70.0 and _at_pk >= max(3, int(round(CLIP_MIN_S * fs))))
        if _sep_saturated:
            x_factor_stretch = 0.0

        # ── Torso → lead arm sequence gap (Kwon et al. 2013) ─────────────────────
        # sequence_timing_ms already reports pelvis→torso; this is the next link.
        # Both use the same sub-frame peaks, so the two gaps sum to pelvis→arm.
        torso_arm_gap_ms = (float((peak_arm_frac - peak_shoulder_frac) * dt * 1000.0)
                            if seq_arm is not None and not from_markers else 0.0)

        # ── Pelvis rotation at contact (Welch 1995; Fortenbaugh 2011) ────────────
        # The ABSOLUTE pelvis orientation at contact, which is what the literature's
        # 40-75° range refers to and what the OpenCap pelvis_rotation curve plots.
        # Previously this returned the change from swing start, a different quantity
        # that read ~26° where the true angle was ~54°.
        #
        # Caveat: absolute angle is expressed in the capture's ground frame, so it
        # shifts if the athlete is set up at a different orientation to the cameras.
        # Comparable within a session; compare across sessions with care.
        pelvis_rot_at_contact = float(abs(pelvis_angle[contact_frame]) * 180.0 / np.pi)

        # Total rotation swept from the top of the backswing through to contact.
        # Setup-orientation invariant, so this is the safer number for comparing
        # one athlete's swings against another's.
        pelvis_rot_excursion = float(
            abs(pelvis_angle[contact_frame] - pelvis_angle[transition_frame]) * 180.0 / np.pi
        )

        # ── Pelvis deceleration rate after peak (Putnam 1993) ────────────────────
        # Steepest negative slope of pelvis omega in the 200 ms after its peak. The
        # proximal segment braking is the mechanism that drives the distal segment;
        # a pelvis that decelerates slowly is leaking energy rather than passing it.
        _decel_hi = min(len(pelvis_om3d), peak_hip_frame + int(0.20 * fs) + 1)
        if _decel_hi - peak_hip_frame >= 3:
            _decel_seg = pelvis_om3d[peak_hip_frame:_decel_hi]
            _decel_slope = np.gradient(_decel_seg, dt)          # rad/s²
            pelvis_decel_rate = float(abs(np.min(_decel_slope)) * 180.0 / np.pi)
        else:
            pelvis_decel_rate = 0.0

        # ── Time to peak pelvis angular velocity ─────────────────────────────────
        # From swing start. The plant-relative form the literature reports is added
        # later in comprehensive_diagnosis(), where the plant frame is known.
        time_to_peak_pelvis_ms = float((peak_hip_frac - swing_start) * dt * 1000.0)

        # Plausibility checks look at the swing itself: swing start to 0.15 s after
        # contact. Tracking often falls apart in the follow-through (the lead arm
        # wraps behind the body), and that must not void measures taken before
        # contact. Wild signal during the swing is still caught.
        _chk_end = min(len(data), contact_frame + int(round(0.15 * fs)) + 1)
        if separation_source == 'trc_markers' and _chk_end > swing_start:
            _sep_raw_peak = float(np.max(np.abs(separation_full[swing_start:_chk_end])))
        # Surge check over the same swing window, ending at contact + 150 ms. It
        # used to run to the pelvis peak + 200 ms and fired on 70 of 132 real
        # trials, mostly on follow-through bursts (Aiden 1009_6: a burst 183 ms
        # after contact voided a clean 977 deg/s torso peak).
        _win_lo = max(swing_start, peak_hip_frame - _search_half)
        _win_hi = min(len(pelvis_om3d), _chk_end)
        pelvis_signal_unstable = bool(_surges(pelvis_om3d, _win_lo, _win_hi))
        torso_signal_unstable = bool(_surges(torso_om3d, _win_lo, _win_hi))
        # The sequence is judged on the signals it was read from.
        torso_arm_burst_gap_ms = None
        sequence_signal_unstable = [name for name, sig in (('hips', seq_pelvis), ('torso', seq_torso))
                                    if _surges(sig, _win_lo, _win_hi)]
        if (from_markers and seq_arm is not None and hand_frame is not None
                and arm_hi - arm_lo >= 3 and not torso_peak_at_edge
                and 'torso' not in sequence_signal_unstable):
            torso_arm_burst_gap_ms = float((peak_arm_frac - peak_shoulder_frac) * dt * 1000.0)
        return {
            'peak_hip_torque_Nm': float(peak_hip_torque),
            'peak_shoulder_torque_Nm': float(peak_shoulder_torque),
            'peak_hip_power_W': float(peak_hip_power),
            'peak_shoulder_power_W': float(peak_shoulder_power),
            'hip_inertia_kg_m2': float(hip_inertia),
            'shoulder_inertia_kg_m2': float(shoulder_inertia),
            'inertia_ratio': float(inertia_ratio),
            'hip_power_per_kg': float(hip_power_per_kg),
            'shoulder_power_per_kg': float(shoulder_power_per_kg),
            'max_separation_deg': float(max_separation),
            'sequence_timing_ms': float(sequence_timing_ms),
            'proper_sequence': proper_sequence,
            'sequence_indeterminate': sequence_indeterminate,
            'peak_arm_omega_rad_s': float(peak_arm_w_val),
            'peak_elb_omega_rad_s': float(peak_elb_w_val),
            'peak_shoulder_omega_rad_s': float(peak_shoulder_w),
            'peak_pelvis_omega_rad_s': float(peak_pelvis_w),
            'peak_pelvis_omega_3d_deg_s': peak_pelvis_omega_3d * 180.0 / np.pi,
            'peak_torso_omega_3d_deg_s': peak_torso_omega_3d * 180.0 / np.pi,
            'pelvis_omega': pelvis_omega,
            'pelvis_angle': pelvis_angle,
            'shoulder_angle': shoulder_angle,
            'transition_frame': int(transition_frame),
            'swing_start_frame': swing_start,
            # For the Torso Coil at Plant and Peak Torso Speed dimensions, which
            # need the plant frame from stride analysis.
            'separation_series_deg': np.asarray(separation_full, dtype=float),
            'torso_omega_abs_deg_s': np.asarray(torso_om3d, dtype=float) * 180.0 / np.pi,
            'pelvis_omega_abs_deg_s': np.asarray(pelvis_om3d, dtype=float) * 180.0 / np.pi,
            'sample_rate_hz': float(fs),
            # Absolute segment angular-velocity series, exported so the kinematic
            # sequence chart is drawn from the same signals the sequence metric is
            # computed from. A separate proxy for the chart drifts out of agreement
            # with the metric — it previously rendered the sequence reversed.
            'segment_omega': {
                'Pelvis': seq_pelvis if from_markers else pelvis_om3d,
                'Torso': seq_torso,
                # Absolute = parent + relative, matching the thorax convention above.
                'Lead Arm': (seq_arm if from_markers and seq_arm is not None
                             else np.abs(thorax_abs_omega + arm_omega)),
                'Hands/Bat': np.abs(thorax_abs_omega + arm_omega + elb_omega),
            },
            # Peak frames as the sequence METRIC found them — sub-frame interpolated
            # and bounded to ±200ms of the pelvis peak. The chart must mark these
            # exact frames, or it will contradict the Sequence Quality it sits next to.
            'segment_peak_frames': {
                'Pelvis': seq_hip_frac,
                'Torso': peak_shoulder_frac,
                'Lead Arm': peak_arm_frac,
            },
            'pelvis_ke_J': float(pelvis_ke),
            'torso_ke_J': float(torso_ke),
            'arm_ke_J': float(arm_ke),
            'forearm_ke_J': float(forearm_ke),
            'bat_ke_J': float(bat_ke),
            'total_energy_transfer_J': float(total_energy_transfer),
            'torso_to_arm_transfer_ratio': float(torso_to_arm_ratio),
            'pelvis_to_torso_transfer_ratio': float(pelvis_to_torso_ratio),
            'torso_to_pelvis_rot_ratio': float(torso_to_pelvis_rot_ratio),
            'energy_transfer_proxy_pct': float(energy_transfer_proxy),
            # Blast Motion-aligned metrics
            'time_to_contact_s': time_to_contact_s,
            'rotational_acceleration_deg_s2': peak_rotational_accel,
            'pelvis_torso_contribution_pct': pelvis_torso_contribution,
            # Pelvis / lower-half metrics
            'x_factor_stretch_deg': x_factor_stretch,
            'separation_signal_saturated': _sep_saturated,
            'separation_source': separation_source,
            'separation_raw_peak_deg': _sep_raw_peak,
            # Single-frame arm IK jumps inside the swing window (see metric_evidence).
            'pelvis_signal_unstable': pelvis_signal_unstable,
            'torso_signal_unstable': torso_signal_unstable,
            'torso_peak_at_edge': torso_peak_at_edge,
            'sequence_source': sequence_source,
            'sequence_tolerance_ms': float(_tol_ms),
            'sequence_lead_ms': video_lead_ms,
            'sequence_signal_unstable': sequence_signal_unstable,
            'ik_branch_jumps': (detect_ik_branch_jumps(data, swing_start, end_frame=_chk_end)
                                if _HAS_EVIDENCE else {}),
            'lead_arm_side': lead_arm_side,
            'torso_arm_sequence_gap_ms': torso_arm_gap_ms,
            'torso_arm_burst_gap_ms': torso_arm_burst_gap_ms,
            'pelvis_rotation_at_contact_deg': pelvis_rot_at_contact,
            'pelvis_rotation_excursion_deg': pelvis_rot_excursion,
            'contact_detection_method': contact_method,
            'pelvis_decel_rate_deg_s2': pelvis_decel_rate,
            'time_to_peak_pelvis_ms': time_to_peak_pelvis_ms,
            # Exported so comprehensive_diagnosis() can express the peak relative to
            # the plant frame, which is not known until stride analysis has run.
            # The landmark; hip_peak_frame is when the (video-corrected) hips turn fastest.
            'peak_pelvis_frame': float(event_hip_frac),
            'hip_peak_frame': float(peak_hip_frac),
            'event_pelvis_omega': ev_omega,
            'event_pelvis_angle': ev_angle,
            'contact_frame': int(contact_frame),
            'contact_before_swing_start': contact_before_swing_start,
        }
        
    @staticmethod
    def _trc_index_at(trc_data: pd.DataFrame, t: float) -> int:
        """TRC row closest to time t (s). The .trc and .mot can run at different
        rates or start a sample apart, so frame numbers are never shared."""
        tt = trc_data['Time'].values.astype(float)
        return int(np.clip(np.argmin(np.abs(tt - t)), 0, len(tt) - 1))

    @staticmethod
    def _mot_frame_at(mot_time: np.ndarray, t: float) -> int:
        mt = np.asarray(mot_time, dtype=float)
        return int(np.clip(np.argmin(np.abs(mt - t)), 0, len(mt) - 1))

    def _stride_from_markers(self, trc_data: pd.DataFrame, data: pd.DataFrame,
                             rotation: Dict) -> Optional[Dict]:
        """Stride length from foot markers: the horizontal distance between the two
        ankles at contact — the standard foot-to-foot definition.

        Measured as a snapshot at contact rather than as lead-foot displacement,
        because these captures frequently begin with the athlete already in his
        strided stance (tee and drill work), which makes any displacement-based
        measure read ~0 for a stance that is in fact wide open. A snapshot is
        indifferent to when recording started.

        Returns None if markers are missing.
        """
        if trc_data is None or rotation is None or 'pelvis_omega' not in rotation:
            return None
        try:
            cols = trc_data.columns
            if 'Neck_X' not in cols or 'LAnkle_X' not in cols or 'RAnkle_X' not in cols:
                return None
            # Identify the vertical axis empirically (lab frames vary): it's the one
            # where the neck sits far above the ankle.
            vert = max('XYZ', key=lambda a: float(np.mean(trc_data['Neck_' + a].values)
                                                  - np.mean(trc_data['LAnkle_' + a].values)))
            horiz = [a for a in 'XYZ' if a != vert]

            # Contact: the hand-anchored contact frame when the rotation step found
            # one, else peak pelvis angular velocity. Mapped into the .trc by time.
            mot_frame = int(rotation.get('contact_frame',
                                         int(np.argmax(np.abs(rotation.get('event_pelvis_omega', rotation['pelvis_omega']))))))
            mot_frame = min(mot_frame, len(data) - 1)
            contact = self._trc_index_at(trc_data, float(data['time'].values[mot_frame]))

            def ankle(side):
                return np.array([float(trc_data[f'{side}Ankle_{a}'].values[contact]) for a in horiz])

            sep = float(np.linalg.norm(ankle('L') - ankle('R')))
            ratio = sep / self.body_height_m
            # Feet closer together than this at contact means the markers or the
            # contact frame are wrong — a hitter is never fully closed at contact.
            if ratio < STRIDE_MIN_RATIO:
                return {'stride_detected': False, 'stride_source': 'markers',
                        'stride_reason': 'foot separation at contact is implausibly small',
                        'stride_length_m': sep, 'stride_ratio': ratio}
            # The lead foot is the one further from the pelvis along the stride axis;
            # reported for context (lead-leg block uses its own detection).
            return {'stride_detected': True, 'stride_source': 'markers',
                    'stride_length_m': sep, 'stride_ratio': ratio,
                    'contact_frame': contact}
        except Exception:
            return None

    def _lead_foot_touchdown(self, trc_data: Optional[pd.DataFrame], peak_frame: int,
                             fs: float, mot_time: Optional[np.ndarray] = None) -> Optional[int]:
        """Frame the lead foot lands: the first frame after the lead ankle's highest
        point in the second before peak pelvis speed at which the ankle is back
        within 2 cm of its standing height. None when there are no ankle markers or
        the foot never lifts at least 4 cm (no-stride or toe-tap swings), where the
        rotation-based onset is the better estimate.
        """
        try:
            cols = trc_data.columns if trc_data is not None else ()
            if 'Neck_X' not in cols or 'LAnkle_X' not in cols or 'RAnkle_X' not in cols:
                return None
            vert = max('XYZ', key=lambda a: float(np.mean(trc_data['Neck_' + a].values)
                                                  - np.mean(trc_data['LAnkle_' + a].values)))
            # peak_frame and fs describe the .mot; the search runs on .trc rows.
            if mot_time is not None:
                peak_frame = self._trc_index_at(trc_data, float(np.asarray(mot_time)[min(peak_frame, len(mot_time) - 1)]))
                tt = trc_data['Time'].values.astype(float)
                fs = 1.0 / float(np.mean(np.diff(tt))) if len(tt) > 1 else fs
            n = min(len(trc_data), peak_frame + 1)
            start = max(0, n - int(round(1.0 * fs)))
            if n - start < 5:
                return None
            height = {s: trc_data[f'{s}Ankle_{vert}'].values.astype(float) for s in 'LR'}
            if self.handedness == 'right':
                lead = 'L'
            elif self.handedness == 'left':
                lead = 'R'
            else:
                lead = max('LR', key=lambda s: np.ptp(height[s][start:n]))
            h = height[lead]
            floor = float(np.percentile(h, 10))
            apex = start + int(np.argmax(h[start:n]))
            if h[apex] - floor < 0.04:
                return None
            for i in range(apex, n):
                if h[i] - floor <= 0.02:
                    if mot_time is not None:   # back to a .mot frame
                        return self._mot_frame_at(mot_time, float(trc_data['Time'].values[i]))
                    return i
            return None
        except Exception:
            return None

    def calculate_stride_refined(self, data: pd.DataFrame, rotation: Dict = None,
                                 trc_data: pd.DataFrame = None) -> Dict:
        if 'pelvis_tx' not in data.columns or 'pelvis_ty' not in data.columns:
            return None
            
        # Optional: apply low-pass filter to positions if scipy is available
        dt = data['time'].diff().mean()
        fs = 1.0 / dt if dt > 0 else 60.0
        
        pelvis_x = data['pelvis_tx'].values
        pelvis_y = data['pelvis_ty'].values
        
        if HAS_SCIPY:
            pelvis_x = butter_lowpass_filter(pelvis_x, 15.0, fs)
            pelvis_y = butter_lowpass_filter(pelvis_y, 15.0, fs)
        
        # Event Detection: finding plant frame robustly
        # BUG 2 FIX: The .mot file covers the full at-bat (5+ seconds). The actual swing
        # is only the last ~0.5s. We find the swing onset by working BACKWARD from the
        # peak pelvis omega — the plant frame is the last frame before peak where omega
        # drops below a low threshold (50 deg/s), i.e. the last quiet moment before the swing.
        if rotation and 'pelvis_omega' in rotation:
            pelvis_omega = rotation.get('event_pelvis_omega', rotation['pelvis_omega'])
            pelvis_omega_abs_deg = np.abs(pelvis_omega) * 180.0 / np.pi

            peak_frame = int(np.argmax(pelvis_omega_abs_deg))
            peak_sign = np.sign(pelvis_omega[peak_frame])
            plant_frame = 0
            for i in range(peak_frame - 1, -1, -1):
                if np.sign(pelvis_omega[i]) != peak_sign and pelvis_omega_abs_deg[i] > 20.0:
                    plant_frame = i
                    break
            if plant_frame == 0:
                quiet_thresh = pelvis_omega_abs_deg[peak_frame] * 0.15
                for i in range(peak_frame, -1, -1):
                    if pelvis_omega_abs_deg[i] < quiet_thresh:
                        plant_frame = i
                        break
            plant_method = "sign_reversal_onset"
            # The onset above is when the pelvis starts turning, which on a
            # leg-kick swing comes while the lead foot is still in the air. When
            # the ankle markers can see the foot come down, use that instead.
            touchdown = self._lead_foot_touchdown(trc_data, peak_frame, fs,
                                                  mot_time=data['time'].values)
            if touchdown is not None:
                plant_frame, plant_method = touchdown, "lead_ankle_touchdown"
        else:
            plant_frame = len(data) // 2
            plant_method = "fallback_midframe"

        # ── Stride length ──────────────────────────────────────────────────
        # Stride length is the LEAD FOOT's travel to plant, so foot markers are
        # the only correct source. Without them we can still report how far the
        # pelvis travelled, but that is a different, much smaller quantity — it
        # is NOT benchmarked against stride-length research, because scoring it
        # as if it were a stride told every athlete their stride was "off target"
        # when the system simply could not see it.
        marker = self._stride_from_markers(trc_data, data, rotation)

        if marker and marker.get('stride_detected'):
            stride_length = marker['stride_length_m']
            stride_ratio = marker['stride_ratio']
            stride_detected, stride_source = True, 'markers'
            stride_reason = None
        else:
            # Pelvis travel in the HORIZONTAL plane (tx/tz) — never the vertical
            # axis — measured from a quiet stance reference near swing onset
            # rather than frame 0, since these trials span a whole at-bat.
            pelvis_z = data['pelvis_tz'].values if 'pelvis_tz' in data.columns else np.zeros(len(pelvis_x))
            if HAS_SCIPY:
                pelvis_z = butter_lowpass_filter(pelvis_z, 15.0, fs)
            ref = max(0, plant_frame - int(0.25 / dt)) if dt > 0 else 0
            start_pos = np.array([np.median(pelvis_x[ref:plant_frame + 1]),
                                  np.median(pelvis_z[ref:plant_frame + 1])])
            plant_pos = np.array([pelvis_x[plant_frame], pelvis_z[plant_frame]])
            stride_length = float(np.linalg.norm(plant_pos - start_pos))
            stride_ratio = stride_length / self.body_height_m
            stride_detected, stride_source = False, ('markers' if marker else 'pelvis_fallback')
            stride_reason = (marker or {}).get(
                'stride_reason',
                'no marker data — stride length needs foot markers (.trc)')

        # Only meaningful when a real stride was measured.
        optimal_stride_ratio = 0.48     # skilled-hitter mean, Escamilla et al. 2009
        stride_efficiency_pct = (stride_ratio / optimal_stride_ratio) * 100.0 if stride_detected else 0.0

        return {
            'stride_length_m': float(stride_length),
            'stride_length_ft': float(stride_length * 3.28084),
            'stride_ratio': float(stride_ratio),
            'stride_efficiency_pct': float(stride_efficiency_pct),
            'stride_detected': bool(stride_detected),
            'stride_source': stride_source,
            'stride_reason': stride_reason,
            'lead_side': (marker or {}).get('lead_side'),
            'plant_frame': int(plant_frame),
            'plant_time': float(data['time'].iloc[plant_frame]),
            'plant_method': plant_method
        }
        
    def estimate_hand_speed(self, rotation: Dict, trc_metrics: Dict = None) -> Dict:
        """Estimate peak hand/wrist speed in mph.

        Priority:
          1. Direct wrist marker velocity from TRC data (most accurate).
          2. Reconstructed from distal segment angular velocities × lever arm
             (forearm + hand ≈ 14.6% + 5.8% of height from de Leva 1996).
        """
        # ── Method 1: TRC wrist markers ─────────────────────────────────────
        if trc_metrics and trc_metrics.get('max_hand_speed_mps', 0) > 0:
            hand_speed_mps = float(trc_metrics['max_hand_speed_mps'])
            source = 'trc_marker'
        else:
            # ── Method 2: Angular velocity × lever arm ───────────────────────
            # Forearm length ≈ 14.6% of height; hand ≈ 5.8% → total ≈ 20.4%
            lever_arm_m = self.body_height_m * 0.204

            peak_arm_w   = rotation.get('peak_arm_omega_rad_s', 0.0) if rotation else 0.0
            peak_elb_w   = rotation.get('peak_elb_omega_rad_s', 0.0) if rotation else 0.0

            if peak_arm_w > 0 or peak_elb_w > 0:
                hand_speed_mps = (peak_arm_w + peak_elb_w) * lever_arm_m
            else:
                # Final fallback: derive from shoulder omega × full arm span
                peak_shoulder_w = rotation.get('peak_shoulder_omega_rad_s', 0.0) if rotation else 0.0
                full_arm = self.body_height_m * 0.366  # upper arm + forearm + hand
                hand_speed_mps = peak_shoulder_w * full_arm

            source = 'angular_velocity'

        hand_speed_mph = hand_speed_mps * 2.23694

        return {
            'estimated_hand_speed_mph': float(hand_speed_mph),
            'estimated_hand_speed_mps': float(hand_speed_mps),
            'source': source,
        }
        
    def calculate_lower_body_kinematics(self, data: pd.DataFrame) -> Dict:
        """Extract bilateral hip/knee/ankle kinematics and lower-body Newton-Euler kinetics."""
        dt = data['time'].diff().mean()
        fs = 1.0 / dt if dt > 0 else 60.0

        def _filt(arr):
            if HAS_SCIPY:
                return butter_lowpass_filter(arr, 15.0, fs)
            return smooth_data(arr, 11)

        def _diff2(arr):
            if HAS_SCIPY:
                w = max(11, int(0.10 * fs) | 1)
                return savgol_smooth_and_diff(arr, window=w, polyorder=3, deriv=2, dt=dt)
            v = np.gradient(smooth_data(arr, 11), dt)
            return np.gradient(v, dt)

        result = {}
        # ── Bilateral joint angles ──────────────────────────────────────────
        for side in ('r', 'l'):
            for joint, col in [('hip_flex', f'hip_flexion_{side}'),
                                ('hip_add',  f'hip_adduction_{side}'),
                                ('hip_rot',  f'hip_rotation_{side}'),
                                ('knee',     f'knee_angle_{side}'),
                                ('ankle',    f'ankle_angle_{side}')]:
                if col in data.columns:
                    arr = _filt(data[col].values)
                    result[f'{joint}_{side}'] = arr
                    result[f'peak_{joint}_{side}_deg'] = float(np.max(np.abs(arr)))

        # ── Asymmetry ───────────────────────────────────────────────────────
        for joint in ('hip_flex', 'knee'):
            r = result.get(f'peak_{joint}_r_deg', 0.0)
            l = result.get(f'peak_{joint}_l_deg', 0.0)
            result[f'{joint}_asymmetry_deg'] = float(abs(r - l))

        # ── Lower-body Newton-Euler kinetics (τ = I·α, P = τ·ω) ────────────
        # Segment inertias: thigh and shank from SEGMENT_PARAMS
        thigh_I = self.segments['thigh']['I']
        shank_I = self.segments['shank']['I']

        for side in ('r', 'l'):
            for seg, I_val, col_key in [('knee', thigh_I, f'knee_{side}'),
                                         ('ankle', shank_I, f'ankle_{side}')]:
                arr = result.get(col_key)
                if arr is None:
                    continue
                angle_rad = np.deg2rad(arr)
                alpha = _diff2(angle_rad)
                omega = np.gradient(angle_rad, dt)
                torque = I_val * alpha
                power  = torque * omega
                result[f'peak_{seg}_torque_{side}_Nm'] = float(np.max(np.abs(torque)))
                result[f'peak_{seg}_power_{side}_W']   = float(np.max(np.abs(power)))

        # ── Lead-hip internal-rotation torque (Ae et al. 2017) ─────────
        # The lead hip is what actually drives pelvis rotation, so its IR torque is
        # the kinetic counterpart to peak pelvis angular velocity: same event, one
        # measured as cause and one as effect. A hitter can show respectable pelvis
        # speed off a passive fall rather than an active drive, and only the torque
        # separates those.
        #
        # Lead leg follows handedness: a right-handed hitter strides onto the left
        # leg. Where handedness is unknown we leave this at 0 rather than guess —
        # picking the wrong leg reports the trail hip, which is a different action.
        lead_hip_side = {'right': 'l', 'left': 'r'}.get(self.handedness)
        if lead_hip_side is not None:
            hip_rot = result.get(f'hip_rot_{lead_hip_side}')
            if hip_rot is not None:
                hip_rot_alpha = _diff2(np.deg2rad(hip_rot))
                result['peak_lead_hip_ir_torque_Nm'] = float(
                    np.max(np.abs(thigh_I * hip_rot_alpha))
                )

        # ── Bilateral arm kinematics ────────────────────────────────────────
        for col, key in [('arm_flex_l', 'arm_flex_l'), ('elbow_flex_l', 'elbow_flex_l'),
                          ('pro_sup_r', 'prosup_r'), ('pro_sup_l', 'prosup_l')]:
            if col in data.columns:
                arr = _filt(data[col].values)
                result[f'peak_{key}_deg'] = float(np.max(np.abs(arr)))

        # Arm flex asymmetry (right already computed in rotational torques)
        r_flex = float(np.max(np.abs(_filt(data['arm_flex_r'].values)))) if 'arm_flex_r' in data.columns else 0.0
        l_flex = result.get('peak_arm_flex_l_deg', 0.0)
        result['arm_flex_asymmetry_deg'] = float(abs(r_flex - l_flex))

        return result

    def _stance_axes(self, trc_data: Optional[pd.DataFrame], data: pd.DataFrame,
                     plant_frame: Optional[int], rotation: Optional[Dict]) -> Optional[Dict]:
        """Horizontal unit vectors (ground X, Z) along the stance line, trail ->
        lead ankle, and perpendicular to it (toward / away from the plate).

        OpenCap's ground frame is set by the cameras, not the batter's box: on the
        real captures ground Z runs along the stance line, so pelvis_tz is the
        stride toward the pitcher, not sideways motion. The stance line is taken
        from the ankle markers at foot plant (contact if no plant); without
        markers, from the pelvis's medio-lateral axis before the swing.
        """
        mt = data['time'].values.astype(float) if 'time' in data.columns else None
        rot = rotation or {}
        u, source = None, None
        if trc_data is not None and mt is not None and len(mt):
            lead, trail = (('L', 'R') if (self.handedness or 'right') == 'right' else ('R', 'L'))
            if all(f'{s}Ankle_{a}' in trc_data.columns for s in 'LR' for a in 'XZ'):
                for label, f in (('ankles at foot plant', plant_frame), ('ankles at contact', rot.get('contact_frame'))):
                    if f is None:
                        continue
                    i = self._trc_index_at(trc_data, float(mt[min(max(int(f), 0), len(mt) - 1)]))
                    v = np.array([trc_data[f'{lead}Ankle_{a}'].values[i] - trc_data[f'{trail}Ankle_{a}'].values[i]
                                  for a in 'XZ'], dtype=float)
                    if np.all(np.isfinite(v)) and np.linalg.norm(v) > 0.10:
                        u, source = v / np.linalg.norm(v), label
                        break
        if u is None and 'pelvis_rotation' in data.columns and len(data):
            ss = int(rot.get('swing_start_frame') or 0)
            th = np.deg2rad(float(np.median(data['pelvis_rotation'].values[:max(ss, 1)])))
            u, source = np.array([np.sin(th), np.cos(th)]), 'pelvis heading before the swing'
        if u is None:
            return None
        return {'stance': u, 'lateral': np.array([-u[1], u[0]]), 'source': source}

    def _swing_index_window(self, n: int, fs: float, rotation: Optional[Dict], after_s: float = 0.0):
        """[lo, hi) frames from swing start to contact (+ after_s), kept 0.1 s
        away from both ends of the clip, where the filters ring."""
        rot = rotation or {}
        edge = int(round(0.10 * fs))
        lo = max(int(rot.get('swing_start_frame') or 0), edge)
        c = rot.get('contact_frame')
        hi = (int(c) + int(round(after_s * fs)) + 1) if c is not None else n
        hi = min(hi, n - edge)
        if hi - lo < 2:
            lo, hi = edge, n - edge
        if hi - lo < 2:
            lo, hi = 0, n
        return lo, hi

    def calculate_linear_inverse_dynamics(self, data: pd.DataFrame, rotation: Optional[Dict] = None,
                                          axes: Optional[Dict] = None) -> Dict:
        """Compute pelvis segment joint reaction forces via F = m·a on all 3 translation axes.

        With stance axes, the two horizontal components are along the stance line
        ('ap' key: the stride direction) and perpendicular to it ('lat'); without,
        ground X and Z as before. Peaks are taken from swing start to 0.15 s after
        contact and never within 0.1 s of the clip's ends: on the real captures
        the peak used to land on the crop's last frame, a filter edge."""
        dt = data['time'].diff().mean()
        fs = 1.0 / dt if dt > 0 else 60.0
        required = {'pelvis_tx', 'pelvis_ty', 'pelvis_tz'}
        if not required.issubset(data.columns):
            return {}

        pelvis_mass = self.body_mass_kg * SEGMENT_PARAMS['trunk']['mass_pct']

        def _accel(col):
            raw = data[col].values
            if HAS_SCIPY:
                filt = butter_lowpass_filter(raw, 15.0, fs)
                w = max(11, int(0.10 * fs) | 1)
                return savgol_smooth_and_diff(filt, window=w, polyorder=3, deriv=2, dt=dt)
            smooth = smooth_data(raw, 11)
            return np.gradient(np.gradient(smooth, dt), dt)

        ax = _accel('pelvis_tx')
        ay = _accel('pelvis_ty')  # vertical
        az = _accel('pelvis_tz')

        if axes:
            su, la = axes['stance'], axes['lateral']
            Fx = pelvis_mass * (ax * su[0] + az * su[1])   # along the stance line (stride)
            Fz = pelvis_mass * (ax * la[0] + az * la[1])   # perpendicular: toward / away from the plate
        else:
            Fx = pelvis_mass * ax
            Fz = pelvis_mass * az
        Fy = pelvis_mass * ay
        F_res = np.sqrt(Fx**2 + Fy**2 + Fz**2)
        lo, hi = self._swing_index_window(len(F_res), fs, rotation, after_s=0.15) if rotation \
            else (0, len(F_res))
        w = slice(lo, hi)

        return {
            'pelvis_force_ap':         Fx,
            'pelvis_force_vert':       Fy,
            'pelvis_force_lat':        Fz,
            'peak_pelvis_force_ap_N':  float(np.max(np.abs(Fx[w]))),
            'peak_pelvis_force_vert_N':float(np.max(np.abs(Fy[w]))),
            'peak_pelvis_force_lat_N': float(np.max(np.abs(Fz[w]))),
            'peak_pelvis_force_resultant_N': float(np.max(F_res[w])),
            'axes_source': axes['source'] if axes else 'ground X / Z',
        }

    def calculate_weight_shift(self, data: pd.DataFrame, plant_frame: int,
                               rotation: Optional[Dict] = None, axes: Optional[Dict] = None) -> Dict:
        """Lateral balance and weight-shift metrics from pelvis_list and the pelvis
        translation.

        Lateral = horizontal and perpendicular to the stance line (axes, see
        _stance_axes), over swing start -> contact, relative to the median before
        the swing (METRIC_FORMULAS.md §9). Without axes and a swing window it
        falls back to pelvis_tz over the whole clip, which on OpenCap captures is
        the stride direction, not sideways."""
        dt = data['time'].diff().mean()
        fs = 1.0 / dt if dt > 0 else 60.0
        result = {}

        def _filt(arr):
            if HAS_SCIPY:
                return butter_lowpass_filter(arr, 15.0, fs)
            return smooth_data(arr, 11)

        # Full 6-DOF pelvis ranges
        for col, key in [('pelvis_tilt', 'pelvis_tilt_range_deg'),
                          ('pelvis_list', 'pelvis_list_range_deg')]:
            if col in data.columns:
                arr = _filt(data[col].values)
                result[key] = float(np.ptp(arr))  # peak-to-peak range

        if 'pelvis_tz' in data.columns and 'pelvis_tx' in data.columns and axes and rotation:
            tz = _filt(data['pelvis_tz'].values)
            result['pelvis_tz_range_m'] = float(np.ptp(tz))
            la = axes['lateral']
            lat = _filt(data['pelvis_tx'].values) * la[0] + tz * la[1]
            ss = int(rotation.get('swing_start_frame') or 0)
            c = int(rotation.get('contact_frame', len(lat) - 1))
            ss = min(max(ss, 0), len(lat) - 1)
            seg = lat[ss:max(ss + 1, min(c, len(lat) - 1) + 1)]
            base = float(np.median(lat[:max(ss, 1)]))
            result['lateral_sway_range_m'] = float(np.ptp(seg))
            plant_idx = min(max(int(plant_frame), 0), len(lat) - 1)
            result['lateral_sway_at_plant_m'] = float(lat[plant_idx] - base)
            result['weight_shift_timing_pct'] = float(
                int(np.argmax(np.abs(seg - base))) / max(1, len(seg) - 1) * 100.0)
            result['lateral_axis_source'] = axes['source']
        elif 'pelvis_tz' in data.columns:
            tz = _filt(data['pelvis_tz'].values)
            result['pelvis_tz_range_m'] = float(np.ptp(tz))
            result['lateral_sway_range_m'] = float(np.ptp(tz))
            plant_idx = min(plant_frame, len(tz) - 1)
            result['lateral_sway_at_plant_m'] = float(tz[plant_idx] - tz[0])
            # Timing: at what % of the swing does peak lateral shift occur?
            peak_lat_frame = int(np.argmax(np.abs(tz - tz[0])))
            result['weight_shift_timing_pct'] = float(peak_lat_frame / max(1, len(tz) - 1) * 100.0)

        return result

    # Head point: OpenCap's markers stop at the neck (its model fixes the head to the
    # trunk), so the head is placed on the trunk's long axis this far above C7, as a
    # fraction of standing height (C7 sits near 0.82 H and the ear near 0.93 H).
    HEAD_ABOVE_C7_FRAC = 0.11
    BALANCE_LOOKBACK_S = 1.0      # stance reference: this long before contact (load + stride)
    FINISH_WINDOW_S = (0.30, 0.80)  # after contact: from the end of the follow-through on
    FINISH_STEP_M = 0.15            # lead foot moving this far after contact = a catch step

    # Joint loads are only reported for a real swing. Below this pelvis speed the
    # capture is a check swing, a practice move or a mistracked turn (a competitive
    # swing turns the hips at ~500-700 deg/s), and the ground-force check alone let
    # exactly such a trial through: of 132 real trials the only one shown was a
    # practice move (Eric 1004_120fps_2, ~34 deg/s, capture unusable).
    DYNAMICS_MIN_PELVIS_DEG_S = 300.0

    def _dynamics_gate(self, capture_quality: Optional[Dict], rotation: Optional[Dict]) -> Optional[str]:
        """Reason the joint loads (bottom-up and OpenSim ID) are withheld for this
        capture whatever the ground force says, or None when they may be shown."""
        cq = capture_quality or {}
        if cq.get('usable') is False:
            why = '; '.join(cq.get('reasons') or [])
            return ('Joint loads withheld: this capture is not usable as a swing'
                    + (f' ({why})' if why else '') + ', so joint moments computed from it '
                    'would describe the wrong movement.')
        pk = float((rotation or {}).get('peak_pelvis_omega_3d_deg_s') or 0.0)
        if pk < self.DYNAMICS_MIN_PELVIS_DEG_S:
            return (f'Joint loads withheld: peak pelvis rotation was {pk:.0f}°/s, under the '
                    f'{self.DYNAMICS_MIN_PELVIS_DEG_S:.0f}°/s of a full swing, so this looks like a '
                    'check swing or practice move rather than a swing to load.')
        return None

    def _grf_plausibility(self, grf: Dict, trc_data: pd.DataFrame, kinematics: pd.DataFrame,
                          rotation: Optional[Dict]) -> Dict:
        """Check the marker-estimated ground force over the swing (swing start to
        0.15 s after contact) against the limits OpenSim ID uses."""
        try:
            from opensim_id import check_required_grf
            tt = trc_data['Time'].values.astype(float)
            mt = kinematics['time'].values.astype(float)
            t0 = mt[min(int((rotation or {}).get('swing_start_frame') or 0), len(mt) - 1)]
            c = (rotation or {}).get('contact_frame')
            t1 = (mt[min(int(c), len(mt) - 1)] + 0.15) if c is not None else mt[-1]
            w = (tt >= t0) & (tt <= t1)
            if w.sum() < 5:
                return {}
            chk = check_required_grf(np.asarray(grf['grf_total'])[w], self.body_mass_kg * 9.81)
            if chk['plausible']:
                return {'withheld': False, 'grf_check': chk}
            return {'withheld': True, 'grf_check': chk,
                    'reason': ('Joint loads withheld: the tracked motion implies an impossible ground force ('
                               + '; '.join(chk['reasons']) + '), usually from noisy trunk or arm tracking, '
                               'so the joint moments built on it are not reliable.')}
        except Exception as _e:
            print(f"[id] plausibility check failed: {type(_e).__name__}: {_e}")
            return {}

    def calculate_balance(self, trc_data: Optional[pd.DataFrame], data: pd.DataFrame,
                          rotation: Dict, stride: Dict) -> Dict:
        """Balance as coaches use the word: a quiet head, the body's centre of mass
        kept between the feet, and a finish the hitter can hold. Needs the .trc.

        head_*:   the estimated head point (C7 plus 0.11 x height up the trunk axis,
                  midHip -> C7) from the stance reference to contact. Forward is along
                  the line from the back ankle to the lead ankle at contact; drop is
                  vertical. The head moves with the upper trunk in this model, so a
                  head turn without a trunk change is not seen.
        com_*:    whole-body centre of mass (de Leva 1996 fractions, grf_estimation)
                  at contact, as a position along the back-ankle -> lead-ankle line:
                  0 % over the back ankle, 100 % over the lead ankle.
        finish_*: how far the centre of mass still travels horizontally in the
                  0.3-0.8 s after contact, and whether the lead foot steps (> 15 cm) to
                  catch the body.
        Returns {} when the markers needed are missing.
        """
        out: Dict = {}
        if trc_data is None or not rotation or 'contact_frame' not in rotation:
            return out
        cols = trc_data.columns
        need = ['Neck', 'LAnkle', 'RAnkle']
        if any(f'{m}_X' not in cols for m in need):
            return out
        try:
            from grf_estimation import compute_com
            tt = trc_data['Time'].values.astype(float)
            n = len(tt)
            vert = max('XYZ', key=lambda a: float(np.mean(trc_data['Neck_' + a].values)
                                                  - np.mean(trc_data['LAnkle_' + a].values)))
            vi = 'XYZ'.index(vert)
            hz = [i for i in range(3) if i != vi]

            def mk(name):
                c = [f'{name}_{a}' for a in 'XYZ']
                return trc_data[c].values.astype(float) if all(x in cols for x in c) else None

            fs = 1.0 / float(np.mean(np.diff(tt))) if n > 1 else 60.0

            def smooth(a):
                if HAS_SCIPY and len(a) > 15:
                    return np.column_stack([butter_lowpass_filter(a[:, k], 6.0, fs) for k in range(3)])
                return a

            mot_t = data['time'].values.astype(float)
            c_mot = min(int(rotation['contact_frame']), len(mot_t) - 1)
            t_c = float(mot_t[c_mot])
            ci = self._trc_index_at(trc_data, t_c)
            si = self._trc_index_at(trc_data, t_c - self.BALANCE_LOOKBACK_S)
            out['stance_ref_s_before_contact'] = round(float(tt[ci] - tt[si]), 3)

            # Back / lead ankles at contact
            la, ra = mk('LAnkle'), mk('RAnkle')
            if self.handedness == 'right':
                lead, back = la, ra
            elif self.handedness == 'left':
                lead, back = ra, la
            else:   # the lead foot travels further during the stride
                lead, back = (la, ra) if np.ptp(la[si:ci + 1, hz], axis=0).sum() >= np.ptp(ra[si:ci + 1, hz], axis=0).sum() else (ra, la)
            axis = (lead[ci] - back[ci])[hz]
            stance = float(np.linalg.norm(axis))
            if stance < 0.10:
                return {'reason': 'feet too close together at contact to define a stance line'}
            fwd = axis / stance

            # ── Head ────────────────────────────────────────────────────────
            c7 = mk('C7_study') if mk('C7_study') is not None else mk('Neck')
            hip = mk('midHip')
            if hip is None and mk('RHip') is not None and mk('LHip') is not None:
                hip = (mk('RHip') + mk('LHip')) / 2.0
            if c7 is not None and hip is not None:
                up = c7 - hip
                up /= np.linalg.norm(up, axis=1, keepdims=True)
                head = smooth(c7 + up * (self.HEAD_ABOVE_C7_FRAC * self.body_height_m))

                def travel(i0, i1, prefix):
                    d = head[i1] - head[i0]
                    out[f'{prefix}_forward_cm'] = round(float(np.dot(d[hz], fwd)) * 100, 1)
                    out[f'{prefix}_drop_cm'] = round(float(-d[vi]) * 100, 1)
                    out[f'{prefix}_movement_cm'] = round(float(np.linalg.norm(d)) * 100, 1)

                travel(si, ci, 'head')          # whole window, kept for context
                out['head_source'] = 'C7_study' if mk('C7_study') is not None else 'Neck'
                # Split at foot plant: the load and stride, then the turn.
                plant = (stride or {}).get('plant_frame')
                if plant is not None:
                    pi = self._trc_index_at(trc_data, float(mot_t[min(int(plant), len(mot_t) - 1)]))
                    if si < pi < ci:
                        travel(si, pi, 'head_load')
                        travel(pi, ci, 'head_swing')
                        out['plant_s_before_contact'] = round(float(tt[ci] - tt[pi]), 3)
                    else:
                        out['head_split_reason'] = 'foot plant is not between the stance reference and contact'
                else:
                    out['head_split_reason'] = 'foot plant was not detected'

            # ── Centre of mass between the feet at contact ─────────────────
            trc_c = trc_data
            if 'midHip_X' not in cols and hip is not None:
                trc_c = pd.concat([trc_data, pd.DataFrame({f'midHip_{a}': hip[:, k] for k, a in enumerate('XYZ')},
                                                          index=trc_data.index)], axis=1)
            com = smooth(compute_com(trc_c))
            pos = float(np.dot((com[ci] - back[ci])[hz], fwd)) / stance
            out['com_position_pct'] = round(100 * pos, 1)
            # off-line distance (toward or away from the plate), for context
            perp = (com[ci] - back[ci])[hz] - np.dot((com[ci] - back[ci])[hz], fwd) * fwd
            out['com_offline_cm'] = round(float(np.linalg.norm(perp)) * 100, 1)
            out['stance_width_cm'] = round(stance * 100, 1)

            # ── Finish ─────────────────────────────────────────────────────
            a = self._trc_index_at(trc_data, t_c + self.FINISH_WINDOW_S[0])
            b = self._trc_index_at(trc_data, t_c + self.FINISH_WINDOW_S[1])
            if tt[b] - tt[a] >= 0.25:
                drift = float(np.linalg.norm((com[b] - com[a])[hz]))
                out['finish_drift_cm'] = round(drift * 100, 1)
                out['finish_window_s'] = round(float(tt[b] - tt[a]), 2)
                # Feet: smoothed, and averaged over 0.1 s at each end, so marker
                # jitter on monocular captures does not read as a step.
                k = max(1, int(round(0.05 * fs)))
                def at(f, i):
                    return f[max(0, i - k):min(n, i + k + 1)].mean(axis=0)
                # Lead foot only: the back foot pivots and drags in every finish.
                ls = smooth(lead)
                step = float(np.linalg.norm((at(ls, b) - at(ls, ci))[hz]))
                out['finish_lead_step_cm'] = round(step * 100, 1)
                out['finish_stepped'] = bool(step > self.FINISH_STEP_M)
            else:
                out['finish_reason'] = 'the capture ends too soon after contact to see the finish'
        except Exception as e:  # never let balance take the report down
            print(f"[balance] failed: {type(e).__name__}: {e}")
            return {'reason': f'{type(e).__name__}: {e}'}
        return out

    @staticmethod
    def calculate_marker_sequence(trc_data: Optional[pd.DataFrame]) -> Optional[Dict]:
        """Hip-line and shoulder-line turning speed about the vertical, from markers.

        Sequence timing is read from these. It used to come from OpenSim joint
        angles (pelvis_rotation + lumbar_rotation), which
          - adds rotations about two different axes, so it is only right for an
            upright trunk, and a hitter leans;
          - depends on lumbar_rotation, which is unreliable on OpenCap output (see
            calculate_marker_separation);
          - was smoothed twice (15 Hz filter, then a 100 ms polynomial), which moved
            single peaks by up to ~20 ms on lab swings.
        On eight OpenCap swings it put the torso 35 ms ahead of the hips where the
        markers say 9 ms. Here the angle is filtered once and differentiated.

        Positive = counter-clockwise seen from above, the sign of pelvis_rotation.
        Returns None when the markers are missing; the caller falls back to angles.
        """
        if trc_data is None or len(trc_data) < 20 or not HAS_SCIPY:
            return None

        def line(*pairs):
            for left, right in pairs:
                if all(f'{m}_{a}' in trc_data.columns for m in (left, right) for a in 'XZ'):
                    return np.column_stack([trc_data[f'{left}_{a}'].values.astype(float)
                                            - trc_data[f'{right}_{a}'].values.astype(float)
                                            for a in 'XZ']), (left, right)
            return None, None

        hips, hip_names = line(('L.ASIS_study', 'r.ASIS_study'), ('l_ASIS', 'r_ASIS'),
                               ('LASI', 'RASI'), ('LHip', 'RHip'))
        shoulders, sh_names = line(('L_shoulder_study', 'r_shoulder_study'), ('l_shoulder', 'r_shoulder'),
                                   ('L_shoulder', 'R_shoulder'), ('LShoulder', 'RShoulder'))
        if hips is None or shoulders is None:
            return None
        t = trc_data['Time'].values.astype(float)
        dt = float(np.median(np.diff(t)))
        if not np.isfinite(dt) or dt <= 0:
            return None

        def turn_rate(v):
            angle = np.unwrap(-np.arctan2(v[:, 1], v[:, 0]))
            return np.gradient(butter_lowpass_filter(angle, 15.0, 1.0 / dt), dt)

        def arm_rate(side):
            """3-D turning speed of one upper arm (shoulder to elbow), rad/s."""
            S = side.upper()
            for sh, el in ((f'{S}Shoulder', f'{S}Elbow'), (f'{side}_shoulder', f'{side}_lelbow')):
                if all(f'{m}_{a}' in trc_data.columns for m in (sh, el) for a in 'XYZ'):
                    v = np.column_stack([butter_lowpass_filter(
                        trc_data[f'{el}_{a}'].values.astype(float)
                        - trc_data[f'{sh}_{a}'].values.astype(float), 15.0, 1.0 / dt) for a in 'XYZ'])
                    u = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
                    return np.linalg.norm(np.gradient(u, dt, axis=0), axis=1)
            return None

        return {'time': t, 'pelvis_omega': turn_rate(hips), 'torso_omega': turn_rate(shoulders),
                'arm_omega_l': arm_rate('l'), 'arm_omega_r': arm_rate('r'),
                'markers_used': {'hips': hip_names, 'shoulders': sh_names}}

    def comprehensive_diagnosis(self, kinematics: pd.DataFrame, filename: str, trc_data: pd.DataFrame = None, verbose: bool = False,
                                model_path: Optional[str] = None, hip_video=None) -> Dict:
        # hip_video: this swing's hip_video.measure() result; 'missing' when other swings of
        # the same upload have one and this one doesn't; None when no video was read.
        # Missing samples interpolated once, before any filter sees them.
        kinematics = fill_gaps(kinematics)
        trc_data = fill_gaps(trc_data)
        trc_metrics = self.calculate_trc_metrics(trc_data) if trc_data is not None else {'max_hand_speed_mph': 0.0, 'max_hand_speed_mps': 0.0}
        wrist_speed_mps = float(trc_metrics.get('max_hand_speed_mps', 0.0))
        rotation = self.calculate_rotational_torques_refined(
            kinematics, wrist_speed_mps=wrist_speed_mps,
            hand_speed_peak_time_s=trc_metrics.get('hand_contact_time_s', 0.0),
            marker_separation=correct_separation(self.calculate_marker_separation(trc_data),
                                                 self.calculate_marker_sequence(trc_data), hip_video),
            marker_sequence=self.calculate_marker_sequence(trc_data), hip_video=hip_video)
        stride = self.calculate_stride_refined(kinematics, rotation, trc_data=trc_data)
        hand_speed = self.estimate_hand_speed(rotation, trc_metrics)
        lower_body = self.calculate_lower_body_kinematics(kinematics)
        plant_frame = stride['plant_frame'] if stride else len(kinematics) // 2
        # "Lateral" is perpendicular to the stance line, not ground Z.
        stance_axes = self._stance_axes(trc_data, kinematics,
                                        stride['plant_frame'] if stride else None, rotation)
        linear_id  = self.calculate_linear_inverse_dynamics(kinematics, rotation, stance_axes)
        weight_shift = self.calculate_weight_shift(kinematics, plant_frame, rotation, stance_axes)

        # GRF estimation from whole-body CoM (requires TRC markers).
        # Prep pass: the CoM computation reads midHip, which some pipelines emit
        # and others don't. Where it is absent but the ASIS pair is present, build
        # it from the average — the mono pipeline in particular ships r/l hip
        # markers separately with no midHip, so without this the whole GRF chain
        # falls silently to {} on those trials.
        grf_data = {}
        if trc_data is not None:
            try:
                if 'midHip_X' not in trc_data.columns and 'RHip_X' in trc_data.columns:
                    # Build a new frame with the synthesised columns rather than
                    # three separate .assign() calls, which pandas flags as
                    # fragmenting the underlying blocks.
                    mid = pd.DataFrame({
                        f'midHip_{a}': (trc_data[f'RHip_{a}'].values +
                                        trc_data[f'LHip_{a}'].values) / 2.0
                        for a in 'XYZ'
                    }, index=trc_data.index)
                    trc_data = pd.concat([trc_data, mid], axis=1)
                from grf_estimation import estimate_grf, grf_summary, peak_vertical_force_bw
                grf_result = estimate_grf(trc_data, body_mass_kg=self.body_mass_kg)
                _filled = fill_gaps(trc_data)
                grf_data = grf_summary(grf_result, self.body_mass_kg,
                                       peak_vertical_force_bw(_filled, hand_peak_time(_filled)))
            except Exception as _e:
                # Silent failure was hiding real bugs (the trapz removal in NumPy 2
                # took this out for a full session before anyone noticed). Log so the
                # next break is visible.
                print(f"[grf] estimation failed: {type(_e).__name__}: {_e}")

        # Bottom-up inverse dynamics — GRF path through each leg. Requires both
        # the .trc (marker positions) and a working GRF result. Silent {} on
        # anything else so the rest of the analysis still runs; failure reason
        # printed for the same "no silent bugs" reason.
        id_data = {}
        joint_loads_status = {}
        dynamics_window = None
        # Athlete-specific leg segments from the scaled model when one is given,
        # otherwise the de Leva population table.
        seg_params = None
        segment_info = {'source': 'de Leva 1996 (population average)'}
        if model_path:
            try:
                from bottom_up_id import segment_params_from_osim
                seg_params = segment_params_from_osim(model_path)
            except Exception as _e:
                print(f"[id] could not read model {model_path}: {_e}")
            if seg_params:
                segment_info = {'source': 'scaled .osim',
                                'model_mass_kg': round(seg_params['total_mass_kg'], 1),
                                'entered_mass_kg': round(self.body_mass_kg, 1)}
        if trc_data is not None and grf_data:
            try:
                from bottom_up_id import bottom_up_lower_body
                # grf_summary strips the time series; re-run estimate_grf to get
                # them. Cheap enough (double diff on ~200 frames) not to cache.
                from grf_estimation import estimate_grf
                _grf = estimate_grf(trc_data, body_mass_kg=self.body_mass_kg)
                _ss = int((rotation or {}).get('swing_start_frame') or 0)
                # The window joint-load peaks are taken over, shared with OpenSim
                # ID (main._run_id): swing start - 0.1 s to + 0.5 s, the window
                # ID has always used. Bottom-up used swing start to the end of the
                # crop (~1 s after contact), so the comparison mixed windows.
                _mt = kinematics['time'].values.astype(float)
                _t_ss = float(_mt[min(_ss, len(_mt) - 1)])
                dynamics_window = (max(float(_mt[0]), _t_ss - 0.1), min(float(_mt[-1]), _t_ss + 0.5))
                # Same plausibility limits OpenSim ID uses: if the ground force the
                # tracked motion implies is impossible for a swing, the joint
                # moments built on it are noise, so they are withheld, not shown.
                joint_loads_status = self._grf_plausibility(_grf, trc_data, kinematics, rotation)
                id_data = bottom_up_lower_body(
                    trc_data, kinematics,
                    grf_ts=_grf['grf_total'],
                    grf_time=trc_data['Time'].values,
                    body_mass_kg=self.body_mass_kg,
                    body_height_m=self.body_height_m,
                    swing_start_frame=_ss,
                    seg_params=seg_params,
                    window_s=dynamics_window,
                )
            except Exception as _e:
                print(f"[id] bottom-up ID failed: {type(_e).__name__}: {_e}")
            # Withheld: drop the moments and forces, but keep the per-foot ground
            # force split, which OpenSim needs (it rebuilds the total from the
            # model and runs its own plausibility check).
            if joint_loads_status.get('withheld') and isinstance(id_data, dict):
                id_data = {k: v for k, v in id_data.items() if k == '_foot_loads'}
        
        findings = []
        recommendations = []
        efficiency_score = 100
        # Each finding is tagged with the measures it rests on, so findings built on
        # a measure the reliability checks later flag can be dropped (see
        # _gate_findings) instead of praising or faulting tracking noise.
        _finding_blocks = []

        def _mark(label, *keys):
            _finding_blocks.append((len(findings), len(recommendations), label, keys))

        if rotation:
            # === KINEMATIC SEQUENCING (Proximal-To-Distal) ===
            _mark('sequencing', 'sequence_timing_ms', 'proper_sequence')
            if not rotation['proper_sequence']:
                findings.append("Kinematic Sequence Reversal: Distal segments firing prior to proximal.")
                recommendations.append("URGENT: Initiate swing from the ground up. The gold standard sequence requires Pelvis → Torso → Arms to maximize energy transfer (Welch 1995; Escamilla 2009).")
                efficiency_score -= 25
            elif rotation['sequence_timing_ms'] < 20:
                findings.append("Poor Synchronization: Pelvis and Torso accelerating simultaneously.")
                recommendations.append("Increase temporal separation between segment rotations to maximize the stretch-shortening cycle. Elite hitters show 30-60ms pelvis-to-torso lag.")
                efficiency_score -= 15
            else:
                findings.append("Optimal Proximal-to-Distal Kinetic Chain demonstrated.")
                
            # === X-FACTOR SEPARATION ===
            _mark('hip-shoulder separation', 'max_separation_deg')
            sep = rotation['max_separation_deg']
            if sep < 30:
                findings.append(f"Restricted X-Factor Stretch ({sep:.1f}°).")
                recommendations.append("Improve core mobility. Elite hitters establish 35-55° of hip-shoulder separation to store elastic energy in the obliques and core musculature.")
                efficiency_score -= 20
            elif sep > 75:
                findings.append(f"Hyper-extended X-Factor ({sep:.1f}°).")
                recommendations.append("Control torso rotation to prevent extreme X-Factor energy leaks and potential oblique strain.")
                efficiency_score -= 10
            else:
                findings.append(f"Elite X-Factor Separation Stretch ({sep:.1f}°).")
                
            # === ROTATIONAL POWER ===
            _mark('pelvis power', 'peak_pelvis_omega_3d_deg_s', 'hip_power_per_kg', 'peak_hip_power_W')
            if rotation['hip_power_per_kg'] < 12:
                findings.append("Sub-optimal Pelvic Rotational Power.")
                recommendations.append("Engage lower-half ground reaction forces more aggressively. Driveline research shows GRF lead/rear ratio is a key predictor of velocity.")
                efficiency_score -= 15
            else:
                findings.append("Elite Lower-Half Power Generation.")
                
            # === DRIVELINE-INSPIRED: ENERGY TRANSFER ANALYSIS ===
            chain_eff = rotation.get('energy_transfer_proxy_pct', 0.0)
            torso_arm_ratio = rotation.get('torso_to_arm_transfer_ratio', 0.0)
            pelvis_torso_ratio = rotation.get('pelvis_to_torso_transfer_ratio', 0.0)
            torso_pelvis_rot = rotation.get('torso_to_pelvis_rot_ratio', 0.0)
            
            # Chain Efficiency Analysis
            _mark('energy transfer', 'energy_transfer_proxy_pct')
            if chain_eff < 15:
                findings.append(f"Low Kinetic Chain Transfer Efficiency ({chain_eff:.1f}%).")
                recommendations.append("Energy is trapped in the proximal segments (pelvis/torso) and not reaching the hands. Focus on sequential acceleration: let the pelvis decelerate as the torso fires, creating a 'whip' effect that amplifies distal segment speed.")
                efficiency_score -= 15
            elif chain_eff > 40:
                findings.append(f"Elite Distal Energy Amplification ({chain_eff:.1f}%).")
            else:
                findings.append(f"Adequate Kinetic Chain Transfer ({chain_eff:.1f}%).")
                recommendations.append("Good foundation. To push toward elite: focus on violent hip deceleration at front foot plant to 'whip' stored energy into the torso and arms.")
                
            # Torso-to-Pelvis Rotational Velocity Ratio (Driveline top feature)
            _mark('torso/pelvis speed ratio', 'torso_to_pelvis_rot_ratio')
            if torso_pelvis_rot < 0.8:
                findings.append(f"Low Torso-to-Pelvis Rotational Velocity Ratio ({torso_pelvis_rot:.2f}).")
                recommendations.append("Your torso is not rotating faster than your pelvis. In elite swings, the torso must rotationally 'catch up' and surpass the pelvis to create the proximal-to-distal velocity amplification.")
                efficiency_score -= 10
            elif torso_pelvis_rot > 1.3:
                findings.append(f"Excellent Torso-to-Pelvis Velocity Amplification ({torso_pelvis_rot:.2f}).")
            else:
                findings.append(f"Adequate Torso-to-Pelvis Ratio ({torso_pelvis_rot:.2f}).")
            
            # Total Energy (absolute output scaled by demographics)
            _mark('total chain energy', 'total_energy_transfer_J')
            total_ke = rotation.get('total_energy_transfer_J', 0.0)
            ke_per_kg = total_ke / self.body_mass_kg if self.body_mass_kg > 0 else 0.0
            if ke_per_kg > 5.0:
                findings.append(f"Elite Total Kinetic Chain Energy ({total_ke:.0f} J, {ke_per_kg:.1f} J/kg).")
            elif ke_per_kg > 2.0:
                findings.append(f"Good Total Kinetic Chain Energy ({total_ke:.0f} J, {ke_per_kg:.1f} J/kg).")
            else:
                findings.append(f"Low Total Kinetic Chain Energy ({total_ke:.0f} J, {ke_per_kg:.1f} J/kg).")
                recommendations.append("Overall rotational energy production is low. Address with explosive rotational training (med ball throws, cable rotations) and improved sequencing.")
                
        if stride:
            _mark('stride', 'stride_ratio', 'stride_efficiency_pct')
            eff = stride['stride_efficiency_pct']
            if eff < 60:
                findings.append("Restricted Stride Length / Insufficient Linear Momentum.")
                recommendations.append("Lengthen stride naturally. Building forward momentum prior to foot plant is crucial for generating ground reaction forces that translate into rotational power.")
                efficiency_score -= 15
            elif eff > 130:
                findings.append("Over-striding / Compromised Postural Stability.")
                recommendations.append("Shorten stride. Over-striding compromises the ability to brace the lead knee firmly for efficient energy transfer.")
                efficiency_score -= 10
            else:
                findings.append("Efficient Stride Mechanics & Center of Mass Control.")
                
        _measured_hands = bool(trc_metrics and trc_metrics.get('max_hand_speed_mps', 0) > 0)
        _mark('hand speed', 'max_hand_speed_mph' if _measured_hands else 'estimated_hand_speed_mph')
        hand_spd_mph = hand_speed['estimated_hand_speed_mph'] if hand_speed else 0.0
        benchmarks = SKILL_LEVEL_BENCHMARKS.get(self.skill_level, {})
        hs_lo, hs_hi = benchmarks.get('max_hand_speed_mph', (35, 55))
        if hand_spd_mph > 0:
            if hand_spd_mph < hs_lo:
                findings.append(f"Below-Average Hand Speed ({hand_spd_mph:.1f} mph; target {hs_lo}–{hs_hi} mph).")
                recommendations.append(f"Hand speed is below the {self.skill_level} benchmark. Focus on lead-leg bracing at contact and sequential deceleration of the pelvis to whip maximum energy into the hands.")
            elif hand_spd_mph >= hs_hi:
                findings.append(f"Elite Hand Speed ({hand_spd_mph:.1f} mph).")
            else:
                findings.append(f"Adequate Hand Speed ({hand_spd_mph:.1f} mph; target {hs_lo}–{hs_hi} mph).")

        # High speed / low efficiency discrepancy
        _mark('speed vs efficiency', 'max_hand_speed_mph' if _measured_hands else 'estimated_hand_speed_mph',
              'energy_transfer_proxy_pct')
        if hand_spd_mph > 0 and hand_spd_mph > hs_hi * 1.1 and efficiency_score < 75:
            findings.append("⚠️ High Hand Speed / Low Efficiency Discrepancy (Brute Force Mode).")
            recommendations.append("You are generating high hand speed with raw strength rather than mechanical efficiency. Improving kinetic chain transfer would unlock more speed with less effort and lower injury risk.")

        # === LOWER-BODY KINEMATICS ===
        _mark('lower body')
        if lower_body:
            knee_asym = lower_body.get('knee_asymmetry_deg', 0.0)
            hip_asym  = lower_body.get('hip_flex_asymmetry_deg', 0.0)
            if knee_asym > 15:
                findings.append(f"Bilateral Knee Flexion Asymmetry ({knee_asym:.1f}°).")
                recommendations.append("Significant lead/trail knee asymmetry detected. Uneven loading increases injury risk and reduces rotational stability. Address with single-leg strength work.")
                efficiency_score -= 10
            if hip_asym > 20:
                findings.append(f"Bilateral Hip Flexion Asymmetry ({hip_asym:.1f}°).")
                recommendations.append("Hip flexion asymmetry suggests uneven weight distribution at load. Focus on balanced hip hinge mechanics.")
                efficiency_score -= 8

            peak_knee_r = lower_body.get('peak_knee_r_deg', 0.0)
            if peak_knee_r < 20:
                findings.append(f"Insufficient Trail Knee Flexion ({peak_knee_r:.1f}°).")
                recommendations.append("Trail knee should flex 30-50° during load to store elastic energy. Increase hip hinge depth.")
                efficiency_score -= 10
            elif peak_knee_r > 70:
                findings.append(f"Excessive Trail Knee Flexion ({peak_knee_r:.1f}°).")
                recommendations.append("Over-flexed trail knee reduces rotational power and increases knee stress.")
                efficiency_score -= 5

        # === LINEAR INVERSE DYNAMICS (Pelvis Joint Reaction Forces) ===
        _mark('pelvis forces', 'peak_pelvis_force_resultant_N')
        if linear_id:
            F_res = linear_id.get('peak_pelvis_force_resultant_N', 0.0)
            F_lat = linear_id.get('peak_pelvis_force_lat_N', 0.0)
            F_ap  = linear_id.get('peak_pelvis_force_ap_N', 0.0)
            if F_res > 0:
                findings.append(f"Peak Pelvis Resultant Force: {F_res:.0f} N ({F_res/self.body_mass_kg:.1f} N/kg).")
            if F_lat > 0.3 * F_res:
                findings.append(f"High Lateral Pelvis Force Component ({F_lat:.0f} N, {F_lat/F_res*100:.0f}% of resultant).")
                recommendations.append("Excessive lateral pelvis force indicates energy leaking sideways rather than rotating. Improve hip-to-hip weight transfer timing.")
                efficiency_score -= 8

        # === WEIGHT SHIFT / LATERAL BALANCE ===
        _mark('lateral sway', 'lateral_sway_range_m')
        if weight_shift:
            sway = weight_shift.get('lateral_sway_range_m', 0.0)
            sway_at_plant = weight_shift.get('lateral_sway_at_plant_m', 0.0)
            shift_timing = weight_shift.get('weight_shift_timing_pct', 0.0)
            if sway > 0.12:
                findings.append(f"Excessive Lateral Sway ({sway*100:.1f} cm range).")
                recommendations.append("Lateral sway > 12 cm indicates poor rotational axis stability. Keep the pelvis centered over the rear hip during load.")
                efficiency_score -= 10
            elif sway > 0:
                findings.append(f"Controlled Lateral Sway ({sway*100:.1f} cm range).")
            if abs(sway_at_plant) > 0.06:
                findings.append(f"Pelvis laterally displaced at plant ({sway_at_plant*100:.1f} cm from its stance position).")
                recommendations.append("Pelvis should return near center by front foot plant. Excessive lateral displacement at contact reduces rotational power.")
                efficiency_score -= 5

        _mark('other')
        # === TIME TO PEAK PELVIS ANGULAR VELOCITY, RELATIVE TO FOOT PLANT ===
        # Welch et al. (1995) report this interval from front-foot plant, not from
        # swing start, and elite hitters cluster around 50–100 ms. It is computed
        # here rather than in calculate_rotational_metrics() because the plant frame
        # is not known until stride analysis has run.
        #
        # Negative means the pelvis peaked before the foot ever landed — the athlete
        # spun open early instead of rotating against a planted front side. That is a
        # real and diagnostic pattern, so the sign is preserved rather than clamped.
        time_to_peak_pelvis_from_plant_ms = 0.0
        if rotation and stride:
            _peak_pelvis_frame = rotation.get('hip_peak_frame', rotation.get('peak_pelvis_frame'))
            _plant = stride.get('plant_frame')
            _dt_kin = kinematics['time'].diff().mean()
            if (_peak_pelvis_frame is not None and _plant is not None
                    and _dt_kin and _dt_kin > 0):
                time_to_peak_pelvis_from_plant_ms = float(
                    (_peak_pelvis_frame - _plant) * _dt_kin * 1000.0
                )

        metrics = RefinedSwingMetrics(
            peak_hip_torque_Nm=rotation['peak_hip_torque_Nm'] if rotation else 0.0,
            peak_shoulder_torque_Nm=rotation['peak_shoulder_torque_Nm'] if rotation else 0.0,
            peak_hip_power_W=rotation['peak_hip_power_W'] if rotation else 0.0,
            peak_shoulder_power_W=rotation['peak_shoulder_power_W'] if rotation else 0.0,
            hip_inertia_kg_m2=rotation['hip_inertia_kg_m2'] if rotation else 0.0,
            shoulder_inertia_kg_m2=rotation['shoulder_inertia_kg_m2'] if rotation else 0.0,
            inertia_ratio=rotation['inertia_ratio'] if rotation else 0.0,
            hip_power_per_kg=rotation['hip_power_per_kg'] if rotation else 0.0,
            shoulder_power_per_kg=rotation['shoulder_power_per_kg'] if rotation else 0.0,
            max_separation_deg=rotation['max_separation_deg'] if rotation else 0.0,
            sequence_timing_ms=rotation['sequence_timing_ms'] if rotation else 0.0,
            proper_sequence=rotation['proper_sequence'] if rotation else False,
            stride_length_m=stride['stride_length_m'] if stride else 0.0,
            stride_ratio=stride['stride_ratio'] if stride else 0.0,
            stride_efficiency_pct=stride['stride_efficiency_pct'] if stride else 0.0,
            plant_frame=stride['plant_frame'] if stride else 0,
            plant_method=stride['plant_method'] if stride else "none",
            estimated_hand_speed_mph=hand_speed['estimated_hand_speed_mph'] if hand_speed else 0.0,
            swing_composite_score_v1=max(0, efficiency_score),
            # Driveline Energy Transfer Metrics
            pelvis_ke_J=rotation.get('pelvis_ke_J', 0.0) if rotation else 0.0,
            torso_ke_J=rotation.get('torso_ke_J', 0.0) if rotation else 0.0,
            arm_ke_J=rotation.get('arm_ke_J', 0.0) if rotation else 0.0,
            forearm_ke_J=rotation.get('forearm_ke_J', 0.0) if rotation else 0.0,
            total_energy_transfer_J=rotation.get('total_energy_transfer_J', 0.0) if rotation else 0.0,
            torso_to_arm_transfer_ratio=rotation.get('torso_to_arm_transfer_ratio', 0.0) if rotation else 0.0,
            pelvis_to_torso_transfer_ratio=rotation.get('pelvis_to_torso_transfer_ratio', 0.0) if rotation else 0.0,
            torso_to_pelvis_rot_ratio=rotation.get('torso_to_pelvis_rot_ratio', 0.0) if rotation else 0.0,
            energy_transfer_proxy_pct=rotation.get('energy_transfer_proxy_pct', 0.0) if rotation else 0.0,
            # Full 6-DOF pelvis
            pelvis_tilt_range_deg=weight_shift.get('pelvis_tilt_range_deg', 0.0),
            pelvis_list_range_deg=weight_shift.get('pelvis_list_range_deg', 0.0),
            pelvis_tz_range_m=weight_shift.get('pelvis_tz_range_m', 0.0),
            # Lower-body kinematics
            peak_hip_flexion_r_deg=lower_body.get('peak_hip_flex_r_deg', 0.0),
            peak_hip_flexion_l_deg=lower_body.get('peak_hip_flex_l_deg', 0.0),
            peak_knee_flexion_r_deg=lower_body.get('peak_knee_r_deg', 0.0),
            peak_knee_flexion_l_deg=lower_body.get('peak_knee_l_deg', 0.0),
            peak_ankle_dorsiflexion_r_deg=lower_body.get('peak_ankle_r_deg', 0.0),
            peak_ankle_dorsiflexion_l_deg=lower_body.get('peak_ankle_l_deg', 0.0),
            hip_flexion_asymmetry_deg=lower_body.get('hip_flex_asymmetry_deg', 0.0),
            knee_flexion_asymmetry_deg=lower_body.get('knee_asymmetry_deg', 0.0),
            # Lower-body kinetics
            peak_knee_torque_r_Nm=lower_body.get('peak_knee_torque_r_Nm', 0.0),
            peak_knee_torque_l_Nm=lower_body.get('peak_knee_torque_l_Nm', 0.0),
            peak_ankle_torque_r_Nm=lower_body.get('peak_ankle_torque_r_Nm', 0.0),
            peak_ankle_torque_l_Nm=lower_body.get('peak_ankle_torque_l_Nm', 0.0),
            peak_knee_power_r_W=lower_body.get('peak_knee_power_r_W', 0.0),
            peak_knee_power_l_W=lower_body.get('peak_knee_power_l_W', 0.0),
            # Linear inverse dynamics
            peak_pelvis_force_ap_N=linear_id.get('peak_pelvis_force_ap_N', 0.0),
            peak_pelvis_force_vert_N=linear_id.get('peak_pelvis_force_vert_N', 0.0),
            peak_pelvis_force_lat_N=linear_id.get('peak_pelvis_force_lat_N', 0.0),
            peak_pelvis_force_resultant_N=linear_id.get('peak_pelvis_force_resultant_N', 0.0),
            # Weight shift / lateral balance
            lateral_sway_range_m=weight_shift.get('lateral_sway_range_m', 0.0),
            lateral_sway_at_plant_m=weight_shift.get('lateral_sway_at_plant_m', 0.0),
            weight_shift_timing_pct=weight_shift.get('weight_shift_timing_pct', 0.0),
            # Bilateral arm kinematics
            peak_arm_flex_l_deg=lower_body.get('peak_arm_flex_l_deg', 0.0),
            peak_elbow_flex_l_deg=lower_body.get('peak_elbow_flex_l_deg', 0.0),
            arm_flex_asymmetry_deg=lower_body.get('arm_flex_asymmetry_deg', 0.0),
            peak_prosup_r_deg=lower_body.get('peak_prosup_r_deg', 0.0),
            peak_prosup_l_deg=lower_body.get('peak_prosup_l_deg', 0.0),
            # Blast Motion-aligned metrics
            time_to_contact_s=rotation.get('time_to_contact_s', 0.0) if rotation else 0.0,
            rotational_acceleration_deg_s2=rotation.get('rotational_acceleration_deg_s2', 0.0) if rotation else 0.0,
            pelvis_torso_contribution_pct=rotation.get('pelvis_torso_contribution_pct', 0.0) if rotation else 0.0,
            max_hand_speed_mph=trc_metrics.get('max_hand_speed_mph', 0.0),
            peak_pelvis_omega_3d_deg_s=rotation.get('peak_pelvis_omega_3d_deg_s', 0.0) if rotation else 0.0,
            # Pelvis / lower-half metrics
            x_factor_stretch_deg=rotation.get('x_factor_stretch_deg', 0.0) if rotation else 0.0,
            torso_arm_sequence_gap_ms=rotation.get('torso_arm_sequence_gap_ms', 0.0) if rotation else 0.0,
            torso_arm_burst_gap_ms=rotation.get('torso_arm_burst_gap_ms') if rotation else None,
            sequence_method='video' if (rotation or {}).get('sequence_source') == 'video' else '',
            pelvis_rotation_at_contact_deg=rotation.get('pelvis_rotation_at_contact_deg', 0.0) if rotation else 0.0,
            pelvis_rotation_excursion_deg=rotation.get('pelvis_rotation_excursion_deg', 0.0) if rotation else 0.0,
            contact_detection_method=rotation.get('contact_detection_method', 'none') if rotation else 'none',
            peak_lead_hip_ir_torque_Nm=lower_body.get('peak_lead_hip_ir_torque_Nm', 0.0),
            pelvis_decel_rate_deg_s2=rotation.get('pelvis_decel_rate_deg_s2', 0.0) if rotation else 0.0,
            time_to_peak_pelvis_ms=rotation.get('time_to_peak_pelvis_ms', 0.0) if rotation else 0.0,
            time_to_peak_pelvis_from_plant_ms=time_to_peak_pelvis_from_plant_ms,
            # Contact force + whole-body GRF (both require .trc; default to 0)
            peak_contact_force_N=trc_metrics.get('peak_contact_force_N', 0.0),
            contact_impulse_Ns=trc_metrics.get('contact_impulse_Ns', 0.0),
            peak_grf_vert_N=grf_data.get('peak_grf_vert_N', 0.0),
            peak_grf_vert_BW=grf_data.get('peak_grf_vert_BW', 0.0),
            peak_grf_ap_N=grf_data.get('peak_grf_ap_N', 0.0),
            peak_grf_ml_N=grf_data.get('peak_grf_ml_N', 0.0),
            # Bottom-up ID outputs. All zero when trc absent or GRF failed.
            peak_ankle_moment_id_l_Nm=id_data.get('peak_ankle_moment_id_l_Nm', 0.0),
            peak_ankle_moment_id_r_Nm=id_data.get('peak_ankle_moment_id_r_Nm', 0.0),
            peak_knee_moment_id_l_Nm=id_data.get('peak_knee_moment_id_l_Nm', 0.0),
            peak_knee_moment_id_r_Nm=id_data.get('peak_knee_moment_id_r_Nm', 0.0),
            peak_hip_moment_id_l_Nm=id_data.get('peak_hip_moment_id_l_Nm', 0.0),
            peak_hip_moment_id_r_Nm=id_data.get('peak_hip_moment_id_r_Nm', 0.0),
            peak_ankle_force_id_l_N=id_data.get('peak_ankle_force_id_l_N', 0.0),
            peak_ankle_force_id_r_N=id_data.get('peak_ankle_force_id_r_N', 0.0),
            peak_knee_force_id_l_N=id_data.get('peak_knee_force_id_l_N', 0.0),
            peak_knee_force_id_r_N=id_data.get('peak_knee_force_id_r_N', 0.0),
            peak_hip_force_id_l_N=id_data.get('peak_hip_force_id_l_N', 0.0),
            peak_hip_force_id_r_N=id_data.get('peak_hip_force_id_r_N', 0.0),
            peak_grf_vert_l_N=id_data.get('peak_grf_vert_l_N', 0.0),
            peak_grf_vert_r_N=id_data.get('peak_grf_vert_r_N', 0.0),
        )
        
        # Terminal printing if verbose
        if verbose:
            print("\n" + "="*70)
            print(f"REFINED SWING ANALYSIS: {filename}")
            print("="*70)
            
            if rotation:
                print(f"\n🔄 ROTATIONAL MECHANICS (Corrected Inertias):")
                print(f"   Hip Inertia:      {rotation['hip_inertia_kg_m2']:.4f} kg·m²")
                print(f"   Shoulder Inertia: {rotation['shoulder_inertia_kg_m2']:.4f} kg·m² ({rotation['inertia_ratio']:.1f}× hip)")
                print(f"   Peak Hip Torque:      {rotation['peak_hip_torque_Nm']:.1f} N·m")
                print(f"   Peak Shoulder Torque: {rotation['peak_shoulder_torque_Nm']:.1f} N·m")
                print(f"   Peak Hip Power:       {rotation['peak_hip_power_W']:.0f} W ({rotation['hip_power_per_kg']:.1f} W/kg)")
                print(f"   Peak Shoulder Power:  {rotation['peak_shoulder_power_W']:.0f} W ({rotation['shoulder_power_per_kg']:.1f} W/kg)")
                print(f"   Max Separation:       {rotation['max_separation_deg']:.1f}°")
                print(f"   Sequence Timing:      {rotation['sequence_timing_ms']:.0f} ms")
                print(f"   Proper Sequence:      {'YES ✅' if rotation['proper_sequence'] else 'NO ❌'}")
            
            if stride:
                print(f"\n🦵 STRIDE (Event Detection):")
                print(f"   Plant Frame: {stride['plant_frame']} at t={stride['plant_time']:.2f}s ({stride['plant_method']})")
                print(f"   Stride Length:    {stride['stride_length_ft']:.2f} ft ({stride['stride_ratio']:.2f} × height)")
                print(f"   Stride Efficiency: {stride['stride_efficiency_pct']:.0f}%")
                
            if hand_speed:
                src = hand_speed.get('source', '')
                print(f"\n🦾 EST. HAND SPEED: {hand_speed['estimated_hand_speed_mph']:.1f} mph ({src})")

            if lower_body:
                print(f"\n🦵 LOWER-BODY KINEMATICS:")
                print(f"   Hip Flex R/L:   {lower_body.get('peak_hip_flex_r_deg',0):.1f}° / {lower_body.get('peak_hip_flex_l_deg',0):.1f}°  (asym {lower_body.get('hip_flex_asymmetry_deg',0):.1f}°)")
                print(f"   Knee Flex R/L:  {lower_body.get('peak_knee_r_deg',0):.1f}° / {lower_body.get('peak_knee_l_deg',0):.1f}°  (asym {lower_body.get('knee_asymmetry_deg',0):.1f}°)")
                print(f"   Ankle R/L:      {lower_body.get('peak_ankle_r_deg',0):.1f}° / {lower_body.get('peak_ankle_l_deg',0):.1f}°")
                print(f"   Knee Torque R/L:{lower_body.get('peak_knee_torque_r_Nm',0):.1f} / {lower_body.get('peak_knee_torque_l_Nm',0):.1f} N·m")
                print(f"   Knee Power  R/L:{lower_body.get('peak_knee_power_r_W',0):.0f} / {lower_body.get('peak_knee_power_l_W',0):.0f} W")

            if linear_id:
                print(f"\n⚡ LINEAR INVERSE DYNAMICS (Pelvis F=ma):")
                print(f"   AP Force:   {linear_id.get('peak_pelvis_force_ap_N',0):.0f} N")
                print(f"   Vert Force: {linear_id.get('peak_pelvis_force_vert_N',0):.0f} N")
                print(f"   Lat Force:  {linear_id.get('peak_pelvis_force_lat_N',0):.0f} N")
                print(f"   Resultant:  {linear_id.get('peak_pelvis_force_resultant_N',0):.0f} N ({linear_id.get('peak_pelvis_force_resultant_N',0)/self.body_mass_kg:.1f} N/kg)")

            if weight_shift:
                print(f"\n⚖️  WEIGHT SHIFT / LATERAL BALANCE:")
                print(f"   Pelvis Tilt Range:  {weight_shift.get('pelvis_tilt_range_deg',0):.1f}°")
                print(f"   Pelvis List Range:  {weight_shift.get('pelvis_list_range_deg',0):.1f}°")
                print(f"   Lateral Sway:       {weight_shift.get('lateral_sway_range_m',0)*100:.1f} cm")
                print(f"   Sway at Plant:      {weight_shift.get('lateral_sway_at_plant_m',0)*100:.1f} cm")
                print(f"   Shift Timing:       {weight_shift.get('weight_shift_timing_pct',0):.0f}% of swing")

            print(f"\n" + "="*70)
            print(f"OVERALL EFFICIENCY: {max(0, efficiency_score)}/100")
            print("="*70)
            for finding in findings:
                print(f"   {finding}")

        balance = self.calculate_balance(trc_data, kinematics, rotation, stride)
        phase_report = self.build_phase_report(rotation, stride, trc_metrics, lower_body, balance=balance)

        # Score the capture itself, separately from the swing, so a check swing or
        # a mistracked trial can be held out of multi-swing averages with a reason.
        _dt = kinematics['time'].diff().mean() if 'time' in kinematics.columns else None
        capture_quality = assess_capture_quality(
            rotation, phase_report.get('dimensions', {}),
            has_markers=trc_data is not None, dt=_dt,
        )

        # Joint loads only for a usable, full swing. The ground-force check above
        # cannot tell a practice move from a swing: a slow move implies a perfectly
        # plausible ground force. main._run_id reads capture_gate and does not run
        # OpenSim ID either.
        _gate = self._dynamics_gate(capture_quality, rotation) if trc_data is not None else None
        if _gate:
            for _f in fields(metrics):
                if _f.name.startswith(('peak_ankle_moment_id', 'peak_knee_moment_id', 'peak_hip_moment_id',
                                       'peak_ankle_force_id', 'peak_knee_force_id', 'peak_hip_force_id',
                                       'peak_grf_vert_l', 'peak_grf_vert_r')):
                    setattr(metrics, _f.name, 0.0)
            joint_loads_status = {**(joint_loads_status or {}), 'withheld': True,
                                  'capture_gate': True, 'reason': _gate}

        # Evidence first: the mechanics score reads its reliability flags.
        _evidence = _metric_evidence_block(
            asdict(metrics),
            {'separation_signal_saturated': rotation.get('separation_signal_saturated') if rotation else False,
             'separation_source': rotation.get('separation_source', 'model_lumbar_rotation') if rotation else 'model_lumbar_rotation',
             'separation_raw_peak_deg': rotation.get('separation_raw_peak_deg', 0.0) if rotation else 0.0,
             'ik_branch_jumps': rotation.get('ik_branch_jumps', {}) if rotation else {},
             'pelvis_signal_unstable': bool(rotation.get('pelvis_signal_unstable')) if rotation else False,
             'torso_signal_unstable': bool(rotation.get('torso_signal_unstable')) if rotation else False,
             'torso_peak_at_edge': bool(rotation.get('torso_peak_at_edge')) if rotation else False,
             'sequence_source': (rotation or {}).get('sequence_source', 'joint_angles'),
             'sequence_signal_unstable': (rotation or {}).get('sequence_signal_unstable') or [],
             'lead_arm_side': rotation.get('lead_arm_side', 'l') if rotation else 'l',
             'sample_rate_hz': rotation.get('sample_rate_hz') if rotation else None})
        findings, recommendations = _gate_findings(findings, recommendations, _finding_blocks, _evidence)
        try:
            _mech = compute_mechanics_score(asdict(metrics), (phase_report or {}).get('dimensions', {}),
                                            _evidence, self.skill_level, SKILL_LEVEL_BENCHMARKS,
                                            DIMENSION_THRESHOLDS)
        except Exception as _e:   # never let the summary score break an analysis
            print(f'[mechanics] score failed: {type(_e).__name__}: {_e}')
            _mech = None
        if phase_report:
            try:
                _swing = compute_swing_score(phase_report.get('dimensions', {}), _evidence, _mech,
                                             self.skill_level, DIMENSION_THRESHOLDS)
                phase_report['swing_score_detail'] = _swing
                phase_report['swing_score'] = _swing['score']
                # What the score withheld as unreliable gets no stars, percentile or drill.
                gate_phase_report(phase_report, _swing,
                                  {k: w for k, w in DIMENSION_WEIGHTS.items() if k not in BALANCE_DIMS})
                # A capture that is not a usable swing (a practice move, hands before the
                # turn) is not graded at all: no score, no drills, the reason stated.
                if capture_quality and capture_quality.get('usable') is False:
                    why = '; '.join(capture_quality.get('reasons') or []) or 'the capture check failed'
                    _swing['score'] = None
                    _swing['note'] = f'Not scored: this capture is not usable as a swing ({why}).'
                    phase_report['swing_score'] = None
                    phase_report['prescriptions'] = []
                    phase_report['overall_percentile'] = None
                    if _mech:
                        _mech['score'] = None
                        _mech['note'] = _swing['note']
            except Exception as _e:
                print(f'[swing] score failed: {type(_e).__name__}: {_e}')
        return {
            # Internal handle so the API can draw the kinematic-sequence chart from
            # the same segment velocities the metrics use. Contains numpy arrays —
            # callers MUST pop it before JSON serialisation.
            "_rotation": rotation,
            "segment_params": segment_info,
            # Per-foot GRF + CoP time series for OpenSim external loads. numpy —
            # callers MUST pop it before JSON serialisation, like _rotation.
            "_foot_loads": id_data.pop('_foot_loads', None) if isinstance(id_data, dict) else None,
            "joint_loads_status": joint_loads_status,
            # (t_start, t_end) s: the frames joint loads are computed over, for
            # OpenSim ID as well as the bottom-up estimate.
            "dynamics_window_s": dynamics_window,
            "capture_quality": capture_quality,
            "metrics": asdict(metrics),
            "findings": findings,
            "recommendations": recommendations,
            "efficiency_score": max(0, efficiency_score),
            "reference_values": SKILL_LEVEL_BENCHMARKS.get(self.skill_level, SKILL_LEVEL_BENCHMARKS['high_school']),
            "phase_report": phase_report,
            "swing_score": phase_report['swing_score'],
            "lower_body": {k: v for k, v in lower_body.items() if not isinstance(v, np.ndarray)},
            "linear_inverse_dynamics": {k: v for k, v in linear_id.items() if not isinstance(v, np.ndarray)},
            "weight_shift": weight_shift,
            "grf_estimation": grf_data,
            "data_quality": _build_data_quality(trc_metrics, has_grf=bool(grf_data)),
            # Per-metric evidence tier and whether THIS capture supports it. Kept
            # separate so a good citation can never mask data that cannot carry
            # the number — see backend/metric_evidence.py.
            "metric_evidence": _evidence,
            # Mechanics score v2: research-referenced, shown beside the swing score
            # (see backend/mechanics_score.py). efficiency_score stays as v1.
            "mechanics_score": _mech,
            # Equipment / session context
            **({"instrument": self.instrument} if self.instrument else {}),
            **({"instrument_note": self.instrument_note} if self.instrument_note else {}),
        }

    def _balance_dims(self, dims: Dict, b: Dict) -> None:
        """Head Movement, Center of Mass at Contact and Finish Balance from
        calculate_balance(). Each is marked unavailable, never scored as a failure,
        when the capture cannot support it."""
        no_trc = 'Needs the .trc marker file (add it with the upload).'
        why = b.get('reason') or no_trc

        def unavailable(key, unit, desc, reason):
            dims[key] = {'label': DIMENSION_LABELS[key], 'stars': None, 'badge': 'unavailable', 'value': None,
                         'unit': unit, 'description': desc, 'available': False, 'unavailable_reason': reason}

        est = ' Estimated from the upper trunk (no head markers in the capture).'
        for key, prefix, desc in (
            ('head_movement_load', 'head_load',
             'How far the head travels during the load and stride, from stance to foot plant. Some travel '
             'comes with the stride; coaches want the head to stay over the back hip rather than drift '
             'forward with it.'),
            ('head_movement_swing', 'head_swing',
             'How far the head travels during the swing, from foot plant to contact. Coaches want a quiet '
             'head here: the body turns under it.'),
        ):
            v = b.get(f'{prefix}_movement_cm')
            if v is None:
                unavailable(key, 'cm', desc + est,
                            why if 'head_movement_cm' not in b
                            else 'Foot plant not detected, so the load and the swing cannot be separated.')
                continue
            st = self._rate_dimension(key, float(v), invert=True)
            dims[key] = {
                'label': DIMENSION_LABELS[key], 'stars': st, 'badge': self._rating_to_badge(st),
                'value': round(float(v), 1), 'unit': 'cm',
                'description': desc + est + f" Forward {b.get(prefix + '_forward_cm', 0):+.1f} cm, "
                                            f"drop {b.get(prefix + '_drop_cm', 0):+.1f} cm.",
                'detail': {k: b.get(k) for k in (f'{prefix}_forward_cm', f'{prefix}_drop_cm', 'head_source',
                                                 'head_movement_cm', 'plant_s_before_contact')},
            }

        com_desc = ('Where the body\'s centre of mass sits between the feet at contact. Coaches look for roughly '
                    'centred (40-65 % of the way to the front foot); further forward is a lunge, further back is '
                    'hanging back.')
        if 'com_position_pct' in b:
            pos = float(b['com_position_pct'])
            off = abs(pos - 52.5)
            st = self._rate_dimension('com_balance', off, invert=True)
            side = 'toward the front foot' if pos > 52.5 else 'toward the back foot'
            dims['com_balance'] = {
                'label': DIMENSION_LABELS['com_balance'], 'stars': st, 'badge': self._rating_to_badge(st),
                'value': round(off, 1), 'unit': '% off centre',
                'description': com_desc + f' This swing: {pos:.0f} % of the way to the front foot ({off:.0f} % {side} of centre).',
                'detail': {'com_position_pct': pos, 'stance_width_cm': b.get('stance_width_cm'),
                           'com_offline_cm': b.get('com_offline_cm')},
            }
        else:
            unavailable('com_balance', '% off centre', com_desc, why)

        fin_desc = ('How much the body is still moving after contact (centre of mass travel 0.3-0.8 s later), and '
                    'whether the front foot steps out to catch it. A balanced hitter can hold the finish.')
        if 'finish_drift_cm' in b:
            v = float(b['finish_drift_cm'])
            st = self._rate_dimension('finish_balance', v, invert=True)
            if b.get('finish_stepped'):
                st = min(st, 2)
            dims['finish_balance'] = {
                'label': DIMENSION_LABELS['finish_balance'], 'stars': st, 'badge': self._rating_to_badge(st),
                'value': round(v, 1), 'unit': 'cm drift',
                'description': fin_desc + (f" Front foot stepped {b.get('finish_lead_step_cm', 0):.0f} cm after contact."
                                           if b.get('finish_stepped') else ''),
                'detail': {k: b.get(k) for k in ('finish_lead_step_cm', 'finish_stepped', 'finish_window_s')},
            }
        else:
            unavailable('finish_balance', 'cm drift', fin_desc,
                        b.get('finish_reason') or why)

    def _rate_dimension(self, key: str, value: float, invert: bool = False) -> int:
        """Rate a single dimension 1-5 based on per-skill-level threshold table.
        For 'invert=True' dimensions (like direction-at-contact), lower value is better.
        Returns 1-5."""
        thresholds = DIMENSION_THRESHOLDS.get(key, {}).get(self.skill_level, [])
        if not thresholds:
            return 3  # fallback
        
        if invert:
            # Smaller is better: the first (smallest) threshold the value fits under
            # gives its rating. Walking from the largest down returned the 1-star
            # bound for every value, so these dimensions always rated 1 star.
            for threshold, stars in sorted(thresholds, key=lambda x: x[0]):
                if value <= threshold:
                    return stars
            return 1
        else:
            rating = 1
            for threshold, stars in sorted(thresholds, key=lambda x: x[0]):
                if value >= threshold:
                    rating = stars
            return rating

    def _rating_to_badge(self, stars: int) -> str:
        """Convert a 1-5 star rating to a color badge label."""
        if stars >= 5:
            return 'excellent'
        elif stars >= 3:
            return 'satisfactory'
        else:
            return 'off_target'

    def calculate_lead_leg_block(self, lower_body: Dict, rotation: Dict, stride: Dict) -> Dict:
        """Lead-leg block: how much the front knee EXTENDS (straightens) from front-foot
        plant to contact. A firm, extending lead leg posts up and redirects momentum into
        rotation; associated with bat speed (Escamilla 2009; Perrett 2024).

        The lead leg is taken from the athlete's stated handedness when known — a
        right-handed hitter strides onto the left leg, and vice versa. Only when
        handedness is unknown does it fall back to inferring the lead leg as the one
        less flexed at contact, which misfires on check swings and short captures.
        Returns {} if knee arrays are unavailable.
        """
        knee_r = lower_body.get('knee_r') if lower_body else None
        knee_l = lower_body.get('knee_l') if lower_body else None
        if knee_r is None or knee_l is None or rotation is None:
            return {}
        # Work in flexion magnitude so the result is independent of the model's sign convention.
        fr = np.abs(np.asarray(knee_r, dtype=float))
        fl = np.abs(np.asarray(knee_l, dtype=float))
        n = min(len(fr), len(fl))
        if n < 3:
            return {}

        plant = stride.get('plant_frame', n // 3) if stride else n // 3
        plant = int(min(max(plant, 0), n - 2))

        # Contact proxy = peak pelvis angular velocity (consistent with the rest of the report).
        pom = rotation.get('event_pelvis_omega', rotation.get('pelvis_omega'))
        if pom is not None and len(pom) >= n:
            contact = int(np.argmax(np.abs(np.asarray(pom[:n]))))
        else:
            contact = min(n - 1, plant + max(1, (n - plant) // 2))
        if contact <= plant:
            contact = min(n - 1, plant + max(1, (n - plant) // 2))

        # A right-handed hitter strides onto the left leg; a lefty onto the right.
        if self.handedness == 'right':
            lead, lead_source = 'l', 'handedness'
        elif self.handedness == 'left':
            lead, lead_source = 'r', 'handedness'
        else:
            # Fallback: the straighter (less flexed) leg at contact.
            lead = 'l' if fl[contact] < fr[contact] else 'r'
            lead_source = 'inferred_from_pose'
        lead_flex = fl if lead == 'l' else fr

        # Block = how much the lead knee STRAIGHTENS from its deepest flexion in the
        # plant→contact window into contact. Measuring from peak flexion (not raw plant)
        # keeps the metric robust when plant is detected slightly early (still loading)
        # and guarantees the "extension" is non-negative, as it physically should be.
        window = lead_flex[plant:contact + 1]
        peak_flex = float(np.max(window)) if len(window) else float(lead_flex[plant])
        contact_flex = float(lead_flex[contact])
        ext = max(0.0, peak_flex - contact_flex)
        return {
            'lead_leg_block_deg': round(ext, 1),
            'lead_side': lead,
            'lead_side_source': lead_source,
            'handedness': self.handedness,
            'lead_knee_peak_flex_deg': round(peak_flex, 1),
            'lead_knee_flex_at_contact_deg': round(contact_flex, 1),
        }

    def _empirical_percentile(self, key: str, value: float) -> Tuple[Optional[float], Optional[int]]:
        """Percentile of `value` against the user's own library of swings at this
        level (built by build_cohort.py). Returns (percentile, n) or (None, None)
        when no sufficiently-populated cohort exists for this level/dimension."""
        model = get_cohort_model()
        if not model:
            return (None, None)
        entry = (model.get(self.skill_level) or {}).get(key)
        if not entry:
            return (None, None)
        vals = entry.get('values') or []
        n = int(entry.get('n', len(vals)))
        if n < COHORT_MIN_N or not vals:
            return (None, None)
        import bisect
        # Rank in "goodness" space so lower-is-better dimensions rank correctly.
        invert = key in INVERT_DIMS
        g = sorted(-v for v in vals) if invert else sorted(vals)
        x = -float(value) if invert else float(value)
        lo = bisect.bisect_left(g, x)
        hi = bisect.bisect_right(g, x)
        rank = (lo + hi) / 2.0
        pct = max(1.0, min(99.0, round(rank / len(g) * 100.0, 0)))
        return (pct, n)

    def _percentile_for(self, key: str, value: float) -> Optional[float]:
        """Translate a raw dimension value into an approximate cohort percentile (1-99)
        by interpolating the value across the level's 5 star-boundary thresholds."""
        norm = PUBLISHED_NORMS.get(key, {}).get(self.skill_level)
        if norm:
            mean, sd = norm
            z = (float(value) - mean) / sd
            if key in INVERT_DIMS:
                z = -z
            pct = 50.0 * (1.0 + math.erf(z / math.sqrt(2.0)))
            return round(max(1.0, min(99.0, pct)), 0)
        thr = DIMENSION_THRESHOLDS.get(key, {}).get(self.skill_level, [])
        if not thr:
            return None
        vals = [t[0] for t in sorted(thr, key=lambda x: x[1])]  # thresholds in star order 1..5
        anchors = list(PERCENTILE_ANCHORS)
        if key in INVERT_DIMS:
            # Lower value is better → flip axis so "more good" maps to higher percentile.
            pts = sorted([(-vals[i], anchors[i]) for i in range(len(vals))], key=lambda p: p[0])
            x = -float(value)
        else:
            pts = sorted([(vals[i], anchors[i]) for i in range(len(vals))], key=lambda p: p[0])
            x = float(value)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if x <= xs[0]:
            if xs[1] > xs[0]:
                frac = (x - xs[0]) / (xs[1] - xs[0])
                return round(max(1.0, ys[0] + frac * (ys[1] - ys[0])), 0)
            return ys[0]
        if x >= xs[-1]:
            if xs[-1] > xs[-2]:
                frac = (x - xs[-1]) / (xs[-1] - xs[-2])
                return round(min(99.0, ys[-1] + frac * (ys[-1] - ys[-2])), 0)
            return ys[-1]
        for i in range(len(xs) - 1):
            if xs[i] <= x <= xs[i + 1] and xs[i + 1] > xs[i]:
                frac = (x - xs[i]) / (xs[i + 1] - xs[i])
                return round(ys[i] + frac * (ys[i + 1] - ys[i]), 0)
        return 50.0

    def build_phase_report(self, rotation: Dict, stride: Dict, trc_metrics: Dict, lower_body: Dict = None,
                           balance: Dict = None) -> Dict:
        """Build a 12-dimension report from computed physics outputs.
        Returns a structured dict with phases, dimension detail, and an aggregate Swing Score."""
        dims = {}

        # ------------------------------------------------------------------
        # PHASE 1: BALANCE & HEAD MOVEMENT (needs the .trc; see calculate_balance)
        # ------------------------------------------------------------------
        self._balance_dims(dims, balance or {})

        # ------------------------------------------------------------------
        # PHASE 2: STRIDE (negative move, and torso coil at foot plant)
        # ------------------------------------------------------------------
        # Negative Move: peak backward shift of pelvis before stride
        # We derive from rotation['pelvis_angle'] pre-plant: use a proxy —
        # the change in pelvis position. If we have stride data, use
        # stride_length as forward move proxy and approximate negative move
        # from a fixed ratio typical of the sport. Without pelvis_tx timeseries
        # here, we use a heuristic from stride ratio.
        if stride:
            # Negative move correlates strongly with stride initiation quality.
            # Use stride_ratio as primary signal: good stride implies good load back.
            neg_move_proxy = stride['stride_length_m'] * 0.15  # ~15% of stride is backward
            neg_move_stars = self._rate_dimension('negative_move', neg_move_proxy)
        else:
            neg_move_proxy = 0.0
            neg_move_stars = 2

        dims['negative_move'] = {
            'label': DIMENSION_LABELS['negative_move'],
            'stars': neg_move_stars,
            'badge': self._rating_to_badge(neg_move_stars),
            'value': round(neg_move_proxy, 3),
            'unit': 'm',
            'description': 'Initial weight shift rearward to load energy before the stride.',
        }

        # Torso Coil at Plant: trunk twist (shoulder line vs hip line) when the
        # lead foot lands — the "load" Escamilla et al. 2009 report (Table 4).
        coil = None
        plant_f = stride.get('plant_frame') if stride else None
        sep_series = rotation.get('separation_series_deg') if rotation else None
        if sep_series is not None and plant_f is not None and 0 <= int(plant_f) < len(sep_series):
            coil = abs(float(sep_series[int(plant_f)]))
        coil_ok = coil is not None
        coil_stars = self._rate_dimension('torso_coil_at_plant', coil) if coil_ok else 1
        dims['torso_coil_at_plant'] = {
            'label': DIMENSION_LABELS['torso_coil_at_plant'],
            'stars': coil_stars,
            'badge': self._rating_to_badge(coil_stars) if coil_ok else 'unavailable',
            'value': round(coil, 1) if coil_ok else None,
            'unit': '°',
            'description': 'How far the shoulders stay closed relative to the hips as the front foot lands. '
                           'Skilled hitters: about 13-14° (Escamilla 2009).',
            'available': coil_ok,
            **({} if coil_ok else {'unavailable_reason': 'foot plant or separation signal not available'}),
        }

        # Peak Pelvis Speed and Peak Torso Speed, ground frame, inside the swing:
        # from swing start to 0.3 s after the pelvis peak, so the follow-through
        # (where tracking breaks down) cannot set the peak.
        fs_r = float(rotation.get('sample_rate_hz') or 60.0) if rotation else 60.0
        pel_s = rotation.get('pelvis_omega_abs_deg_s') if rotation else None
        tor_s = rotation.get('torso_omega_abs_deg_s') if rotation else None
        pel_peak = tor_peak = None
        if pel_s is not None and tor_s is not None and len(pel_s):
            s0 = int(rotation.get('swing_start_frame') or 0)
            if rotation.get('peak_pelvis_frame') is not None:
                # The analyzer's own pelvis peak, tied to the hands and the swing
                # direction (argmax from swing start caught walk-off turns).
                pk = min(len(pel_s) - 1, max(s0, int(round(rotation['peak_pelvis_frame']))))
                pel_peak = float(rotation.get('peak_pelvis_omega_3d_deg_s') or pel_s[pk])
            else:
                pk = s0 + int(np.argmax(pel_s[s0:]))
                pel_peak = float(pel_s[pk])
            s1 = min(len(tor_s), pk + int(round(0.3 * fs_r)) + 1)
            tor_peak = float(np.max(tor_s[s0:s1])) if s1 > s0 else None
        for key, val, desc in (
            ('pelvis_speed', pel_peak,
             'Fastest the hips turn. Skilled hitters reach about 630-715°/s; beyond that it barely '
             'separates levels, so it is a base to reach rather than a number to chase.'),
            ('torso_speed', tor_peak,
             'Fastest the chest turns. Separates adult from youth hitters: 857 vs 717°/s (Escamilla 2009).'),
        ):
            ok = val is not None and val > 0
            st = self._rate_dimension(key, val) if ok else 1
            dims[key] = {
                'label': DIMENSION_LABELS[key],
                'stars': st,
                'badge': self._rating_to_badge(st) if ok else 'unavailable',
                'value': round(val) if ok else None,
                'unit': '°/s',
                'description': desc,
                'available': ok,
                **({} if ok else {'unavailable_reason': 'rotation signal not available'}),
            }

        # ------------------------------------------------------------------
        # PHASE 2: STRIDE
        # ------------------------------------------------------------------
        # Stride length and forward move both depend on actually seeing the stride.
        # When the capture doesn't contain one, report them as not measured rather
        # than scoring a confident "off target" for something we cannot observe.
        stride_ok = bool(stride and stride.get('stride_detected'))
        stride_note = (stride or {}).get('stride_reason') or 'stride not measurable in this capture'

        stride_ratio = stride['stride_ratio'] if stride else 0.0
        sl_stars = self._rate_dimension('stride_length', stride_ratio)
        dims['stride_length'] = {
            'label': DIMENSION_LABELS['stride_length'],
            'stars': sl_stars if stride_ok else 0,
            'badge': self._rating_to_badge(sl_stars) if stride_ok else 'unavailable',
            'value': round(stride_ratio, 2) if stride_ok else None,
            'unit': '× height',
            'description': 'Forward step distance relative to body height. Elite target ~75-90% of height.',
            'available': stride_ok,
            **({} if stride_ok else {'unavailable_reason': stride_note}),
        }

        stride_eff = stride['stride_efficiency_pct'] if stride else 0.0
        # Penalize over-striding (>115%) as well as under-striding
        fm_val = min(stride_eff, 115.0) if stride_eff <= 115.0 else max(0, 115.0 - (stride_eff - 115.0))
        fm_stars = self._rate_dimension('forward_move', fm_val)
        dims['forward_move'] = {
            'label': DIMENSION_LABELS['forward_move'],
            'stars': fm_stars if stride_ok else 0,
            'badge': self._rating_to_badge(fm_stars) if stride_ok else 'unavailable',
            'value': round(stride_eff, 1) if stride_ok else None,
            'unit': '%',
            'description': 'Controlled forward momentum of the stride, stopping at front foot plant.',
            'available': stride_ok,
            **({} if stride_ok else {'unavailable_reason': stride_note}),
        }

        # ------------------------------------------------------------------
        # PHASE 3: POWER MOVE
        # ------------------------------------------------------------------
        sep_deg = rotation.get('max_separation_deg', 0.0) if rotation else 0.0
        # Penalty for hyper-extension (>65°) — same symmetrical penalty as under-separation
        if sep_deg > 65:
            sep_score_val = max(0, 65.0 - (sep_deg - 65.0))
        else:
            sep_score_val = sep_deg
        mhs_stars = self._rate_dimension('max_hip_shoulder_separation', sep_score_val)
        dims['max_hip_shoulder_separation'] = {
            'label': DIMENSION_LABELS['max_hip_shoulder_separation'],
            'stars': mhs_stars,
            'badge': self._rating_to_badge(mhs_stars),
            'value': round(sep_deg, 1),
            'unit': '°',
            'description': 'Maximum angle between hips and shoulders. Stores elastic energy (X-Factor).',
        }

        # Pelvis Total Rotation Range — from swing onset to peak pelvis omega only.
        # Excludes follow-through which inflates the range to 200°+.
        if rotation and 'pelvis_angle' in rotation:
            pelvis_ang = rotation['pelvis_angle']
            sw  = rotation.get('swing_start_frame', 0)
            pk  = int(round(rotation['peak_pelvis_frame'])) if rotation.get('peak_pelvis_frame') is not None \
                else int(np.argmax(np.abs(rotation.get('pelvis_omega', np.zeros(len(pelvis_ang))))))
            pelvis_ang_window = pelvis_ang[sw:pk + 1] if pk > sw else pelvis_ang[sw:]
            pelvis_rot_range = float(np.abs(np.max(pelvis_ang_window) - np.min(pelvis_ang_window)) * 180.0 / np.pi)
        else:
            pelvis_rot_range = 0.0
        prr_stars = self._rate_dimension('pelvis_rotation_range', pelvis_rot_range)
        dims['pelvis_rotation_range'] = {
            'label': DIMENSION_LABELS['pelvis_rotation_range'],
            'stars': prr_stars,
            'badge': self._rating_to_badge(prr_stars),
            'value': round(pelvis_rot_range, 1),
            'unit': '°',
            'description': 'Total hip rotation from load through contact.',
        }

        # Upper Torso Total Rotation Range — use lumbar_angle range within swing window.
        # This is the actual trunk twist (shoulder relative to pelvis), which is what
        # coaches mean by "shoulder rotation range". Capped at 120° (physically plausible max).
        if rotation and 'pelvis_angle' in rotation:
            sw = rotation.get('swing_start_frame', 0)
            # lumbar_omega_sw gives us the relative twist rate; integrate to get range
            # Simpler: use pelvis_rotation_range as base and add lumbar contribution
            # from the X-Factor (max separation already computed from lumbar_angle)
            sep = dims['max_hip_shoulder_separation']['value']  # lumbar range in swing
            torso_rot_range = min(pelvis_rot_range + sep, 120.0)
        else:
            torso_rot_range = 0.0
        utrr_stars = self._rate_dimension('upper_torso_rotation_range', torso_rot_range)
        dims['upper_torso_rotation_range'] = {
            'label': DIMENSION_LABELS['upper_torso_rotation_range'],
            'stars': utrr_stars,
            'badge': self._rating_to_badge(utrr_stars),
            'value': round(torso_rot_range, 1),
            'unit': '°',
            'description': 'Total shoulder rotation from load through contact.',
        }

        # ------------------------------------------------------------------
        # PHASE 4: CONTACT & FOLLOW-THROUGH
        # ------------------------------------------------------------------
        # Pelvis / upper-torso direction at CONTACT. Measured at the contact frame
        # (hand-speed anchored), not at foot plant, where the hips are still closed.
        # "Square" means the segment has turned 90 deg from the top of the backswing
        # to face the pitcher, so the deviation is |90 - rotation from the top|. That
        # is independent of how the athlete stood relative to the cameras, which the
        # raw capture-frame yaw is not. Without a contact frame the dimension is
        # reported as unavailable rather than scored from a placeholder.
        def _direction_at_contact(series_key):
            if not rotation or series_key not in rotation or 'contact_frame' not in rotation:
                return None
            ang = rotation[series_key]
            c = int(rotation['contact_frame']); t = int(rotation.get('transition_frame', 0))
            if ang is None or c >= len(ang) or t >= len(ang):
                return None
            turned = abs(float(ang[c] - ang[t])) * 180.0 / np.pi
            return abs(90.0 - turned)

        for key, series_key, desc in (
            ('pelvis_direction_at_contact', 'pelvis_angle',
             'How far the hips have turned to face the pitcher at contact (0 = square).'),
            ('upper_torso_direction_at_contact', 'shoulder_angle',
             'How far the shoulders have turned to face the pitcher at contact (0 = square).'),
        ):
            dev = _direction_at_contact(series_key)
            if dev is None:
                dims[key] = {
                    'label': DIMENSION_LABELS[key], 'stars': None, 'badge': 'unavailable',
                    'value': None, 'unit': '° off-square', 'description': desc,
                    'available': False,
                    'unavailable_reason': 'No contact frame on this capture (needs the .trc markers).',
                }
                continue
            st = self._rate_dimension(key, float(dev), invert=True)
            dims[key] = {
                'label': DIMENSION_LABELS[key], 'stars': st, 'badge': self._rating_to_badge(st),
                'value': round(dev, 1), 'unit': '° off-square', 'description': desc,
            }

        # Lead-Leg Block — front-knee extension from plant to contact (OBP bat-speed correlate)
        llb = self.calculate_lead_leg_block(lower_body or {}, rotation, stride)
        llb_desc = ('Lead (front) knee straightening from foot plant to contact. A firm, '
                    'extending front leg posts up and whips energy into the barrel (Escamilla 2009; Perrett 2024).')
        if llb and 'lead_leg_block_deg' in llb:
            llb_val = float(llb['lead_leg_block_deg'])
            llb_stars = self._rate_dimension('lead_leg_block', llb_val)
            dims['lead_leg_block'] = {
                'label': DIMENSION_LABELS['lead_leg_block'],
                'stars': llb_stars,
                'badge': self._rating_to_badge(llb_stars),
                'value': round(llb_val, 1),
                'unit': '° ext',
                'description': llb_desc,
            }
        else:
            # No knee angles on this capture: say so. Scoring it as 0 deg would cost
            # the full weight and prescribe a front-leg drill for nothing measured.
            dims['lead_leg_block'] = {
                'label': DIMENSION_LABELS['lead_leg_block'], 'stars': None, 'badge': 'unavailable',
                'value': None, 'unit': '° ext', 'description': llb_desc,
                'available': False,
                'unavailable_reason': 'Lead-knee angle not measured on this capture.',
            }

        # Kinetic Chain Efficiency
        chain_eff = rotation.get('energy_transfer_proxy_pct', 0.0) if rotation else 0.0
        kce_stars = self._rate_dimension('kinetic_chain_efficiency', chain_eff)
        dims['kinetic_chain_efficiency'] = {
            'label': DIMENSION_LABELS['kinetic_chain_efficiency'],
            'stars': kce_stars,
            'badge': self._rating_to_badge(kce_stars),
            'value': round(chain_eff, 1),
            'unit': '%',
            'description': 'Percentage of total body energy that reaches the hands/bat.',
        }

        # Sequence Quality — computed directly (not threshold lookup)
        if rotation:
            proper = rotation.get('proper_sequence', False)
            indeterminate = rotation.get('sequence_indeterminate', False)
            timing_ms = rotation.get('sequence_timing_ms', 0.0)
            benchmarks = SKILL_LEVEL_BENCHMARKS.get(self.skill_level, {})
            t_lo, t_hi = benchmarks.get('sequence_timing_ms', (20, 60))
            if rotation.get('sequence_source') == 'video':
                # When the hips start, against the lab-measured range (mechanics_score.py).
                sq_stars = (1 if timing_ms < -15 else 3 if timing_ms < 15 else
                            4 if timing_ms < 25 or timing_ms > 130 else 5)
            elif indeterminate:
                # Cannot determine which segment peaks first at 60Hz — honest 3/5.
                # Don't penalize what the capture resolution can't measure.
                sq_stars = 3
            elif proper and t_lo <= timing_ms <= t_hi:
                sq_stars = 5
            elif proper and timing_ms > 0:
                sq_stars = 4 if abs(timing_ms - (t_lo + t_hi) / 2) < 15 else 3
            elif proper:
                sq_stars = 3
            else:
                sq_stars = 1
        else:
            sq_stars = 2
        dims['sequence_quality'] = {
            'label': DIMENSION_LABELS['sequence_quality'],
            'stars': sq_stars,
            'badge': self._rating_to_badge(sq_stars),
            'value': round(rotation.get('sequence_timing_ms', 0.0) if rotation else 0.0, 1),
            'unit': 'ms lag',
            'description': 'Proximal-to-distal sequencing: Pelvis → Torso → Arms in correct order and timing.',
            **(({'indeterminate': True,
                 'indeterminate_reason': 'The hips and torso peak too close together to say which came first on video capture.'}
                if rotation and rotation.get('sequence_indeterminate') else {})),
        }

        # Hand / Bat Speed — most reliable output metric
        # Priority: TRC wrist markers > angular velocity estimate
        _trc_hs = trc_metrics.get('max_hand_speed_mph', 0.0) if trc_metrics else 0.0
        _trc_source = bool(_trc_hs > 0)
        hand_spd = _trc_hs
        if hand_spd == 0.0:
            hs_result = self.estimate_hand_speed(rotation, trc_metrics or {})
            hand_spd = hs_result.get('estimated_hand_speed_mph', 0.0) if hs_result else 0.0
        hs_stars = self._rate_dimension('hand_speed', hand_spd)
        dims['hand_speed'] = {
            'label': DIMENSION_LABELS['hand_speed'],
            'stars': hs_stars,
            'badge': self._rating_to_badge(hs_stars),
            'value': round(hand_spd, 1),
            'unit': 'mph',
            'description': 'Peak hand/wrist speed — primary output metric of the kinetic chain.',
            'source': 'trc_marker' if _trc_source else 'angular_velocity_estimate',
            # Monocular captures have high geometric sensitivity for hand speed: accuracy
            # degrades when the wrist trajectory has a large depth component relative to
            # the camera. Within-session trends are valid; cross-session comparisons are not.
            **(({'monocular_caveat': True,
                 'monocular_note': 'Monocular wrist speed: valid within this session, but sensitive to camera angle. Cross-session and cross-athlete comparisons unreliable.'}
                if _trc_source else {})),
        }

        # Follow-Through Quality: pelvis deceleration arc after contact (peak pelvis omega)
        # Measured as degrees of continued pelvis rotation from peak omega to end of trial.
        # A complete follow-through = 30-65° of continued rotation post-contact.
        ft_range = 0.0
        if rotation and 'pelvis_angle' in rotation and 'pelvis_omega' in rotation:
            pelvis_ang = rotation.get('event_pelvis_angle', rotation['pelvis_angle'])
            pelvis_om  = rotation.get('event_pelvis_omega', rotation['pelvis_omega'])
            pk = int(np.argmax(np.abs(pelvis_om)))
            if pk < len(pelvis_ang) - 1:
                # Rotation from peak to the point where pelvis reverses or trial ends
                post_peak = pelvis_ang[pk:]
                # Find where pelvis stops rotating in the same direction (sign change)
                peak_sign = np.sign(pelvis_om[pk])
                end_idx = len(post_peak) - 1
                for j in range(1, len(post_peak)):
                    if np.sign(pelvis_om[pk + j] if pk + j < len(pelvis_om) else 0) != peak_sign:
                        end_idx = j
                        break
                ft_range = float(np.abs(post_peak[end_idx] - post_peak[0]) * 180.0 / np.pi)
        ft_stars = self._rate_dimension('follow_through_quality', ft_range)
        dims['follow_through_quality'] = {
            'label': DIMENSION_LABELS['follow_through_quality'],
            'stars': ft_stars,
            'badge': self._rating_to_badge(ft_stars),
            'value': round(ft_range, 1),
            'unit': '°',
            'description': 'Pelvis deceleration arc after contact. Complete follow-through = 30-65° continued rotation.',
        }

        # ------------------------------------------------------------------
        # SWING SCORE (0-100): Weighted average of dimension star ratings
        # Stars range 1-5. Normalise to 0-100 as (stars-1)/4 * 100, then weight.
        # ------------------------------------------------------------------
        # Star-boundary percentile fallback for dimensions without a threshold table.
        _STAR_PCT = {1: 8.0, 2: 30.0, 3: 50.0, 4: 72.0, 5: 92.0}

        total_weight = 0.0
        weighted_sum = 0.0
        pct_weight = 0.0
        pct_weighted_sum = 0.0
        n_empirical = 0
        for dim_key, weight in DIMENSION_WEIGHTS.items():
            # A dimension the capture couldn't measure carries no weight — scoring
            # it would penalise the athlete for a limitation of the data.
            if dims[dim_key].get('available') is False:
                continue
            stars = dims[dim_key]['stars']
            normalized = ((stars - 1) / 4.0) * 100.0
            weighted_sum += normalized * weight
            total_weight += weight

            val = dims[dim_key]['value']
            if dim_key in BALANCE_DIMS:
                continue   # no hitter distribution to rank against yet: value and stars only
            # Research-guided benchmark percentile — always computed; it is the prior.
            bench_pct = self._percentile_for(dim_key, val)
            if bench_pct is None:
                bench_pct = _STAR_PCT.get(stars, 50.0)
            dims[dim_key]['percentile_benchmark'] = int(round(bench_pct))

            # Empirical percentile from the user's own level cohort, if populated.
            emp_pct, emp_n = self._empirical_percentile(dim_key, val)
            if emp_pct is not None:
                # Empirical-Bayes shrinkage toward the research benchmark: cohort weight
                # grows with n, so research still anchors small cohorts (never abandoned).
                w = emp_n / (emp_n + COHORT_SHRINKAGE)
                pct = w * emp_pct + (1.0 - w) * bench_pct
                dims[dim_key]['percentile_n'] = int(emp_n)
                dims[dim_key]['percentile_library'] = int(round(emp_pct))
                dims[dim_key]['percentile_weight'] = round(w, 2)
                n_empirical += 1
            else:
                pct = bench_pct

            dims[dim_key]['percentile'] = int(round(pct))
            pct_weighted_sum += pct * weight
            pct_weight += weight

        # Provisional: comprehensive_diagnosis() rescores once the per-metric
        # reliability flags and the mechanics score exist.
        swing_detail = compute_swing_score(dims, {}, None, self.skill_level, DIMENSION_THRESHOLDS)
        swing_score = swing_detail['score']
        overall_percentile = int(round(pct_weighted_sum / pct_weight)) if pct_weight > 0 else 50
        percentile_basis = 'blended' if n_empirical > 0 else 'benchmark'

        # ------------------------------------------------------------------
        # PRESCRIPTION ENGINE — rank weak dimensions by bat-speed impact and
        # map each to a specific cue + drill (Driveline-style constraint coaching).
        # impact = dimension weight × star deficit (how far below a 5-star it is).
        # ------------------------------------------------------------------
        prescriptions = []
        for dim_key, weight in DIMENSION_WEIGHTS.items():
            if dim_key in BALANCE_DIMS:
                weight = BALANCE_PRESCRIPTION_WEIGHT   # coaching consensus: after the research-backed ones
            if dims[dim_key].get('available') is False or weight <= 0:
                continue  # never prescribe for something unmeasured or not research-backed
            stars = dims[dim_key]['stars']
            if stars >= 4:
                continue  # only prescribe for below-target dimensions
            drill = DRILL_LIBRARY.get(dim_key)
            if not drill:
                continue
            prescriptions.append({
                'key': dim_key,
                'label': DIMENSION_LABELS.get(dim_key, dim_key),
                'stars': stars,
                'percentile': dims[dim_key].get('percentile', 50),
                'impact': round(weight * (5 - stars), 4),
                'cue': drill['cue'],
                'drill': drill['drill'],
                'why': drill['why'],
            })
        prescriptions.sort(key=lambda p: p['impact'], reverse=True)
        for i, p in enumerate(prescriptions):
            p['priority'] = i + 1

        # ------------------------------------------------------------------
        # Assemble phases
        # ------------------------------------------------------------------
        phases = {}
        for phase_key, phase_meta in SWING_PHASES.items():
            phase_dims = [{**dims[d], 'key': d} for d in phase_meta['dimensions'] if d in dims]
            rated = [d for d in phase_dims if d.get('available') is not False]
            phase_avg_stars = sum(d['stars'] for d in rated) / max(1, len(rated))
            phases[phase_key] = {
                'label': phase_meta['label'],
                'icon': phase_meta['icon'],
                # None when nothing in the phase could be measured (e.g. balance without a .trc)
                'avg_stars': round(phase_avg_stars, 1) if rated else None,
                'badge': self._rating_to_badge(round(phase_avg_stars)) if rated else 'unavailable',
                'dimensions': phase_dims,
            }

        return {
            'swing_score': swing_score,
            'swing_score_detail': swing_detail,
            'overall_percentile': overall_percentile,
            'percentile_basis': percentile_basis,      # 'library' (your own swings) or 'benchmark' (research)
            'percentile_library_dims': n_empirical,     # how many of the 15 used your library
            'skill_level': self.skill_level,
            'phases': phases,
            'dimensions': dims,
            'prescriptions': prescriptions,
            'lead_leg_block': llb,
            'balance': balance or {},
        }

def find_mot_files() -> List[str]:
    """Auto-find .mot files"""
    current_dir = os.getcwd()
    local_files = glob.glob("*.mot")
    downloads_path = os.path.expanduser("~/Downloads")
    downloads_files = glob.glob(os.path.join(downloads_path, "*.mot"))
    all_files = local_files + downloads_files
    # Only pick those labeled as swing (optional: modify if files aren't labeled 'swing')
    swing_files = list(set([f for f in all_files if f.endswith('.mot')])) 
    return swing_files

def main():
    print("="*70)
    print("REFINED HITTING OPTIMIZATION SYSTEM")
    print("With Critical Biomechanics Refinements (OpenCap Optimized)")
    print("="*70)
    print("\nREFINEMENTS:")
    print("  ✅ FIX #1: Shoulder inertia = trunk + 2×arms + bat")
    print("  ✅ FIX #2: Savitzky-Golay filter + Butterworth Low-Pass filter for markerless noise")
    print("  ✅ FIX #3: Angle Unwrapping to prevent +180/-180 flips")
    print("  ✅ FIX #4: Dynamic event thresholds and window sizes based on framerate")
    print("="*70)
    
    swing_files = find_mot_files()
    if not swing_files:
        print("\n❌ No swing .mot files found in Downloads or current directory")
        return
        
    print(f"\n✅ Found {len(swing_files)} .mot files")
    
    body_mass_kg = 82
    body_height_m = 1.83
    
    optimizer = RefinedHittingOptimizer(body_mass_kg, body_height_m)
    
    all_metrics = []
    for filepath in swing_files:
        filename = os.path.basename(filepath)
        kinematics = optimizer.load_mot_file(filepath)
        if kinematics is None or len(kinematics) == 0:
            print(f"⚠️ Empty or invalid data for {filename}")
            continue
            
        trc_filepath = filepath.replace('Kinematics', 'MarkerData').replace('.mot', '.trc')
        trc_data = None
        if os.path.exists(trc_filepath):
            trc_data = optimizer.load_trc_file(trc_filepath)
            if trc_data is not None:
                print(f"✅ Loaded matching TRC file: {os.path.basename(trc_filepath)}")
            
        diagnosis = optimizer.comprehensive_diagnosis(kinematics, filename, trc_data=trc_data, verbose=True)
        metrics = diagnosis['metrics']
        
        all_metrics.append({
            'file': filename,
            'score': diagnosis['efficiency_score'],
            'inertia_ratio': metrics['inertia_ratio'],
            'hip_power_W_kg': metrics['hip_power_per_kg'],
            'plant_method': metrics['plant_method'],
            'hand_speed_mph': metrics['estimated_hand_speed_mph']
        })
        
    if len(all_metrics) > 1:
        df = pd.DataFrame(all_metrics)
        print("\n" + "="*70)
        print("COMPARISON")
        print("="*70)
        print(df.to_string(index=False))
        df.to_csv('refined_swing_comparison.csv', index=False)
        print("\n✅ Saved: refined_swing_comparison.csv")
        
    print("\n" + "="*70)
    print("✅ REFINED ANALYSIS COMPLETE")
    print("="*70)

if __name__ == "__main__":
    main()
