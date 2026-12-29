"""Per-metric evidence rating and per-capture reliability.

Two independent questions are answered here, and keeping them apart matters:

  1. EVIDENCE  — does published research back this metric at all?
  2. RELIABLE  — can THIS capture support it?

They are genuinely independent. Hip-shoulder separation is among the best
established metrics in the rotational-sport literature (evidence A) and is
simultaneously worthless on a monocular capture, where the lumbar coordinate
parks against its joint stop for half a second. Reporting only the citation
would imply a confidence the data does not carry; reporting only the data
quality would hide that some numbers are ours rather than the field's.

Evidence tiers
  A  Established in peer-reviewed work, with published reference values.
  B  Mechanically sound and literature-supported in principle, but our specific
     operational definition — window, normalization, event anchor — is our own.
  C  Our own composite or proxy. Useful for tracking change over time; not a
     validated construct, and not to be presented as one.
"""

A, B, C = 'A', 'B', 'C'

# metric -> (tier, citation, note)
METRIC_EVIDENCE = {
    # ── Pelvis / lower half ─────────────────────────────────────────────────
    'peak_pelvis_omega_3d_deg_s': (
        A, 'Welch et al. 1995; Escamilla et al. 2009; Perrett 2024',
        'Associated with bat speed (Perrett 2024, R = .18). '
        'Reference: 632 +/- 117 deg/s skilled youth, 678 +/- 87 adults (Escamilla 2009); 714 (Welch 1995).'),
    'time_to_peak_pelvis_from_plant_ms': (
        A, 'Taguchi et al. 2023; Escamilla et al. 2009',
        'Skilled hitters peak ~100-136 ms after front-foot plant. Negative means the '
        'pelvis peaked before the foot landed — spinning open early.'),
    'time_to_peak_pelvis_ms': (
        B, 'Welch et al. 1995 (adapted)',
        'Same quantity measured from swing start rather than plant. Used when '
        'plant detection fails; less comparable to published values.'),
    'pelvis_rotation_at_contact_deg': (
        A, 'Welch et al. 1995; Fortenbaugh 2011',
        'Published range 40-75 deg in professionals. Absolute angle, so it is '
        'expressed in the capture ground frame and shifts with setup orientation.'),
    'pelvis_rotation_excursion_deg': (
        B, 'Welch et al. 1995 (adapted)',
        'Rotation swept from the top to contact. Invariant to setup orientation, '
        'so it compares across sessions where the absolute angle does not.'),
    'pelvis_decel_rate_deg_s2': (
        B, 'Putnam 1993',
        'Proximal deceleration is the established mechanism of distal '
        'acceleration; the 200 ms window and steepest-slope definition are ours.'),
    'peak_lead_hip_ir_torque_Nm': (
        B, 'Ae et al. 2017; Talmage et al. 2024',
        'Hip torques do most of the lower-body work in batting. Returns 0 when '
        'handedness is unknown rather than guessing the leg.'),
    'pelvis_tilt_range_deg': (B, 'Fortenbaugh 2011', 'Range-over-swing form is ours.'),
    'pelvis_list_range_deg': (C, 'Ours; no batting reference', 'Obliquity as a weight-shift proxy.'),
    'pelvis_tz_range_m': (B, 'Welch et al. 1995', ''),

    # ── Separation and sequence ─────────────────────────────────────────────
    'max_separation_deg': (
        A, 'Fleisig et al. 2013; Hoechstetter et al. 2026; Kwon et al. 2013 (golf, method)',
        'X-Factor. ~+0.05 m/s bat speed per degree in D1 batters (Hoechstetter 2026). Requires a trustworthy '
        'thorax-vs-pelvis signal — see the capture caveats.'),
    'x_factor_stretch_deg': (
        B, 'Cheetham et al. 2001 (golf)',
        'Separation gained after transition predicts speed better than static '
        'X-Factor. Same signal dependency as above.'),
    'sequence_timing_ms': (
        A, 'Nakata et al. 2014; Taguchi et al. 2023; Escamilla et al. 2009',
        'Pelvis-to-torso peak lag, from hip and shoulder markers. Skilled adult batters ~19-52 ms.'),
    'torso_arm_sequence_gap_ms': (
        C, 'Ours; the torso-to-arm order is from Kwon et al. 2013 (golf)',
        'Median over the swings, shown when at least 80% are within 25 ms of it. Times the lead '
        'arm\'s burst before contact, not its follow-through.'),
    'proper_sequence': (A, 'Putnam 1993; Kwon et al. 2013', 'Proximal-to-distal ordering.'),
    'torso_to_pelvis_rot_ratio': (A, 'Escamilla et al. 2009; Welch et al. 1995; Nakata et al. 2014', 'Batters ~1.1-1.6 (857/678, 937/714, 984/608).'),

    # ── Stride ──────────────────────────────────────────────────────────────
    'stride_length_m': (A, 'Welch et al. 1995; Fortenbaugh 2011', ''),
    'stride_ratio': (A, 'Welch et al. 1995; Fortenbaugh 2011', 'Height-normalized.'),
    'stride_efficiency_pct': (
        C, 'no published basis',
        'Fraction of stride converted to forward CoM motion. Our own definition; '
        'not a named metric in the literature.'),

    # ── Lower-body kinematics / kinetics ────────────────────────────────────
    'peak_hip_flexion_r_deg': (A, 'Fortenbaugh 2011; Welch et al. 1995', ''),
    'peak_hip_flexion_l_deg': (A, 'Fortenbaugh 2011; Welch et al. 1995', ''),
    'peak_knee_flexion_r_deg': (A, 'Fortenbaugh 2011; Chu et al. 2010', ''),
    'peak_knee_flexion_l_deg': (A, 'Fortenbaugh 2011; Chu et al. 2010', ''),
    'peak_ankle_dorsiflexion_r_deg': (A, 'Fortenbaugh 2011', ''),
    'peak_ankle_dorsiflexion_l_deg': (A, 'Fortenbaugh 2011', ''),
    'hip_flexion_asymmetry_deg': (C, 'Ours; no batting asymmetry study', 'Peak-difference form is ours.'),
    'knee_flexion_asymmetry_deg': (C, 'Ours; no batting asymmetry study', 'Peak-difference form is ours.'),
    'peak_knee_torque_r_Nm': (B, 'Ae et al. 2017; Chu et al. 2010 (golf)', 'No measured GRF.'),
    'peak_knee_torque_l_Nm': (B, 'Ae et al. 2017; Chu et al. 2010 (golf)', 'No measured GRF.'),
    'peak_ankle_torque_r_Nm': (B, 'Winter, Biomechanics', 'Most GRF-sensitive metric here.'),
    'peak_ankle_torque_l_Nm': (B, 'Winter, Biomechanics', 'Most GRF-sensitive metric here.'),
    'peak_knee_power_r_W': (B, 'Fortenbaugh 2011', ''),
    'peak_knee_power_l_W': (B, 'Fortenbaugh 2011', ''),

    # ── Rotational kinetics ─────────────────────────────────────────────────
    'peak_hip_torque_Nm': (B, 'Nesbit & Serrano 2005', 'No measured GRF.'),
    'peak_shoulder_torque_Nm': (B, 'Nesbit & Serrano 2005', 'No measured GRF.'),
    'peak_hip_power_W': (B, 'Ae et al. 2017; Talmage et al. 2024', ''),
    'peak_shoulder_power_W': (B, 'Talmage et al. 2024; Anderson et al. 2006 (golf)', ''),
    'hip_inertia_kg_m2': (A, 'de Leva 1996', 'Standard segment inertia parameters.'),
    'shoulder_inertia_kg_m2': (A, 'de Leva 1996', 'Standard segment inertia parameters.'),
    'hip_power_per_kg': (A, 'Winter, Biomechanics', 'Body-mass normalization.'),
    'shoulder_power_per_kg': (A, 'Winter, Biomechanics', 'Body-mass normalization.'),
    'inertia_ratio': (C, 'derived', 'Convenience ratio; no independent meaning.'),

    # ── Energy ──────────────────────────────────────────────────────────────
    'pelvis_ke_J': (B, 'Putnam 1993', 'KE = 1/2 I w^2 with de Leva inertias.'),
    'torso_ke_J': (B, 'Putnam 1993', ''),
    'arm_ke_J': (B, 'Putnam 1993', ''),
    'forearm_ke_J': (B, 'Putnam 1993', ''),
    'total_energy_transfer_J': (B, 'Putnam 1993', ''),
    'torso_to_arm_transfer_ratio': (
        B, 'Robertson & Winter 1980 (simplified)',
        'The rigorous form follows joint-power flow, not peak-energy ratios.'),
    'pelvis_to_torso_transfer_ratio': (
        B, 'Robertson & Winter 1980 (simplified)',
        'The rigorous form follows joint-power flow, not peak-energy ratios.'),
    'energy_transfer_proxy_pct': (
        C, 'no agreed formula exists',
        'Distal share of chain energy. The literature has no standard definition '
        'of kinetic-chain efficiency; this is our own ratio.'),

    # ── Pelvis forces ───────────────────────────────────────────────────────
    'peak_pelvis_force_ap_N': (
        C, 'Robertson et al., Research Methods in Biomechanics',
        'Kinematics-derived proxy, not a joint reaction force: no measured GRF, '
        'so the ground-contact term is absent. Compare between swings, not as load.'),
    'peak_pelvis_force_vert_N': (C, 'as above', 'Kinematics-derived proxy.'),
    'peak_pelvis_force_lat_N': (C, 'as above', 'Kinematics-derived proxy.'),
    'peak_pelvis_force_resultant_N': (C, 'as above', 'Kinematics-derived proxy.'),

    # ── Weight shift ────────────────────────────────────────────────────────
    'lateral_sway_range_m': (C, 'Ours; no batting reference', ''),
    'lateral_sway_at_plant_m': (C, 'Ours; no batting reference', ''),
    'weight_shift_timing_pct': (
        B, 'Fortenbaugh et al. 2011 (front-foot force timing)',
        'Literature reports ms; we report % of swing.'),

    # ── Arms / output ───────────────────────────────────────────────────────
    'peak_arm_flex_l_deg': (A, 'Escamilla et al. 2009', ''),
    'peak_elbow_flex_l_deg': (A, 'Escamilla et al. 2009', ''),
    'arm_flex_asymmetry_deg': (C, 'Ours; no batting asymmetry study', ''),
    'peak_prosup_r_deg': (A, 'Welch et al. 1995', ''),
    'peak_prosup_l_deg': (A, 'Welch et al. 1995', ''),
    'max_hand_speed_mph': (
        A, 'Fortenbaugh 2011',
        'Direct measurement from wrist markers. Requires a .trc.'),
    'estimated_hand_speed_mph': (
        B, 'rigid-body estimate',
        'Angular velocity x lever arm, used when markers are absent. Not '
        'validated against a bat sensor.'),
    'rotational_acceleration_deg_s2': (B, 'Nesbit & Serrano 2005', ''),
    'time_to_contact_s': (
        B, 'Blast Motion (proprietary), conceptually',
        'Their formula is unpublished; ours is an approximation, not a match.'),
    'peak_contact_force_N': (
        C, 'kinematic estimate (m_eff * hand deceleration)',
        'Order-of-magnitude estimate from the hand deceleration spike at contact. '
        'At 60 Hz with a 15 Hz filter the true 1 ms impact transient is largely '
        'smoothed away, so real peak forces (~4-9 kN in baseball) will read lower. '
        'Comparable between swings, not as absolute impact load.'),
    'contact_impulse_Ns': (
        C, 'impulse-momentum (m_eff * Δv_hand)',
        'Momentum change the hands absorb through the deceleration window. Less '
        'sensitive to the filter smoothing than the peak force above.'),
    'peak_grf_vert_N': (
        B, 'Cal Poly Motion Biomechanics Lab force plates, 74 swings, 8 hitters',
        'Peak vertical force from how the whole body speeds up and slows down. Typically '
        'within 0.10 body weights of the lab force plates.'),
    'peak_grf_vert_BW': (
        B, 'Cal Poly Motion Biomechanics Lab force plates, 74 swings, 8 hitters',
        'An estimate from the phone motion, both feet together. Typically within 0.10 body '
        'weights of the lab force plates. Not part of any score.'),
    'peak_grf_ap_N': (
        B, 'Fluit et al. 2014; whole-body CoM Newton',
        'Fore-aft GRF from CoM acceleration.'),
    'peak_grf_ml_N': (
        B, 'Fluit et al. 2014; whole-body CoM Newton',
        'Medio-lateral GRF from CoM acceleration.'),
    # Bottom-up ID moments (Newton-Euler chain with GRF, α=0 first pass).
    # Physics is standard, our CoP model and per-foot GRF split are ours; not
    # yet validated against a force plate. Moves to A once Cortex comparison
    # closes the loop.
    'peak_ankle_moment_id_l_Nm': (B, 'Newton-Euler chain (bottom_up_id.py)',
        'Left ankle moment from GRF + gravity + inertia — the load-bearing '
        'estimate, not τ = I·α alone.'),
    'peak_ankle_moment_id_r_Nm': (B, 'Newton-Euler chain (bottom_up_id.py)',
        'Right ankle moment from GRF + gravity + inertia.'),
    'peak_knee_moment_id_l_Nm': (B, 'Newton-Euler chain (bottom_up_id.py)',
        'Left knee moment — for a right-handed hitter, this is the lead-leg '
        '"posting up" moment. Baseball literature reports 150-250 N·m.'),
    'peak_knee_moment_id_r_Nm': (B, 'Newton-Euler chain (bottom_up_id.py)',
        'Right knee moment.'),
    'peak_hip_moment_id_l_Nm': (B, 'Newton-Euler chain (bottom_up_id.py)',
        'Left hip moment; 200-400 N·m in elite baseball hitters.'),
    'peak_hip_moment_id_r_Nm': (B, 'Newton-Euler chain (bottom_up_id.py)',
        'Right hip moment.'),
    'peak_ankle_force_id_l_N': (B, 'Newton-Euler chain (bottom_up_id.py)',
        'Left ankle joint reaction force magnitude.'),
    'peak_ankle_force_id_r_N': (B, 'Newton-Euler chain (bottom_up_id.py)',
        'Right ankle joint reaction force magnitude.'),
    'peak_knee_force_id_l_N': (B, 'Newton-Euler chain (bottom_up_id.py)',
        'Left knee joint reaction force magnitude.'),
    'peak_knee_force_id_r_N': (B, 'Newton-Euler chain (bottom_up_id.py)',
        'Right knee joint reaction force magnitude.'),
    'peak_hip_force_id_l_N': (B, 'Newton-Euler chain (bottom_up_id.py)',
        'Left hip joint reaction force magnitude.'),
    'peak_hip_force_id_r_N': (B, 'Newton-Euler chain (bottom_up_id.py)',
        'Right hip joint reaction force magnitude.'),
    'peak_grf_vert_l_N': (B, 'Fluit et al. 2014; per-foot split is ours',
        'Left-foot peak vertical GRF: whole-body CoM GRF split between the feet by '
        'relative ankle height. A force plate measures this directly — the '
        'cleanest single check against Cortex.'),
    'peak_grf_vert_r_N': (B, 'Fluit et al. 2014; per-foot split is ours',
        'Right-foot peak vertical GRF (same method as the left).'),
    'pelvis_torso_contribution_pct': (
        C, 'Blast Motion (proprietary), conceptually',
        'Their "Body Rotation" formula is unpublished. Our own approximation; '
        'the two should not be expected to agree numerically.'),
    'swing_composite_score_v1': (
        C, 'no published basis',
        'Our composite grade, not a measurement. No literature supports a single '
        'scalar swing score. Versioned so it stays comparable across releases.'),
}


# ── IK branch jumps ────────────────────────────────────────────────────────
# When the elbow reaches full extension it sits on its 0 deg joint limit, and
# the markers can no longer tell which way the arm will leave it. IK then snaps
# to a new solution in a single frame. On a real swing (Quinn_1_60fps) the lead
# elbow went 1 -> 101 deg in one 60 Hz frame (~6,000 deg/s); OpenCap's own
# solution of the same trial jumped 2 -> 67 deg ten frames earlier. Running
# Stanford's OpenSim 4.3 made no difference, so this is a property of the data,
# not a solver version, and it lands near contact, when the lead arm straightens.
#
# The limits sit above the fastest values measured anywhere in sport, so an
# exceedance in one frame can only be an artifact: elbow extension in pitching
# peaks ~2,300-2,500 deg/s, shoulder internal rotation ~7,000 deg/s
# (Fleisig et al. 1995), and hitting is slower than both.
IK_JUMP_LIMITS_DEG_S = {
    'elbow_flex': 3000.0,
    'pro_sup': 3000.0,
    'arm_flex': 3000.0,
    'arm_add': 3000.0,
    'arm_rot': 7500.0,
}

# The trunk can flip the same way. In a fast turn the shoulder keypoints swap
# or blur, and IK re-splits the rotation between pelvis and lumbar: on a 60 Hz
# full-speed swing (Jett, swing_full_speed_3) lumbar_rotation went -90 -> +85
# deg in one frame (~10,000 deg/s) while the pelvis took an 18 deg step. Trunk
# axial rotation in batting peaks under ~1,000 deg/s even relative to the
# ground (Escamilla et al. 2009: 857 deg/s), so 2,500 deg/s relative to the
# pelvis in one frame can only be an artifact.
TRUNK_JUMP_LIMITS_DEG_S = {
    'lumbar_rotation': 2500.0,
    'lumbar_bending': 2500.0,
    'lumbar_extension': 2500.0,
}


def detect_ik_branch_jumps(kinematics, start_frame: int = 0, end_frame=None) -> dict:
    """Return {coordinate: [times in s]} for arm and trunk coordinates that
    change faster in one frame than any human joint can.

    Runs on the raw (unfiltered) coordinates. The filter used for metrics would
    smear a one-frame jump into a smooth but still impossible spike that no
    longer looks like a step. end_frame bounds the search (exclusive), so
    follow-through tracking loss does not void measures taken before contact.
    """
    if kinematics is None or 'time' not in getattr(kinematics, 'columns', ()):
        return {}
    import numpy as np
    stop = None if end_frame is None else int(end_frame)
    t = kinematics['time'].to_numpy(dtype=float)[start_frame:stop]
    if len(t) < 2:
        return {}
    dt = np.diff(t)
    dt[dt <= 0] = np.nan
    limits = {f'{base}_{side}': limit for base, limit in IK_JUMP_LIMITS_DEG_S.items()
              for side in ('l', 'r')}
    limits.update(TRUNK_JUMP_LIMITS_DEG_S)
    jumps = {}
    for col, limit in limits.items():
        if col not in kinematics.columns:
            continue
        q = kinematics[col].to_numpy(dtype=float)[start_frame:stop]
        rate = np.abs(np.diff(q)) / dt
        hits = np.where(rate > limit)[0]
        if hits.size:
            jumps[col] = [round(float(t[i + 1]), 3) for i in hits]
    return jumps


# Metrics computed from each arm's IK coordinates. Lead-arm metrics follow the
# hitter's lead side, which is resolved when flags are read.
_ARM_METRICS_BY_SIDE = {
    'l': ('peak_elbow_flex_l_deg', 'peak_arm_flex_l_deg', 'peak_prosup_l_deg'),
    'r': ('peak_prosup_r_deg',),
}
_TRUNK_METRICS = (
    'peak_pelvis_omega_3d_deg_s', 'time_to_peak_pelvis_from_plant_ms', 'max_separation_deg',
    'x_factor_stretch_deg', 'sequence_timing_ms', 'proper_sequence', 'torso_to_pelvis_rot_ratio',
    'torso_arm_sequence_gap_ms',
)
# What the hip rotation decides. Against lab capture (65 swings, 8 hitters) phone markers were off
# by 217 deg/s in peak hip speed, 21 deg in hip turn and 15 deg in separation gained;
# read from video, by 52 deg/s, 10 deg and 6 deg.
_HIP_METRICS = (
    'peak_pelvis_omega_3d_deg_s', 'time_to_peak_pelvis_from_plant_ms', 'max_separation_deg',
    'x_factor_stretch_deg', 'pelvis_rotation_at_contact_deg', 'pelvis_rotation_excursion_deg',
    'torso_to_pelvis_rot_ratio',
)
_LEAD_ARM_METRICS = (
    'arm_ke_J', 'forearm_ke_J', 'total_energy_transfer_J', 'torso_to_arm_transfer_ratio',
    'energy_transfer_proxy_pct', 'torso_arm_sequence_gap_ms', 'estimated_hand_speed_mph',
)


def _capture_flags(diagnosis: dict) -> dict:
    """Read the capture conditions that decide which metrics this trial supports."""
    rot = diagnosis.get('_rotation_context') or {}
    metrics = diagnosis.get('metrics') or {}
    if not isinstance(metrics, dict):
        metrics = getattr(metrics, '__dict__', {}) or {}

    contact_method = metrics.get('contact_detection_method', 'none')
    return {
        'separation_clipped': bool(rot.get('separation_signal_saturated')),
        'separation_source': rot.get('separation_source', 'model_lumbar_rotation'),
        'has_markers': bool(metrics.get('max_hand_speed_mph', 0) > 0),
        'contact_measured': contact_method in ('trc_hand_deceleration',),
        'contact_inferred': contact_method in (
            'peak_hand_speed', 'hand_deceleration_impact', 'peak_pelvis_omega_fallback'),
        'peak_pelvis_dgs': float(metrics.get('peak_pelvis_omega_3d_deg_s', 0.0) or 0.0),
        'max_separation_deg': float(metrics.get('max_separation_deg', 0.0) or 0.0),
        'separation_raw_peak_deg': float(rot.get('separation_raw_peak_deg', 0.0) or 0.0),
        'ik_branch_jumps': rot.get('ik_branch_jumps') or {},
        'pelvis_signal_unstable': bool(rot.get('pelvis_signal_unstable')),
        'torso_signal_unstable': bool(rot.get('torso_signal_unstable')),
        'torso_peak_at_edge': bool(rot.get('torso_peak_at_edge')),
        'sequence_from_markers': rot.get('sequence_source') in ('trc_markers', 'video', 'video_missing'),
        'sequence_video_missing': rot.get('sequence_source') == 'video_missing',
        'hips_from_video': rot.get('sequence_source') == 'video',
        'sequence_signal_unstable': list(rot.get('sequence_signal_unstable') or []),
        'lead_arm_side': rot.get('lead_arm_side', 'l'),
        'sample_rate_hz': float(rot.get('sample_rate_hz') or 0.0),
    }


def _frame_rate_advice(fs: float) -> str:
    """The capture-rate sentence of the trunk-flip caveat, for THIS capture's rate."""
    if not fs or fs <= 0:
        return 'It comes from fast rotation; a higher capture rate (120-240 fps) helps.'
    fps = int(round(fs))
    if fps < 100:
        return f'It comes from fast rotation filmed at {fps} fps; 120-240 fps capture helps.'
    if fps < 200:
        return f'It comes from fast rotation, here filmed at {fps} fps; 240 fps capture may help.'
    return f'It comes from fast rotation the solver could not follow, even at {fps} fps.'


def build_metric_evidence(diagnosis: dict) -> dict:
    """Return per-metric evidence tier plus whether THIS capture supports it.

    Every metric keeps its published tier regardless of the capture. The capture
    only sets `reliable` and attaches a caveat, so a good citation can never mask
    data that cannot support the number.
    """
    f = _capture_flags(diagnosis)
    out = {}

    # Which metrics an arm IK jump invalidates, and the caveat that explains it.
    jump_caveats = {}
    # Sequence timing read from markers does not pass through the joint-angle
    # solver, so a trunk flip or an unstable model angle says nothing about it.
    # It has its own stability check, on the marker signals.
    seq_metrics = ('sequence_timing_ms', 'proper_sequence')
    if f['sequence_from_markers'] and f['sequence_signal_unstable']:
        text = (f'The marker-measured turning speed of the {" and ".join(f["sequence_signal_unstable"])} '
                'surges, nearly stops and surges again within the swing, which a body segment '
                'does not do, so there is no single peak to time. Camera placement that keeps '
                'both hips and shoulders in view through the turn helps.')
        for n in (*seq_metrics, 'torso_arm_sequence_gap_ms'):
            jump_caveats[n] = text
    if f['sequence_video_missing']:
        for n in (*seq_metrics, *_HIP_METRICS):
            jump_caveats[n] = ('The hip turn could not be read from this swing\'s video, so its hip numbers are '
                               'left out rather than mixed with the swings that were read from video.')
    for side in ('l', 'r'):
        side_jumps = {c: ts for c, ts in f['ik_branch_jumps'].items() if c.endswith('_' + side)}
        if not side_jumps:
            continue
        times = sorted({t for ts in side_jumps.values() for t in ts})
        arm = 'left' if side == 'l' else 'right'
        text = (f'The {arm}-arm joint angles jump faster than any human joint can '
                f'({", ".join(sorted(side_jumps))} at t={times[0]:.2f}'
                f'{"" if len(times) == 1 else f"-{times[-1]:.2f}"} s). This happens '
                'when the arm reaches full extension: the markers cannot tell which '
                'way it bends out, so the joint-angle solver snaps between solutions. '
                'OpenCap\'s own output shows the same artifact.')
        names = list(_ARM_METRICS_BY_SIDE[side]) + ['arm_flex_asymmetry_deg']
        if side == f['lead_arm_side']:
            names += _LEAD_ARM_METRICS
        for n in names:
            jump_caveats.setdefault(n, text)

    trunk_jumps = {c: ts for c, ts in f['ik_branch_jumps'].items() if c in TRUNK_JUMP_LIMITS_DEG_S}
    if trunk_jumps:
        times = sorted({t for ts in trunk_jumps.values() for t in ts})
        text = (f'The trunk angle flips faster than a spine can turn '
                f'({", ".join(sorted(trunk_jumps))} at t={times[0]:.2f}'
                f'{"" if len(times) == 1 else f"-{times[-1]:.2f}"} s). The solver is '
                're-splitting the rotation between pelvis and trunk, so pelvis speed, '
                'separation and sequence timing in this swing cannot be trusted. '
                + _frame_rate_advice(f['sample_rate_hz']))
        for n in _TRUNK_METRICS:
            if not (f['sequence_from_markers'] and n in seq_metrics):
                jump_caveats[n] = text

    # A rotation speed that surges, nearly stops and surges again inside one
    # swing is tracking noise; its peaks (and the sequence built on them) are not.
    unstable = [seg for seg, on in (('pelvis', f['pelvis_signal_unstable']),
                                    ('torso', f['torso_signal_unstable'])) if on]
    if unstable:
        text = (f'The {" and ".join(unstable)} rotation speed surges, nearly stops and '
                'surges again within the swing, which a body segment does not do. '
                'Tracking of the hips or trunk is unstable on this capture, so their '
                'peak speeds and the sequence between them cannot be trusted. Camera '
                'placement that keeps both hips and shoulders in view through the turn helps.')
        names = ['sequence_timing_ms', 'proper_sequence', 'torso_arm_sequence_gap_ms']
        if 'pelvis' in unstable:
            names += ['peak_pelvis_omega_3d_deg_s', 'time_to_peak_pelvis_from_plant_ms']
        if 'torso' in unstable:
            names += ['torso_to_pelvis_rot_ratio']
        for n in names:
            if not (f['sequence_from_markers'] and n in seq_metrics):
                jump_caveats.setdefault(n, text)
    if f['torso_peak_at_edge'] and (f['sequence_from_markers'] or not unstable):
        text = ('The torso was still speeding up at the end of the window searched '
                'after the pelvis peak (200 ms), so its true peak, and the sequence '
                'timing, were not captured.')
        for n in ('sequence_timing_ms', 'proper_sequence', 'torso_arm_sequence_gap_ms',
                  'torso_to_pelvis_rot_ratio'):
            jump_caveats.setdefault(n, text)

    for name, (tier, citation, note) in METRIC_EVIDENCE.items():
        reliable, caveat = True, ''

        # Separation-derived metrics inherit the thorax-vs-pelvis signal quality.
        if name in ('max_separation_deg', 'x_factor_stretch_deg'):
            # Judge on the larger of the windowed value and the raw signal peak: a
            # windowed number can look sane while the signal behind it is not.
            sep_val = max(float(f.get('max_separation_deg') or 0.0),
                          float(f.get('separation_raw_peak_deg') or 0.0))
            if f['separation_clipped']:
                reliable = False
                caveat = ('Thorax-vs-pelvis signal is clipped at its joint limit on '
                          'this capture, so no separation value can be trusted. '
                          'Common on monocular captures.')
            elif sep_val > 70.0:
                # Anatomical plausibility, checked regardless of source. Live humans
                # reach roughly 50-70 deg of thorax-vs-pelvis axial rotation; elite
                # X-Factor is 40-60. A larger number is not a big coil, it is a
                # broken measurement — and it slipped through when only the clip and
                # the source were checked, because marker-derived values are not
                # clipped and so were being passed as sound.
                reliable = False
                caveat = (f'{sep_val:.0f} deg exceeds the ~70 deg anatomical limit for '
                          'thorax-vs-pelvis rotation, so this is a measurement '
                          'artifact rather than a coil. The shoulder-marker line '
                          'carries scapular motion on top of true thoracic rotation, '
                          'which inflates it; a dedicated thorax segment '
                          '(sternum + C7 + T-spine) is needed to separate the two.')
            elif f['separation_source'] == 'model_lumbar_rotation':
                caveat = ('Taken from the model coordinate. Supply a .trc to compute '
                          'this from markers, which avoids the joint-limit problem.')

        # "At contact" metrics are only as good as the contact event.
        if name in ('pelvis_rotation_at_contact_deg', 'pelvis_rotation_excursion_deg',
                    'time_to_contact_s'):
            if not f['has_markers']:
                reliable = False
                caveat = ('Contact was inferred from joint angles; carries roughly '
                          '+/-100 ms of timing uncertainty. Supply a .trc for a '
                          'measured contact event.')
            elif f['contact_measured']:
                caveat = ('Contact taken from hand deceleration. Meaningful only on '
                          'swings that actually strike a ball — on dry swings there '
                          'is no impact to detect.')

        # Measured vs estimated hand speed.
        if name == 'max_hand_speed_mph' and not f['has_markers']:
            reliable = False
            caveat = 'No marker data; estimated_hand_speed_mph was used instead.'

        # Sequencing needs enough movement to resolve at 60 Hz.
        if name in ('sequence_timing_ms', 'torso_arm_sequence_gap_ms', 'proper_sequence'):
            if 0 < f['peak_pelvis_dgs'] < 300:
                reliable = False
                caveat = (f'Peak pelvis speed {f["peak_pelvis_dgs"]:.0f} deg/s is well '
                          'below competitive range; this may not be a full-intent '
                          'swing, and sequence timing is not interpretable if not.')

        if name in jump_caveats:
            reliable = False
            caveat = jump_caveats[name]
        if name == 'torso_arm_sequence_gap_ms' and f['sequence_from_markers']:
            # Shown only as a median over many swings that agree, so one swing's
            # joint-angle faults don't decide it.
            reliable, caveat = True, ''

        if name in _HIP_METRICS and reliable and not caveat and not f['hips_from_video']:
            caveat = ('From phone markers, which miss the start of the hip turn: in lab tests peak hip speed '
                      'was typically off by 217 deg/s and hip turn by 21 deg. Uploading the whole OpenCap '
                      'folder reads the hips from the video instead (52 deg/s and 10 deg).')

        # Every kinetic output lacks measured ground reaction force.
        if name.endswith(('_Nm', '_W', '_N')) or name.endswith('_ke_J'):
            if not caveat:
                caveat = 'No measured ground reaction force; valid for comparison between swings, not as absolute load.'

        out[name] = {
            'tier': tier,
            'citation': citation,
            'note': note,
            'reliable': reliable,
            'caveat': caveat,
        }

    return out


TIER_LABELS = {
    A: 'Research-backed',
    B: 'Literature-based, our definition',
    C: 'Our own measure',
}
