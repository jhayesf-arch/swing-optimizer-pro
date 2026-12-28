"""Hip timing from video: upload checks, scoring, and mixed uploads. No video needed."""
import json

import numpy as np
import pytest

import analyzer as A
import hip_video as H
from analyzer import RefinedHittingOptimizer
from mechanics_score import compute_mechanics_score
from test_swing_window import _marker_case, _mot, _opt, _ramp, _segment_markers

FS = 60.0


def _hip(lead, t0=1.02, peak=600.0):
    t = 1.25 + H.TT
    return {'t': t, 'hip': peak * np.exp(-((t - t0 - .15) / .08) ** 2), 'lead_ms': float(lead)}


def _run(hip):
    t = np.arange(int(2.5 * FS)) / FS
    a = lambda t0, d: d * _ramp(t, t0, 0.30)
    mot, trc = _mot(a(1.0, 85.), a(1.0, 15.), fs=FS), _segment_markers(t, a(1.0, 85.), a(1.0, 100.))
    o = _opt()
    return o.calculate_rotational_torques_refined(mot, hand_speed_peak_time_s=1.25, hip_video=hip,
                                                  marker_sequence=o.calculate_marker_sequence(trc))


def test_video_timing_replaces_marker_timing():
    r = _run(_hip(70))
    assert r['sequence_source'] == 'video' and r['sequence_timing_ms'] == 70.0
    assert r['proper_sequence'] and not r['sequence_indeterminate'] and r['sequence_lead_ms'] == 70.0
    assert not _run(_hip(-40))['proper_sequence']
    assert _run(_hip(5))['sequence_indeterminate']
    assert _run(None)['sequence_source'] == 'trc_markers'


def test_a_swing_without_video_is_left_out_not_mixed_in():
    from metric_evidence import build_metric_evidence
    r = _run('missing')
    assert r['sequence_source'] == 'video_missing'
    ev = build_metric_evidence({'metrics': {'peak_pelvis_omega_3d_deg_s': 600., 'max_hand_speed_mph': 20.},
                                '_rotation_context': {'sequence_source': 'video_missing'}})
    assert not ev['sequence_timing_ms']['reliable'] and 'video' in ev['sequence_timing_ms']['caveat']
    # Every hip number is left out with it; parts that don't use the hips stay.
    assert not ev['peak_pelvis_omega_3d_deg_s']['reliable'] and not ev['max_separation_deg']['reliable']
    assert ev['stride_ratio']['reliable']


def test_video_scores_use_the_lab_range():
    import analyzer as A
    def score(ms, method):
        r = compute_mechanics_score({'sequence_timing_ms': ms, 'proper_sequence': ms > -15, 'sequence_method': method},
                                    {}, {}, 'high_school', A.SKILL_LEVEL_BENCHMARKS, A.DIMENSION_THRESHOLDS)
        return next(c for c in r['components'] if c['key'] == 'sequencing')
    assert score(90, 'video')['score'] == 100 and score(25, 'video')['score'] == 100
    assert score(90, '')['score'] < 80                     # the peak-to-peak window is unchanged
    assert score(-30, 'video')['score'] <= 25
    assert 'lab' in score(90, 'video')['reference']


def test_upload_is_checked():
    good = {'t': (1 + H.TT).tolist(), 'hip': [100.0] * len(H.TT), 'lead_ms': 60}
    out = H.parse_upload(json.dumps({'Swing_1': good}))
    assert out['swing_1']['lead_ms'] == 60
    for bad in ({**good, 'lead_ms': 900}, {**good, 'lead_ms': float('nan')}, {**good, 'hip': [1.0]},
                {**good, 'hip': [1e9] * len(H.TT)}, {**good, 't': good['t'][::-1]}):
        with pytest.raises(ValueError):
            H.parse_upload(json.dumps({'a': bad}))
    with pytest.raises(ValueError):
        H.parse_upload('[]')


def test_refuses_unsafe_pickles(tmp_path):
    p = tmp_path / 'x.pkl'
    p.write_bytes(b"cos\nsystem\n(S'true'\ntR.")
    with pytest.raises(Exception, match='blocked'):
        H._load(str(p))


def test_half_rise_finds_the_start_and_says_when_it_cannot():
    v = np.exp(-((H.TT + .05) / .06) ** 2)
    assert abs(H.half_rise(v) - (-50 - 60 * np.sqrt(np.log(2)))) < 3
    with pytest.raises(H.NotMeasured):
        H.half_rise(np.ones(len(H.TT)))


def test_the_website_runs_the_same_code():
    import os
    here = os.path.dirname(os.path.abspath(H.__file__))
    for f in ('signals.py', 'hip_video.py', 'hip_video_model.npz'):
        a, b = (open(os.path.join(d, f), 'rb').read() for d in (here, os.path.join(here, '..', 'docs', 'hip')))
        assert a == b, f'{f} differs: run tools/sync_hip.sh'


def test_a_left_handers_swing_is_noticed_whatever_side_was_entered():
    t = np.arange(150) / FS
    turn = 100. * _ramp(t, 1.0, 0.30)
    assert not H.turns_left(_segment_markers(t, turn, turn), 1.25)
    assert H.turns_left(_segment_markers(t, -turn, -turn), 1.25)


def test_the_hips_follow_the_video_and_the_torso_does_not_move():
    """Model hips turn late and little; the video says early and far."""
    t = np.arange(int(2.5 * FS)) / FS
    mot = _mot(40 * _ramp(t, 1.15, 0.15), 60 * _ramp(t, 1.02, 0.30), fs=FS)
    trc = _segment_markers(t, 40 * _ramp(t, 1.15, 0.15), 100 * _ramp(t, 1.02, 0.30))
    hip = {**_hip(70), 't': 1.25 + H.TT}
    run = lambda h: _opt().calculate_rotational_torques_refined(
        mot, hand_speed_peak_time_s=1.25, hip_video=h, marker_sequence=_opt().calculate_marker_sequence(trc))
    a, b = run(None), run(hip)
    want = float(np.trapezoid(hip['hip'], hip['t']))                           # degrees the video says
    turned = np.degrees(b['pelvis_angle'][-1] - b['pelvis_angle'][0])
    assert abs(turned - want) < 12, (turned, want)
    assert np.allclose(a['shoulder_angle'], b['shoulder_angle'], atol=1e-6)    # torso untouched
    assert 500 < b['peak_pelvis_omega_3d_deg_s'] < 640


def test_hip_numbers_say_where_they_came_from():
    from metric_evidence import build_metric_evidence
    ev = lambda src: build_metric_evidence({'metrics': {'peak_pelvis_omega_3d_deg_s': 600., 'max_hand_speed_mph': 20.},
                                            '_rotation_context': {'sequence_source': src}})['peak_pelvis_omega_3d_deg_s']
    assert 'phone markers' in ev('trc_markers')['caveat'] and ev('trc_markers')['reliable']
    assert ev('video')['reliable'] and 'phone markers' not in ev('video')['caveat']


def test_a_left_hander_is_the_mirrored_right_hander():
    t = np.arange(150) / FS
    turn = 100. * _ramp(t, 1.0, 0.30)
    righty = _segment_markers(t, turn, turn)
    lefty = H.mirror_markers(righty)
    assert H.turns_left(lefty, 1.25) and not H.turns_left(righty, 1.25)
    back = H.mirror_markers(lefty)                      # twice is a no-op
    for c in righty.columns:
        assert np.allclose(back[c], righty[c]), c


def test_every_marker_swaps_sides():
    for a, b in (('L.ASIS_study', 'r.ASIS_study'), ('L_shoulder_study', 'r_shoulder_study'), ('LHip', 'RHip'),
                 ('LWrist', 'RWrist'), ('L_ankle_study', 'r_ankle_study')):
        assert H._other_side(a) == b and H._other_side(b) == a
    for same in ('midHip', 'Neck', 'C7_study'):
        assert H._other_side(same) == same
    assert [H._MIRROR_KP[k] for k in H._MIRROR_KP] == list(range(25))
    for name, k in H._B25.items():
        assert H._B25[H._other_side(name)] == H._MIRROR_KP[k]


def test_swings_that_turned_the_other_way_are_dropped_when_the_side_is_unknown():
    hips = {'a': {'left': True}, 'b': {'left': True}, 'c': {'left': False}}
    assert H.agree_on_side(hips) == 1 and set(hips) == {'a', 'b'}
    assert H.agree_on_side({'a': {'left': False}}) == 0


def test_the_correction_turns_a_left_handers_hips_the_right_way():
    t = np.arange(int(2.5 * FS)) / FS
    turn = -40 * _ramp(t, 1.15, 0.15)
    rate = np.gradient(np.radians(turn), t)
    hip = _hip(70)
    fixed = turn + np.degrees(A.hip_video_shift(t, rate, hip))
    want = float(np.trapezoid(hip['hip'], hip['t']))
    assert abs((fixed[0] - fixed[-1]) - want) < 12


def test_reading_the_hips_from_video_changes_only_hip_numbers():
    """The hip peak also marks "contact" for other measures; the video must not move it."""
    t = np.arange(int(2.5 * FS)) / FS
    mot = _mot(40 * _ramp(t, 1.15, 0.15), 60 * _ramp(t, 1.02, 0.30), fs=FS)
    knee = 60 - 40 * _ramp(t, 1.0, 0.35)                       # front knee straightens through the swing
    trc = _segment_markers(t, 40 * _ramp(t, 1.15, 0.15), 100 * _ramp(t, 1.02, 0.30))
    def run(h):
        o = _opt()
        r = o.calculate_rotational_torques_refined(mot, hand_speed_peak_time_s=1.25, hip_video=h,
                                                   marker_sequence=o.calculate_marker_sequence(trc))
        block = o.calculate_lead_leg_block({'knee_l': knee, 'knee_r': np.full(len(t), 70.)}, r, {'plant_frame': 60})
        return r, block
    (a, block_a), (b, block_b) = run(None), run(_hip(70, t0=.95))
    assert b['hip_peak_frame'] < a['hip_peak_frame'] - 1        # the video did move the hips
    for k in ('swing_start_frame', 'peak_pelvis_frame', 'contact_frame', 'transition_frame', 'time_to_contact_s'):
        assert a[k] == b[k], k
    assert block_a['lead_leg_block_deg'] > 0 and block_a == block_b
    assert np.allclose(a['event_pelvis_angle'], b['event_pelvis_angle'])


def _scored(n, total=16):
    dims = {'hand_speed': {'label': 'Hand', 'value': 20.0, 'stars': 3}}
    return [{'index': i + 1, 'name': f's{i}', 'dimensions': dims, 'metrics': {}, 'overall_percentile': 50,
             'swing_score': 60.0 if i < n else None} for i in range(total)]


def test_no_average_score_from_fewer_than_five_swings():
    from accounts import _summary
    from subject_profile import aggregate_swings
    few = aggregate_swings(_scored(4), 'high_school', 1.8, 75)['average']
    assert few['swing_score'] is None and few['overall_percentile'] is None
    assert few['score_note'].startswith('Not enough readable swings: 4 of 16')
    assert few['dimensions']['hand_speed']['value'] == 20.0            # the rest of the report stays
    enough = aggregate_swings(_scored(5), 'high_school', 1.8, 75)['average']
    assert enough['swing_score'] == 60.0 and enough['score_note'] is None
    row = _summary('batch', {'average': few, 'swings': [], 'n_swings': 16})
    assert row['swing_score'] is None and row['mechanics'] is None and row['score_note']


def test_low_camera_angles_are_not_read():
    assert H.VIEW_DEG[0] == 16.0


def test_videos_that_all_failed_are_not_the_same_as_no_videos():
    assert H.parse_upload('{}') == {}
