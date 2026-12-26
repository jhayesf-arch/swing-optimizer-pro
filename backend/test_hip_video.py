"""Hip timing from video: upload checks, scoring, and mixed uploads. No video needed."""
import json

import numpy as np
import pytest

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


def test_refuses_left_handers_and_unsafe_pickles(tmp_path):
    with pytest.raises(H.NotMeasured, match='left-handed'):
        H.measure(None, {}, 'left')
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
