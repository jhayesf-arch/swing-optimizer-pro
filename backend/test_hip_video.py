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
    assert ev['peak_pelvis_omega_3d_deg_s']['reliable']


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
