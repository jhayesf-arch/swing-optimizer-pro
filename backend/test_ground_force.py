"""Peak vertical force from the body's centre of mass."""
import numpy as np
import pandas as pd

import grf_estimation as G
from analyzer import RefinedHittingOptimizer  # noqa: F401  (same import order as the app)


def _body(y, fs=120.0):
    """Every marker rides on the same vertical motion y(t)."""
    t = np.arange(len(y)) / fs
    d = {'Time': t}
    for prox, dist, _, _ in G.SEGMENT_DEFS.values():
        for k, m in enumerate((prox, dist)):
            d[f'{m}_X'], d[f'{m}_Y'], d[f'{m}_Z'] = np.zeros(len(t)), y + .1 * k, np.zeros(len(t))
    return pd.DataFrame(d)


T = np.arange(360) / 120.0


def test_standing_still_is_one_body_weight():
    assert abs(G.peak_vertical_force_bw(_body(np.ones(360)), 2.0) - 1.0) < 1e-6


def test_a_known_push_is_recovered_and_jitter_does_not_inflate_it():
    amp, f = .5 * 9.81 / (2 * np.pi * 1.5) ** 2, 1.5        # peaks at 1.5 body weights
    y = 1 + amp * np.sin(2 * np.pi * f * T)
    clean = G.peak_vertical_force_bw(_body(y), 2.0)
    assert abs(clean - 1.5) < .03
    noisy = _body(y + .004 * np.sin(2 * np.pi * 8 * T))      # 4 mm of tracking shake at 8 Hz
    assert abs(G.peak_vertical_force_bw(noisy, 2.0) - 1.5) < .08
    assert G.estimate_grf(noisy, 80.)['peak_grf_vert_BW'] > 1.8   # the old reading


def test_only_the_swing_is_searched():
    y = 1 + .15 * np.exp(-((T - .5) / .08) ** 2)              # a hop long before the swing
    assert G.peak_vertical_force_bw(_body(y), 2.2) < 1.05


def test_nothing_is_reported_without_room_around_the_swing():
    b = _body(np.ones(360))
    assert G.peak_vertical_force_bw(b, None) is None
    assert G.peak_vertical_force_bw(b, .3) is None and G.peak_vertical_force_bw(b, 2.9) is None
    assert G.grf_summary(G.estimate_grf(b, 80.), 80., None)['peak_grf_vert_BW'] == 0.0
