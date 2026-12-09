"""The boundary machinery on synthetic data with a planted effect, and without one."""
import numpy as np

from bcrit import analysis as A
from bcrit.data import from_arrays


def synthetic(effect=True, n_rois=4, runs=3, T=600, every=30, half=5, rng=0):
    """AR(1) series whose coefficient rises to 0.9 within `half` TRs of each boundary (if effect),
    and is 0.3 elsewhere."""
    rng = np.random.default_rng(rng)
    run_arrays, onsets = [], []
    for _ in range(runs):
        b = np.arange(every, T - every, every) + rng.integers(-5, 6, len(np.arange(every, T - every, every)))
        phi = np.full(T, 0.3)
        if effect:
            for x in b:
                phi[max(0, x - half):x + half] = 0.9
        X = np.zeros((n_rois, T))
        e = rng.standard_normal((n_rois, T))
        for t in range(1, T):
            X[:, t] = phi[t] * X[:, t - 1] + e[:, t]
        run_arrays.append(X)
        onsets.append(b)
    return from_arrays('synthetic', 2.0, run_arrays, onsets), half


def test_from_arrays_offsets_onsets_per_run():
    d, _ = synthetic()
    assert d.run_starts == [0, 600, 1200]
    assert d.event_bounds.min() < 600 and d.event_bounds.max() > 1200
    assert np.allclose(d.roi_ts[:, :600].mean(1), 0, atol=1e-9)


def test_windows_stay_inside_runs_and_do_not_overlap():
    d, half = synthetic()
    near, far = A.windows(d.event_bounds, d, half)
    edges = d.run_edges
    for s, e in near + far:
        assert e - s == 2 * half
        assert any(a <= s and e <= b for a, b in edges)
    nset = set(t for s, e in near for t in range(s, e))
    fset = set(t for s, e in far for t in range(s, e))
    assert not nset & fset


def test_planted_effect_is_found_and_beats_the_shift_null():
    d, half = synthetic(effect=True)
    res = A.contrast(d, d.event_bounds, half, order=1)
    assert np.all(res['delta'] > 0)
    null = A.null_deltas(d, d.event_bounds, 'shift', 30, half, 1, progress=False)
    p = A.p_greater(res['delta'], null)
    assert np.all(p < 0.1)


def test_no_effect_without_planting():
    d, half = synthetic(effect=False, rng=1)
    res = A.contrast(d, d.event_bounds, half, order=1)
    null = A.null_deltas(d, d.event_bounds, 'shift', 30, half, 1, progress=False)
    p = A.p_greater(res['delta'], null)
    assert np.median(p) > 0.1


def test_phase_randomisation_keeps_spectrum():
    d, _ = synthetic()
    pr = A.phase_randomise(d, 0)
    s, e = d.run_edges[0]
    a = np.abs(np.fft.rfft(d.roi_ts[0, s:e]))
    b = np.abs(np.fft.rfft(pr[0, s:e]))
    assert np.allclose(a / a.sum(), b / b.sum(), atol=1e-6)


def test_shift_keeps_count_per_run():
    d, _ = synthetic()
    sb = A.shift_bounds(d.event_bounds, d, 0)
    for s, e in d.run_edges:
        assert ((sb >= s) & (sb < e)).sum() == ((d.event_bounds >= s) & (d.event_bounds < e)).sum()


def test_lag_drops_bounds_pushed_out_of_run():
    d, _ = synthetic()
    lb = A.lag_bounds(np.array([598, 100]), d, 6.0)       # 3 TRs
    assert list(lb) == [103]


def test_boundary_response_removal_kills_evoked_mean():
    d, half = synthetic(effect=False)
    ts = d.roi_ts.copy()
    for b in d.event_bounds:
        ts[:, b:b + 3] += 2.0
    cleaned = A.remove_boundary_response(d, d.event_bounds, half, ts=ts)
    near, _ = A.windows(d.event_bounds, d, half)
    evoked = np.mean([cleaned[:, s:e] for s, e in near], 0)
    assert np.abs(evoked).max() < 0.3


def test_per_roi_bounds_are_accepted():
    d, half = synthetic()
    per = [d.event_bounds] * d.roi_ts.shape[0]
    a = A.contrast(d, per, half, 1)['delta']
    b = A.contrast(d, d.event_bounds, half, 1)['delta']
    assert np.allclose(a, b)


def test_fdr_is_monotone_and_bounded():
    q = A.fdr_bh(np.array([0.01, 0.04, 0.03, 0.5, np.nan]))
    assert np.isnan(q[-1]) and np.all(q[:-1] <= 1) and q[0] <= q[1]
