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


def test_two_sided_p_catches_both_directions():
    null = np.random.default_rng(0).normal(0, 1, (999, 3))
    obs = np.array([5.0, -5.0, 0.0])
    p = A.p_two_sided(obs, null)
    assert p[0] < 0.01 and p[1] < 0.01 and p[2] > 0.5
    assert np.all(A.p_greater(obs, null)[1] > 0.99)          # the one-sided test misses the negative one


def test_group_test_two_sided():
    rng = np.random.default_rng(1)
    null = rng.normal(0, 0.01, (200, 50))
    obs, p, _ = A.group_test(np.full(50, -0.05), null)
    assert obs == -0.05 and p < 0.02


def test_common_half_serves_every_boundary_set():
    d, _ = synthetic(T=600, every=30)
    dense = np.sort(np.r_[d.event_bounds, d.event_bounds + 8])      # shorter intervals
    h = A.common_half([d.event_bounds, dense], d, 5, min_windows=10)
    assert h >= 1
    for b in (d.event_bounds, dense):
        near, far = A.windows(b, d, h)
        assert min(len(near), len(far)) >= 10
    assert h <= A.largest_half(d.event_bounds, d, 5, 10)


def test_interval_lengths_far_subset():
    d, half = synthetic()
    all_len, far_len = A.interval_lengths(d.event_bounds, d, half)
    near, far = A.windows(d.event_bounds, d, half)
    assert len(far_len) == len(far) and far_len.min() >= 4 * half


def test_event_lag_default_respects_dataset():
    d, _ = synthetic()
    b0, lag0 = A.event_bounds_in_brain_time(d)
    assert lag0 == A.DEFAULT_LAG_S
    d.meta['event_lag_included_s'] = 4.5
    b1, lag1 = A.event_bounds_in_brain_time(d)
    assert lag1 == 0 and np.array_equal(b1, np.unique(d.event_bounds))
    b2, lag2 = A.event_bounds_in_brain_time(d, lag_s=2.0)
    assert lag2 == 2.0


def test_onset_offset():
    tsv = np.array([10, 30, 55, 80])
    assert A.onset_offset(tsv + 2, tsv) == 2


def test_phi1_tracks_planted_autocorrelation():
    d, half = synthetic(effect=True)
    res = A.contrast(d, d.event_bounds, half, order=1)
    assert np.all(res['phi1_near'] > res['phi1_far'] + 0.2)      # planted: 0.9 near, 0.3 far


def test_demean_removes_level_differences_between_windows():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.standard_normal(6) + lvl for lvl in rng.normal(0, 3, 80)])
    wins = [(i, i + 6) for i in range(0, len(x), 6)]
    raw = A.d2_of_windows(x, wins, 1, 2.0)
    dm = A.d2_of_windows(x, wins, 1, 2.0, demean=True)
    assert raw < dm          # level offsets look like slow fluctuation unless removed


def test_window_sweep_rows():
    d, _ = synthetic()
    rows = A.window_sweep(d, {'A': d.event_bounds}, halves=(2, 3), order=1, n_null=5, progress=False,
                          min_windows=10)
    assert len(rows) == 4 and all('p_shift' in r for r in rows)
