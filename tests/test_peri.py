"""Peri-boundary profiles, variance, global components and co-fluctuation."""
import numpy as np

from bcrit import analysis as A, d2, peri as P
from test_analysis import synthetic


def test_vectorised_order1_matches_calc_db():
    d, half = synthetic(effect=True)
    st = P.offset_starts(d.event_bounds, d, 0, half)
    W = P._gather(d.roi_ts, st, 2 * half)
    for demean in (False, True):
        phi = P.phi1_windows(W, demean)
        d2v = P.d2_order1(phi, d.tr)
        for r in range(d.roi_ts.shape[0]):
            segs = [d.roi_ts[r, s:s + 2 * half] for s in st]
            if demean:
                segs = [x - x.mean() for x in segs]
            ref = d2.calc_db(segs, 1, d.tr, integration='grid')
            assert np.isclose(phi[r], ref.kern[0], atol=1e-10)
            assert np.isclose(d2v[r], ref.db, rtol=1e-4)


def test_profile_finds_planted_persistence_at_the_boundary():
    d, half = synthetic(effect=True)           # phi 0.9 within half TRs of each boundary, 0.3 elsewhere
    offs = np.arange(-12, 13, 2)
    p = P.profile(d, d.event_bounds, offs, 2)
    m = np.nanmedian(p['phi1'], 1)
    assert m[offs == 0][0] > m[offs == -12][0] + 0.2
    assert m[offs == 0][0] > m[offs == 12][0] + 0.2


def test_stay_within_keeps_windows_off_neighbouring_boundaries():
    d, _ = synthetic()
    b = np.unique(d.event_bounds)
    for k in (4, 8, -4, -8):
        for s in P.offset_starts(b, d, k, 2):
            inside = b[(b > s) & (b < s + 4)]
            assert len(inside) <= 1
            if k > 0:
                assert not np.any((b > s - k + 2) & (b < s + 4) & (b != s - k + 2))


def test_pre_post_sign_and_null():
    offs = np.arange(-5, 6)
    prof = np.where(offs < 0, 1.0, 0.0)
    s, p = P.pre_post(prof, offs, np.random.default_rng(0).normal(0, 0.05, (99, len(offs))))
    assert np.isclose(s, 1.0) and p <= 0.02


def test_remove_pc1_removes_a_planted_global_flip():
    rng = np.random.default_rng(0)
    T, n = 600, 20
    flip = np.repeat(rng.choice([-1, 1], T // 30), 30).astype(float)
    load = rng.choice([-1, 1], n)[:, None]
    runs = [load * flip[None, :] * 2 + rng.standard_normal((n, T))]
    from bcrit.data import from_arrays
    d = from_arrays('flip', 2.0, runs)
    cleaned = P.remove_global(d, 'pc1')
    r_before = abs(np.corrcoef(d.roi_ts[0], flip)[0, 1])
    r_after = abs(np.corrcoef(cleaned[0], flip)[0, 1])
    assert r_before > 0.7 and r_after < 0.2


def test_cofluctuation_rss_matches_explicit_edges():
    d, _ = synthetic(n_rois=5)
    E, rss, names = P.cofluctuation(d)
    Z = d.roi_ts[d.valid]
    t = 37
    edges = [Z[i, t] * Z[j, t] for i in range(len(Z)) for j in range(i + 1, len(Z))]
    assert np.isclose(rss[t], np.sqrt(np.sum(np.square(edges))))


def test_fc_near_far_shapes():
    d, half = synthetic(n_rois=6)
    d.labels = np.array([f'7Networks_LH_{n}_{i}' for i, n in enumerate(['Vis', 'Vis', 'Default', 'Default', 'Cont', 'Cont'])])
    diff, fn, ff, names = P.fc_near_far(d, d.event_bounds, half)
    assert diff.shape == (3, 3) and names == ['Vis', 'Default', 'Cont']
    null = P.fc_near_far_null(d, d.event_bounds, half, 3)
    assert null.shape == (3, 3, 3)
