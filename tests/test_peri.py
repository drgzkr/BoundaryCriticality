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


def test_clean_modes_remove_what_they_say():
    rng = np.random.default_rng(0)
    L = 8
    t = np.arange(L)
    W = np.stack([np.stack([2.0 + 0.5 * t, np.where(t < 4, -1.0, 3.0)])])      # (1 roi, 2 windows, L)
    assert np.allclose(P.clean_windows(W, 'demean').mean(2), 0)
    assert np.allclose(P.clean_windows(W, 'detrend')[0, 0], 0)                  # a line is removed entirely
    assert np.allclose(P.clean_windows(W, 'step', step_pos=4)[0, 1], 0)         # a step is removed entirely
    assert np.allclose(P.clean_windows(W, 'step', step_pos=-1), P.clean_windows(W, 'demean'))


def test_cleaned_phi_matches_calc_db_on_cleaned_segments():
    d, half = synthetic(effect=True)
    st = P.offset_starts(d.event_bounds, d, 0, half)
    W = P._gather(d.roi_ts, st, 2 * half)
    for mode in ('detrend', 'step'):
        phi = P.phi1_windows(W, clean=mode, step_pos=half)
        C = P.clean_windows(W, mode, half)
        ref = d2.calc_db(list(C[0]), 1, d.tr, integration='grid')
        assert np.isclose(phi[0], ref.kern[0], atol=1e-10)


def test_contrast1_matches_analysis_contrast():
    d, half = synthetic(effect=True)
    a = A.contrast(d, d.event_bounds, half, 1, rng=0)
    for clean, demean in (('none', False), ('demean', True)):
        b = P.contrast1(d, d.event_bounds, half, clean=clean, rng=0)
        a = A.contrast(d, d.event_bounds, half, 1, rng=0, demean=demean)
        assert np.allclose(a['phi1_near'], b['phi1_near'], atol=1e-10)
        assert np.allclose(a['delta'], b['delta'], rtol=1e-3, atol=1e-5)


def test_step_removal_kills_a_planted_step_effect():
    # level steps at boundaries (random direction), white noise otherwise: raw near windows look persistent
    # after demeaning, but not once the step is removed
    rng = np.random.default_rng(1)
    T, n = 600, 5
    b = np.arange(30, T - 30, 30)
    lv = np.zeros(T)
    for x in b:
        lv[x:] += rng.choice([-2, 2])
    runs = [lv[None, :] * rng.choice([-1, 1], (n, 1)) + rng.standard_normal((n, T))]
    from bcrit.data import from_arrays
    d = from_arrays('steps', 2.0, runs, [b])
    dm = P.contrast1(d, d.event_bounds, 4, clean='demean')
    stp = P.contrast1(d, d.event_bounds, 4, clean='step')
    assert np.all(dm['phi1_near'] > dm['phi1_far'] + 0.2)
    assert np.all(np.abs(stp['phi1_near'] - stp['phi1_far']) < 0.15)


def test_phase_stat():
    offs = np.arange(-8, 9)
    c = np.where(np.abs(offs) <= 1, 5.0, 1.0)
    s, p = P.phase_stat(c, offs, (-1, 1), null=np.random.default_rng(0).normal(1, 0.1, (99, len(offs))))
    assert np.isclose(s, 4.0) and p <= 0.02


def test_subject_summary_and_sign_flip(tmp_path):
    from bcrit import subjects as S
    d, half = synthetic(effect=True, n_rois=14)
    nets = np.repeat(['Vis', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'Default'], 2)
    d.labels = np.array([f'7Networks_LH_{n}_{k}' for k, n in enumerate(nets)])
    out = S.summarise(d, {'A': d.event_bounds}, half=4, offsets=np.arange(-6, 7), n_null=5)
    r = out['A']
    assert set(f'delta_{c}' for c in P.CLEAN_MODES) <= set(r)
    assert r['phi_none'].shape == (13,) and r['rss'].shape == (13,)
    assert r['phi_none'][6] > 0.2                       # planted persistence at the boundary, beyond the null
    m, p, n = S.sign_flip(np.array([1.0, 1.2, 0.9, 1.1, 1.05, 0.95, 1.0, 1.1]))
    assert m > 0.9 and p < 0.02 and n == 8
    m, p, n = S.sign_flip(np.random.default_rng(0).normal(0, 1, (12, 3)))
    assert np.all(p > 0.01)


def test_discover_subject_files(tmp_path):
    from bcrit.data import discover_subject_files
    for rel in ('hyperaligned/sub-01_movie_run-1_hyperaligned.nii', 'hyperaligned/sub-01_movie_run-2_hyperaligned.nii',
                'non_hyperaligned/waligned_sub-02_ses-movie_task-movie_run-1_space-T1w_desc-unsmDenoised_bold.nii',
                'loo_averages/hyperaligned/hyperaligned_sub-01_movie_run-1_loo-avg.nii', 'notes.txt', 'sub-03.nii'):
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text('x')
    rows = discover_subject_files(tmp_path)
    got = {(r['flavour'], r['subject'], r['run']) for r in rows}
    assert got == {('hyper', 'sub-01', 1), ('hyper', 'sub-01', 2), ('native', 'sub-02', 1), ('hyper_loo', 'sub-01', 1)}
