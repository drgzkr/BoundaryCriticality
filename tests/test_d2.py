"""Internal checks of the d2 port. These do not establish equivalence with the MATLAB code."""
import numpy as np
import pytest

from bcrit import d2


def test_beta_lift_is_on_manifold():
    rng = np.random.default_rng(0)
    for b in (2, 4):
        for n in range(b // 2, 6):
            reduc = rng.normal(0, 0.2, n - b // 2)
            k = d2.beta_lift(reduc, b)
            assert len(k) == n
            assert np.isclose(k.sum(), 1)                     # first constraint: 1 - sum(kern) = 0
            assert np.allclose(d2.beta_project(k, b), reduc)


def test_calc_dbv1_lands_on_manifold():
    k = np.array([0.5, 0.2, 0.1])
    _, kc = d2.calc_dbv1(k, 2)
    assert np.isclose(kc.sum(), 1)


def test_near_critical_ar1_is_closer_than_far():
    # an AR(1) very close to the random walk is close to M_2
    near = d2.minimize_klr_b(np.array([0.999]), 2)[0]
    far = d2.minimize_klr_b(np.array([0.5]), 2)[0]
    assert 0 <= near < far


def test_d2_orders_ar1_by_distance_to_criticality():
    vals = []
    for phi in (0.3, 0.7, 0.95):
        x = d2.simulate_ar([phi], 20000, rng=1)
        vals.append(d2.calc_db(x, order=1, deltaT=1.0, b=2).db)
    assert vals[0] > vals[1] > vals[2] > 0


def test_yw_and_mle_agree_on_long_series():
    x = d2.simulate_ar([0.6, 0.2, -0.1], 50000, rng=2)
    segs = d2.zscore_segments([x])
    k1, _ = d2.yw_ar(segs, 3)
    k2, _, _ = d2.mle_ar(segs, 3)
    assert np.allclose(k1, k2, atol=0.01)
    assert np.allclose(k1, [0.6, 0.2, -0.1], atol=0.03)


def test_grid_integration_matches_quad():
    for kern in ([0.5], [0.6, 0.2, -0.1], [0.9, -0.2]):
        for b in (2,):
            q = d2.minimize_klr_b(np.array(kern), b, 'quad')[0]
            g = d2.minimize_klr_b(np.array(kern), b, 'grid')[0]
            assert np.isclose(q, g, rtol=1e-3, atol=1e-5)


def test_segments_pool_like_one_series():
    x = d2.simulate_ar([0.7, 0.1], 40000, rng=3)
    whole = d2.calc_db(x, 2, 1.0).db
    parts = d2.calc_db(list(np.split(x, 40)), 2, 1.0).db
    assert np.isclose(whole, parts, rtol=0.05)


def test_units_scale_with_deltaT():
    x = d2.simulate_ar([0.7], 20000, rng=4)
    a = d2.calc_db(x, 1, 1.0).db
    b = d2.calc_db(x, 1, 2.0).db
    assert np.isclose(a, 2 * b)


def test_error_bars_need_mle():
    x = d2.simulate_ar([0.7, 0.1], 5000, rng=5)
    with pytest.warns(UserWarning):                  # as in calc_db.m: d_b returned, flagged, no error bars
        r = d2.calc_db(x, 2, 1.0, with_err_bars=True)
    assert np.isfinite(r.db) and np.isnan(r.sddb) and not r.ok
    r = d2.calc_db(x, 2, 1.0, fit_method='MaxLikelihood', with_err_bars=True)
    assert r.ok and np.isfinite(r.sddb) and r.sddb > 0


def test_explosive_detection():
    assert d2.explosive([1.1])
    assert not d2.explosive([0.5])
    assert not d2.explosive([1.0])          # a critical model has a root on the unit circle


def test_zero_kernel_is_not_explosive():
    assert not d2.explosive([0.0, 0.0])


def test_flat_list_is_one_series():
    x = list(d2.simulate_ar([0.6], 3000, rng=7))
    assert np.isclose(d2.calc_db(x, 1, 1.0).db, d2.calc_db(np.array(x), 1, 1.0).db)


def test_free_roots_drop_the_forced_root():
    rng = np.random.default_rng(0)
    for b in (2, 4, 6):
        k = d2.beta_lift(rng.normal(0, 0.1, 6 - b // 2), b)
        assert len(d2._free_roots(k, b)) == len(k) - b // 2


@pytest.mark.parametrize('b', [4, 6])
def test_higher_manifolds_converge(b):
    rng = np.random.default_rng(b)
    done = 0
    while done < 8:
        k = rng.normal(0, 0.3, 5)
        if d2.explosive(k):
            continue
        db, kc, ok, info = d2.minimize_klr_b(k, b, 'grid', return_info=True)
        assert ok and np.isfinite(db) and db < d2._PLACEHOLDER and info['success'], info
        done += 1


def test_placeholder_is_never_returned_as_a_value(monkeypatch):
    monkeypatch.setattr(d2, 'klr', lambda *a, **k: np.inf)
    db, _, ok = d2.minimize_klr_b(np.array([0.5, 0.2]), 2, 'grid')
    assert np.isnan(db) and not ok
