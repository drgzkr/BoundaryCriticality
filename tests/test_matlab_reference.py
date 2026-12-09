"""The port against the values MATLAB stored in the toolkit's demo live script (demo.mlx, section 2).

Needs the toolkit's demo recording, which is not in this repository (CC BY-NC; from Senzai et al.,
2019). Set BCRIT_YMV15 to the path of demo/ephys_data/YMV15.mat from
https://github.com/sam-sooter/prox_crit_toolkit, otherwise these tests are skipped.
Settings as in the demo: 40 ms bins, AR order 5, b = 2, maximum likelihood, error bars.
"""
import os

import numpy as np
import pytest

from bcrit import d2

PATH = os.environ.get('BCRIT_YMV15')
pytestmark = pytest.mark.skipif(not PATH or not os.path.exists(PATH), reason='set BCRIT_YMV15 to YMV15.mat')

# printed by MATLAB in demo.mlx: d2 +- error bar, bits/s (5 significant figures)
MATLAB = {'session': (1.7122, 0.0081069), 'WAKE': (1.0092, 0.015695), 'NREM': (2.5523, 0.0149),
          'REM': (1.4795, 0.032053)}


def histc(st, t1, t2, dt):
    """MATLAB histc(st, t1:dt:t2): left-closed bins, and a last bin that counts exact matches only."""
    n = int(np.floor((t2 - t1) / dt + 1e-10))
    bins = t1 + np.arange(n + 1) * dt
    idx = np.searchsorted(bins, st, side='right') - 1
    c = np.zeros(len(bins))
    ok = (idx >= 0) & (idx < len(bins) - 1)
    np.add.at(c, idx[ok], 1)
    c[-1] = np.sum(st == bins[-1])
    return c


@pytest.fixture(scope='module')
def rec():
    import scipy.io
    return scipy.io.loadmat(PATH)


@pytest.mark.parametrize('case', list(MATLAB))
def test_demo_values(rec, case):
    st = np.sort(np.asarray(rec['st'], float).ravel())
    dt = 0.04
    if case == 'session':
        x = histc(st, st.min(), st.max(), dt)
    else:
        x = [histc(st, a, b, dt) for a, b in np.asarray(rec[case], float)]
    r = d2.calc_db(x, 5, dt, b=2, fit_method='MaxLikelihood', with_err_bars=True)
    db, sd = MATLAB[case]
    # agreement to the printed precision, allowing one unit in the last printed digit
    assert abs(r.db - db) <= 1.5e-4 * max(1, abs(db))
    assert abs(r.sddb - sd) <= 2e-3 * sd
