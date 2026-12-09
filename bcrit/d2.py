"""Proximity to criticality, d_b, from a univariate time series.

A Python port of `src/` in https://github.com/sam-sooter/prox_crit_toolkit (MATLAB, CC BY-NC 4.0),
the code accompanying Sooter, Fontenele, Barreiro, Ly, Hengen and Shew (2026), "Defining and
measuring proximity to criticality based on univariate time series", PNAS 123(44), e2526984123.
This file is an adaptation of that code and is under the same licence.

Each function names the MATLAB function it ports. Behaviour is kept the same where possible; the
places where it cannot be identical are marked PORT NOTE. For b = 2 the port reproduces the d2 values
and error bars that MATLAB stored in the toolkit's demo live script (mouse V1, full session and
WAKE/NREM/REM) to the printed precision; tests/test_matlab_reference.py reruns that comparison when the
toolkit's demo data are available. Not ported: the quality-control plot and the parallel option.

Conventions, as in the original:
    kern     AR history kernel, kern[t-1] multiplies x[n-t]  (t = 1..order)
    b        which critical manifold: 2 gives d2, 4 gives d4, ... (b <= 2*order)
    deltaT   time between samples, in seconds; d_b is returned in bits per second
"""
import warnings
from dataclasses import dataclass
from math import comb

import numpy as np
from scipy import integrate, optimize

LOG2E = np.log2(np.e)


# --------------------------------------------------------------------------------------------------
# Fitting (yw_ar.m, mle_ar.m)
# --------------------------------------------------------------------------------------------------
def _as_segments(x):
    """A single series or a list of segments, as a list of 1-D float arrays. A flat list of numbers is
    one series, as a numeric vector is in MATLAB; segments are a list of sequences (a cell array there)."""
    if isinstance(x, (list, tuple)) and len(x) and all(np.ndim(s) > 0 for s in x):
        return [np.asarray(s, float).ravel() for s in x]
    return [np.asarray(x, float).ravel()]


def zscore_segments(segs):
    """z-score all segments with the mean and SD of their concatenation (calc_db.m, 'z-score').
    MATLAB std uses N-1, so ddof=1 here."""
    tot = np.concatenate(segs)
    mu, sd = tot.mean(), tot.std(ddof=1)
    return [(s - mu) / sd for s in segs]


def yw_ar(segs, order):
    """Yule-Walker AR fit (yw_ar.m). Autocovariance is pooled over segments, and the lag-0 value is
    taken as 1 because the input is z-scored."""
    gamma = np.zeros(order)
    for lag in range(1, order + 1):
        num, cnt = 0.0, 0
        for s in segs:
            if len(s) > lag:
                num += float(np.dot(s[:-lag], s[lag:]))
                cnt += len(s) - lag
        if cnt == 0:
            raise ValueError(f'no segment is longer than lag {lag}; lower the AR order or lengthen windows')
        gamma[lag - 1] = num / cnt
    G = np.ones((order, order))
    for i in range(order):
        for j in range(i + 1, order):
            G[i, j] = G[j, i] = gamma[j - i - 1]
    kern = np.linalg.solve(G, gamma)
    v = 1 - gamma @ kern
    sigma = np.sqrt(v) if v > 0 else np.nan     # MATLAB would return a complex value here
    return kern, sigma


def _design(segs, order):
    """Rows: every sample of every segment, with its history (most recent first), zero-padded at the
    start of each segment as in mle_ar.m."""
    X, Y = [], []
    for s in segs:
        for j in range(len(s)):
            hist = s[max(0, j - order):j][::-1]
            row = np.zeros(order)
            row[:len(hist)] = hist
            X.append(row)
            Y.append(s[j])
    return np.asarray(X), np.asarray(Y)


def mle_ar(segs, order):
    """Maximum-likelihood (least-squares) AR fit with the Hessian of the log-likelihood (mle_ar.m)."""
    X, Y = _design(segs, order)
    T = len(Y)
    kern = np.linalg.solve(X.T @ X, X.T @ Y)
    r = Y - X @ kern
    sigma = np.sqrt(np.mean(r ** 2))
    A = np.sum(r ** 2)
    B = X.T @ r
    H = T * (2 * np.outer(B, B) / A ** 2 - (X.T @ X) / A)
    return kern, sigma, H


# --------------------------------------------------------------------------------------------------
# Helpers (calc_db.m, helper section)
# --------------------------------------------------------------------------------------------------
def _ar_roots(kern):
    return np.roots(np.r_[np.asarray(kern, float)[::-1], -1.0])


def explosive(kern, err=1e-2):
    """True if any root of the AR polynomial lies inside the unit circle, with tolerance err. A kernel
    of zeros has no roots and is not explosive (MATLAB: min([]) < x is empty, which counts as false)."""
    r = _ar_roots(kern)
    return bool(r.size) and np.min(np.abs(r)) < 1 - err


def kern_w(kern, w):
    """Fourier transform of the kernel: sum_t kern_t exp(-i w t) (get_kernw)."""
    t = np.arange(1, len(kern) + 1)
    return np.exp(-1j * np.multiply.outer(w, t)) @ np.asarray(kern, float)


def _g(kern, w):
    return np.abs(1 - kern_w(kern, w)) ** 2


# Integration. MATLAB uses integral() over [-pi, pi] with AbsTol 1e-10. Both integrands are even in w,
# so here it is twice the integral over [0, pi].
# PORT NOTE: 'quad' (scipy QUADPACK) is the faithful option. 'grid' is a fixed Gauss-Legendre rule,
# much faster, for null distributions; tests/test_d2.py checks the two agree.
_GL_X, _GL_W = np.polynomial.legendre.leggauss(400)
_GL_X = (_GL_X + 1) * np.pi / 2
_GL_W = _GL_W * np.pi / 2


def _integrate_even(f, method):
    if method == 'grid':
        return 2 * np.sum(_GL_W * f(_GL_X))
    val, _ = integrate.quad(f, 0, np.pi, epsabs=1e-10, limit=200)
    return 2 * val


def sigma_c(kern, kernc, method='quad'):
    """Noise SD of the critical model that minimises the KL rate for these kernels (get_sigmac)."""
    f = lambda w: _g(kernc, w) / _g(kern, w) / (2 * np.pi)
    return np.sqrt(_integrate_even(f, method))


def klr(kern, kernc_full, method='quad'):
    """KL divergence rate (nats per step) between the AR model `kern` and the critical model
    `kernc_full`, with the critical noise SD at its optimum (get_klr_b, after the lift)."""
    sc2 = sigma_c(kern, kernc_full, method) ** 2

    def f(w):
        g, gc = _g(kern, w), _g(kernc_full, w)
        return (np.log(sc2 * g / gc) + gc / (sc2 * g) - 1) / (4 * np.pi)
    return _integrate_even(f, method)


def beta_lift(reduc, b):
    """Full kernel on the critical manifold M_b from its first n - b/2 entries (beta_lift)."""
    reduc = np.asarray(reduc, float).ravel()
    m = b // 2
    n = len(reduc) + m
    lags = np.arange(n - m + 1, n + 1, dtype=float)
    A = np.vstack([lags ** i for i in range(m)])
    rhs = np.zeros(m)
    rhs[0] = 1 - reduc.sum()
    t = np.arange(1, len(reduc) + 1, dtype=float)
    for i in range(1, m):
        rhs[i] = -(t ** i) @ reduc
    return np.r_[reduc, np.linalg.solve(A, rhs)]


def beta_project(kernc, b):
    """Reduced kernel: the first n - b/2 entries (beta_project)."""
    kernc = np.asarray(kernc, float).ravel()
    if b // 2 > len(kernc):
        raise ValueError('b is too large for this model order')
    return kernc[:len(kernc) - b // 2]


def calc_dbv1(kern, b):
    """Closest kernel on M_b in L2 distance; the starting point for the KL minimisation (calc_dbv1.m).
    PORT NOTE: MATLAB solves the least-squares problem with a QR decomposition; lstsq gives the same
    solution when the columns are independent, which they are by construction."""
    kern = np.asarray(kern, float).ravel()
    m = b // 2 - 1
    order = len(kern)
    x = np.zeros((order, order - m))
    for k in range(m + 1, order + 1):
        for t in range(1, k + 1):
            x[t - 1, k - m - 1] = comb(k, t) * (-1) ** (t + 1)
    X = (x - x[:, [0]])[:, 1:]
    bhat = kern - x[:, 0]
    if X.shape[1]:
        v = np.linalg.lstsq(X, bhat, rcond=None)[0]
        kernc = x[:, 0] + X @ v
    else:
        kernc = x[:, 0].copy()
    return np.sqrt(np.sum((kern - kernc) ** 2)), kernc


# --------------------------------------------------------------------------------------------------
# Minimisation (minimize_klr_b)
# --------------------------------------------------------------------------------------------------
CONSTRAINT_TOL = 0.0       # constraint on the free roots: |root| >= 1 - CONSTRAINT_TOL
_PLACEHOLDER = 1e6         # objective value used where the KL integral is not finite


def _free_roots(kernc, b):
    """Roots of the AR polynomial of a kernel on M_b, without the b/2-fold root at z = 1 that every
    point on M_b has by construction. Numerically that repeated root drifts off the unit circle
    (by about 1e-8 for b = 4 and 1e-6 for b = 6), so it is divided out exactly before testing."""
    P = np.r_[np.asarray(kernc, float)[::-1], -1.0]
    q, _ = np.polydiv(P, np.poly(np.ones(b // 2)))
    q = np.trim_zeros(np.atleast_1d(q), 'f')
    return np.roots(q) if q.size > 1 else np.array([])


def minimize_klr_b(kern, b, method='quad', return_info=False):
    """Minimum KL rate (nats per step) from `kern` to M_b. Returns (db, kernc, ok), plus a dict with the
    optimiser's own success flag and message if return_info.

    PORT NOTE: MATLAB uses fmincon (SQP) with the constraint min |root| >= 1 and ConstraintTolerance
    0.01. This uses scipy SLSQP. The forced root at z = 1 is divided out and only the other roots are
    constrained, to |root| >= 1. With the forced root included, the constraint could never be met for
    b >= 4, because that repeated root drifts numerically inside the unit circle (an independent
    review on 9 December 2026 found SLSQP failing on every kernel tested at b = 6); fmincon's 0.01
    tolerance hides this in MATLAB. The constraint is not relaxed by 0.01 here: fmincon's tolerance
    only decides when a point is accepted, and relaxing the constraint itself moves the optimum when it
    binds (by up to 11% at b = 2 in a check on random kernels). For b = 2 the result equals the
    previous port and MATLAB's stored demo output. A result equal to the placeholder used for
    non-finite integrals counts as a failure."""
    kern = np.asarray(kern, float).ravel()
    n, m = len(kern), b // 2
    info = dict(success=True, message='')
    out = lambda db, kc, ok: (db, kc, ok, info) if return_info else (db, kc, ok)
    if n < m:
        return out(np.nan, None, False)
    if n == m:
        kernc = beta_lift([], b)
        return out(klr(kern, kernc, method), kernc, True)

    def objective(r):
        v = klr(kern, beta_lift(r, b), method)
        return v if np.isfinite(v) else _PLACEHOLDER

    def constraint(r):
        fr = _free_roots(beta_lift(r, b), b)
        return (np.min(np.abs(fr)) if fr.size else np.inf) - (1 - CONSTRAINT_TOL)

    _, cme = calc_dbv1(kern, b)
    x0 = beta_project(cme, b)
    res = optimize.minimize(objective, x0, method='SLSQP',
                            constraints=[{'type': 'ineq', 'fun': constraint}],
                            options={'maxiter': 1000, 'ftol': 1e-12})
    info.update(success=bool(res.success), message=str(res.message))
    kernc = beta_lift(res.x, b)
    if not np.isfinite(res.fun) or res.fun >= _PLACEHOLDER or explosive(kernc):
        return out(np.nan, kernc, False)
    return out(float(res.fun), kernc, True)


# --------------------------------------------------------------------------------------------------
# Main entry point (calc_db.m)
# --------------------------------------------------------------------------------------------------
@dataclass
class D2Result:
    db: float            # proximity to criticality of type b, bits per second (lower = closer)
    sddb: float          # error bar (NaN unless error bars were asked for, with MaxLikelihood)
    kern: np.ndarray     # best-fit AR kernel
    sigma: float         # best-fit noise SD
    H: object            # Hessian of the log-likelihood (MaxLikelihood only)
    kernc: object        # closest kernel on M_b
    ok: bool             # False where calc_db.m sets exit_status = 1
    opt_success: bool = True   # the optimiser's own convergence flag (MATLAB does not check it)


def calc_db(x, order, deltaT, b=2, fit_method='YuleWalker', with_err_bars=False, integration='quad'):
    """d_b for a time series or a list of segments (calc_db.m).

    x            one series, or a list of segments; one AR model is fitted across all segments
    order        AR model order
    deltaT       seconds between samples (the TR for fMRI)
    b            2 for d2
    fit_method   'YuleWalker' (default, as in MATLAB) or 'MaxLikelihood' (needed for error bars)
    integration  'quad' (faithful) or 'grid' (fast, for nulls)
    """
    segs = zscore_segments(_as_segments(x))
    if fit_method == 'MaxLikelihood':
        kern, sigma, H = mle_ar(segs, order)
    elif fit_method == 'YuleWalker':
        kern, sigma = yw_ar(segs, order)
        H = np.nan
    else:
        raise ValueError("fit_method must be 'YuleWalker' or 'MaxLikelihood'")

    if explosive(kern):
        return D2Result(np.nan, np.nan, kern, sigma, H, None, False)

    db, kernc, ok, info = minimize_klr_b(kern, b, integration, return_info=True)
    db = LOG2E / deltaT * db

    sddb = np.nan
    if with_err_bars:
        if fit_method != 'MaxLikelihood':
            # as in calc_db.m: d_b is returned, without error bars, and the call is flagged
            warnings.warn('error bars need fit_method="MaxLikelihood"; returning d_b without them')
            return D2Result(float(db), np.nan, kern, float(sigma), H, kernc, False, info['success'])
        step = 1e-3
        while any(explosive(kern + step * np.eye(order)[j]) for j in range(order)):
            step /= 10
        grad = np.zeros(order)
        for j in range(order):
            nd, _, okj = minimize_klr_b(kern + step * np.eye(order)[j], b, integration)
            ok = ok and okj
            grad[j] = (LOG2E / deltaT * nd - db) / step
        sddb = float(np.sqrt(-grad @ np.linalg.inv(H) @ grad))

    return D2Result(float(db), sddb, kern, float(sigma), H, kernc, bool(ok), info['success'])


def simulate_ar(kern, T, sigma=1.0, rng=None, burn=500):
    """Simulate an AR process (runAR in demo_crit_db.m, plus a burn-in)."""
    rng = np.random.default_rng(rng)
    kern = np.asarray(kern, float)
    n = len(kern)
    x = np.zeros(T + burn + n)
    e = rng.standard_normal(len(x)) * sigma
    for t in range(n, len(x)):
        x[t] = kern @ x[t - n:t][::-1] + e[t]
    return x[n + burn:]
