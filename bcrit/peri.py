"""Peri-boundary profiles: persistence (d2 at AR order 1), variance and co-fluctuation as a function of
time relative to boundaries.

Where analysis.py asks "near versus far", this asks "how does it change from before a boundary to
after it". Critical slowing down predicts persistence and variance rising before a transition and
falling after it; a jump-then-settle picture predicts a change at the boundary and fast relaxation
after. Everything here is vectorised over ROIs and windows, so shift nulls with hundreds of
permutations are cheap.

Order 1 only for d2: for z-scored data the Yule-Walker AR(1) coefficient is the pooled lag-1
autocorrelation, and d2 is a fixed decreasing function of it (computed with d2.klr, tabulated).
tests/test_peri.py checks this against d2.calc_db on the same windows.
"""
import numpy as np
from scipy.stats import zscore

from . import d2 as _d2
from .analysis import shift_bounds

# --------------------------------------------------------------------------------------------------
# d2 at order 1 as a function of phi
# --------------------------------------------------------------------------------------------------
_PHI = np.linspace(-0.995, 0.995, 3981)
_KLR = None


def d2_order1(phi, tr):
    """d2 (bits/s) of an AR(1) model with coefficient phi, as calc_db computes it (b = 2). NaN outside
    the stable range that calc_db accepts."""
    global _KLR
    if _KLR is None:
        _KLR = np.array([_d2.klr(np.array([p]), np.array([1.0]), 'grid') for p in _PHI])
    phi = np.asarray(phi, float)
    out = _d2.LOG2E / tr * np.interp(phi, _PHI, _KLR)
    return np.where(np.abs(phi) <= _PHI[-1], out, np.nan)


# --------------------------------------------------------------------------------------------------
# Windows at an offset from each boundary
# --------------------------------------------------------------------------------------------------
def offset_starts(bounds, data, offset, half, stay_within=True):
    """Start TRs of windows [b + offset - half, b + offset + half) for every boundary b, kept inside
    the boundary's run. With stay_within, a window at a positive offset may not reach the next
    boundary and one at a negative offset may not reach back to the previous one, so each window
    belongs to the time just after (or just before) its own boundary."""
    b = np.unique(np.asarray(bounds, int))
    starts = []
    for rs, re_ in data.run_edges:
        rb = b[(b >= rs) & (b < re_)]
        prev = np.r_[rs - 10 ** 6, rb[:-1]]
        nxt = np.r_[rb[1:], re_ + 10 ** 6]
        s = rb + offset - half
        e = s + 2 * half
        ok = (s >= rs) & (e <= re_)
        if stay_within:
            if offset > 0:
                ok &= e <= nxt
            elif offset < 0:
                ok &= s >= prev + 1
        starts.append(s[ok])
    return np.concatenate(starts) if starts else np.array([], int)


def _gather(ts, starts, L):
    """(n_rois, n_windows, L) array of the windows."""
    idx = starts[:, None] + np.arange(L)[None, :]
    return ts[:, idx]


CLEAN_MODES = ('none', 'demean', 'detrend', 'step')


def clean_windows(W, mode='none', step_pos=None):
    """Remove slow structure from every window before fitting. W is (n_rois, n_win, L).
    'none'     as the original code (all windows z-scored together)
    'demean'   each window's own mean
    'detrend'  each window's own straight line
    'step'     the mean on each side of step_pos separately (a level step at that index); windows where
               step_pos is outside 1..L-1 are only demeaned. step_pos is one index for all windows or one
               per window.
    Every option removes the same number of degrees of freedom from near and far windows when called
    the same way on both, so the small-sample bias it introduces is the same on both sides."""
    if mode in (None, 'none'):
        return W
    L = W.shape[2]
    if mode == 'demean':
        return W - W.mean(2, keepdims=True)
    if mode == 'detrend':
        t = np.arange(L) - (L - 1) / 2
        slope = (W * t).sum(2, keepdims=True) / (t ** 2).sum()
        return W - W.mean(2, keepdims=True) - slope * t
    if mode == 'step':
        pos = np.broadcast_to(np.asarray(step_pos if step_pos is not None else -1), (W.shape[1],))
        out = W - W.mean(2, keepdims=True)
        idx = np.arange(L)
        for p in np.unique(pos):
            if 0 < p < L:
                sel = pos == p
                left, right = W[:, sel, :p], W[:, sel, p:]
                out[:, sel, :p] = left - left.mean(2, keepdims=True)
                out[:, sel, p:] = right - right.mean(2, keepdims=True)
        return out
    raise ValueError(f'mode must be one of {CLEAN_MODES}')


def phi1_windows(W, demean=False, clean=None, step_pos=None):
    """Pooled lag-1 Yule-Walker coefficient per ROI from windows W (n_rois, n_win, L), as yw_ar computes
    it after calc_db's joint z-scoring, with optional cleaning of each window first (clean_windows;
    demean=True is the same as clean='demean')."""
    W = clean_windows(W, clean if clean is not None else ('demean' if demean else 'none'), step_pos)
    flat = W.reshape(W.shape[0], -1)
    mu = flat.mean(1)[:, None, None]
    sd = flat.std(1, ddof=1)[:, None, None]
    Z = (W - mu) / sd
    return (Z[:, :, :-1] * Z[:, :, 1:]).sum((1, 2)) / (W.shape[1] * (W.shape[2] - 1))


# --------------------------------------------------------------------------------------------------
# Profiles
# --------------------------------------------------------------------------------------------------
def profile(data, bounds, offsets, half, ts=None, demean=False, stay_within=True, rois=None, clean=None):
    """Per offset and ROI: phi1 and d2 (order 1), the mean level of the windows (the boundary-locked
    response), the variance within windows (each window around its own mean), and the variance of the
    window means (between windows). Also the number of windows per offset. With clean='step', the step
    is removed at the boundary's position in each window (half - offset), where it falls inside."""
    ts = data.roi_ts if ts is None else ts
    rois = np.where(data.valid)[0] if rois is None else np.asarray(rois)
    X = ts[rois]
    L = 2 * half
    keys = ('phi1', 'd2', 'level', 'var_within', 'var_between')
    out = {k: np.full((len(offsets), len(rois)), np.nan) for k in keys}
    out['n'] = np.zeros(len(offsets), int)
    for i, k in enumerate(offsets):
        st = offset_starts(bounds, data, k, half, stay_within)
        out['n'][i] = len(st)
        if len(st) < 3:
            continue
        W = _gather(X, st, L)
        out['phi1'][i] = phi1_windows(W, demean, clean, step_pos=half - k)
        out['d2'][i] = d2_order1(out['phi1'][i], data.tr)
        m = W.mean(2)
        out['level'][i] = m.mean(1)
        out['var_within'][i] = W.var(2, ddof=1).mean(1)
        out['var_between'][i] = m.var(1, ddof=1)
    out['offsets'] = np.asarray(offsets)
    out['rois'] = rois
    return out


def profile_null(data, bounds, offsets, half, n, rng=0, **kw):
    """Group-median profiles (median across ROIs) for n sets of boundaries shifted at random within
    each run. Returns {measure: (n, n_offsets)}."""
    rng = np.random.default_rng(rng)
    keys = ('phi1', 'd2', 'level', 'var_within', 'var_between')
    out = {k: np.full((n, len(offsets)), np.nan) for k in keys}
    for j in range(n):
        p = profile(data, shift_bounds(bounds, data, int(rng.integers(2 ** 31))), offsets, half, **kw)
        for k in keys:
            out[k][j] = np.nanmedian(p[k], 1)
    return out


def pre_post(prof_median, offsets, null_median=None, exclude=0):
    """Mean of the group-median profile over offsets before the boundary minus after it (offsets with
    |k| <= exclude left out), with a two-sided p against the same statistic in the null."""
    offsets = np.asarray(offsets)
    pre, post = offsets < -exclude, offsets > exclude
    stat = lambda m: np.nanmean(m[..., pre], -1) - np.nanmean(m[..., post], -1)
    s = float(stat(prof_median))
    if null_median is None:
        return s, np.nan
    ns = stat(null_median)
    p = min(1.0, 2 * min((1 + np.sum(ns >= s)) / (1 + len(ns)), (1 + np.sum(ns <= s)) / (1 + len(ns))))
    return s, p


# --------------------------------------------------------------------------------------------------
# Global components (for the anticorrelated global dynamics)
# --------------------------------------------------------------------------------------------------
def remove_global(data, kind='pc1'):
    """ROI time series with a global component regressed out, per run, then z-scored per run again.
    'mean': the mean across ROIs (global signal). 'pc1': the first principal component across ROIs,
    which in naturalistic data tracks the flips between the two anticorrelated global states."""
    ts = data.roi_ts.copy()
    ok = data.valid
    for s, e in data.run_edges:
        X = ts[ok, s:e]
        if kind == 'mean':
            g = X.mean(0)
        elif kind == 'pc1':
            U, S, Vt = np.linalg.svd(X - X.mean(1, keepdims=True), full_matrices=False)
            g = Vt[0] * S[0]
        else:
            raise ValueError("kind must be 'mean' or 'pc1'")
        g = (g - g.mean()) / g.std()
        beta = X @ g / len(g)
        ts[ok, s:e] = zscore(X - beta[:, None] * g[None, :], axis=1)
    return ts


def global_component(data, kind='pc1'):
    """The global time course itself (per run, z-scored), with the sign of pc1 fixed so that it
    correlates positively with the mean across ROIs."""
    out = np.zeros(data.T)
    ok = data.valid
    for s, e in data.run_edges:
        X = data.roi_ts[ok, s:e]
        if kind == 'mean':
            g = X.mean(0)
        else:
            U, S, Vt = np.linalg.svd(X - X.mean(1, keepdims=True), full_matrices=False)
            g = Vt[0] * np.sign(np.corrcoef(Vt[0], X.mean(0))[0, 1] or 1)
        out[s:e] = (g - g.mean()) / g.std()
    return out


# --------------------------------------------------------------------------------------------------
# Dynamic functional connectivity
# --------------------------------------------------------------------------------------------------
def network_ts(data, ts=None):
    """Mean time series of each Yeo network (z-scored per run) and the network names."""
    ts = data.roi_ts if ts is None else ts
    nets = data.network()
    names = [n for n in dict.fromkeys(nets[data.valid])]
    if len(names) > 30:
        raise ValueError(f'{len(names)} networks: ROI labels do not name networks (Schaefer labels such as '
                         "'7Networks_LH_Vis_1' do); set data.labels")
    N = np.zeros((len(names), data.T))
    for i, n in enumerate(names):
        N[i] = ts[(nets == n) & data.valid].mean(0)
    for s, e in data.run_edges:
        N[:, s:e] = zscore(N[:, s:e], axis=1)
    return N, names


def cofluctuation(data, ts=None):
    """Instantaneous co-fluctuation (edge time series; Esfahlani et al., 2020), so no sliding window has
    to be chosen. Returns the network-pair co-fluctuation (n_net, n_net, T) = z_A(t) z_B(t), the global
    co-fluctuation amplitude over all ROI pairs (root sum of squares, RSS), and the network names."""
    ts = data.roi_ts if ts is None else ts
    N, names = network_ts(data, ts)
    E = N[:, None, :] * N[None, :, :]
    Z = ts[data.valid]
    s2 = (Z ** 2).sum(0)
    s4 = (Z ** 4).sum(0)
    rss = np.sqrt(np.maximum((s2 ** 2 - s4) / 2, 0))
    return E, rss, names


def event_locked(x, bounds, data, offsets):
    """Average of x (..., T) at each offset from the boundaries (offsets kept inside the run)."""
    b = np.unique(np.asarray(bounds, int))
    run = np.searchsorted(np.asarray(data.run_starts), b, side='right') - 1
    edges = np.array(data.run_edges)
    out = []
    for k in offsets:
        t = b + k
        ok = (t >= edges[run, 0]) & (t < edges[run, 1])
        out.append(x[..., t[ok]].mean(-1))
    return np.stack(out, -1)


def event_locked_null(x, bounds, data, offsets, n, rng=0):
    rng = np.random.default_rng(rng)
    return np.stack([event_locked(x, shift_bounds(bounds, data, int(rng.integers(2 ** 31))), data, offsets)
                     for _ in range(n)])


def fc_near_far(data, bounds, half, ts=None, demean=True, far_gap=None, rng=0):
    """Network-level FC (Pearson r over pooled samples) in near windows minus far windows, the same
    windows as the d2 contrast (balanced). Each window demeaned by default, so that FC reflects
    co-fluctuation within windows rather than shared level differences between them."""
    from .analysis import windows, _balance
    N, names = network_ts(data, ts)
    near, far = windows(bounds, data, half, far_gap)
    near, far = _balance(near, far, rng)

    def fc(wins):
        segs = [N[:, s:e] - (N[:, s:e].mean(1, keepdims=True) if demean else 0) for s, e in wins]
        return np.corrcoef(np.concatenate(segs, 1))
    return fc(near) - fc(far), fc(near), fc(far), names


def fc_near_far_null(data, bounds, half, n, rng=0, **kw):
    rng = np.random.default_rng(rng)
    return np.stack([fc_near_far(data, shift_bounds(bounds, data, int(rng.integers(2 ** 31))), half,
                                 rng=int(rng.integers(2 ** 31)), **kw)[0] for _ in range(n)])


# --------------------------------------------------------------------------------------------------
# Vectorised near/far contrast at order 1, with window cleaning
# --------------------------------------------------------------------------------------------------
def contrast1(data, bounds, half, ts=None, clean='none', far_gap=None, rng=0, rois=None):
    """The near/far contrast of analysis.contrast at AR order 1, vectorised over ROIs, with any window
    cleaning. Near windows have the boundary at their centre; far windows get the same cleaning with
    the step placed at their centre, so both sides lose the same degrees of freedom. Returns delta
    (d2 far - near, bits/s) and phi1 near and far per ROI (NaN for ROIs without data)."""
    from .analysis import windows, _balance
    ts = data.roi_ts if ts is None else ts
    rois = np.where(data.valid)[0] if rois is None else np.asarray(rois)
    near, far = windows(bounds, data, half, far_gap)
    near, far = _balance(near, far, rng)
    out = {k: np.full(ts.shape[0], np.nan) for k in ('phi1_near', 'phi1_far', 'delta')}
    if not near:
        return out
    X = ts[rois]
    for side, w in (('near', near), ('far', far)):
        st = np.array([a for a, _ in w])
        out[f'phi1_{side}'][rois] = phi1_windows(_gather(X, st, 2 * half), clean=clean, step_pos=half)
    out['delta'] = d2_order1(out['phi1_far'], data.tr) - d2_order1(out['phi1_near'], data.tr)
    out['n'] = len(near)
    return out


def contrast1_null(data, bounds, half, kind, n, rng=0, ts=None, **kw):
    """(n, n_rois) null deltas for contrast1: kind 'shift' (boundaries moved) or 'phase'."""
    from .analysis import phase_randomise
    rng = np.random.default_rng(rng)
    out = []
    for _ in range(n):
        seed = int(rng.integers(2 ** 31))
        if kind == 'shift':
            out.append(contrast1(data, shift_bounds(bounds, data, seed), half, ts=ts, rng=seed, **kw)['delta'])
        else:
            out.append(contrast1(data, bounds, half, ts=phase_randomise(data, seed, ts=ts), rng=seed, **kw)['delta'])
    return np.vstack(out)


# --------------------------------------------------------------------------------------------------
# Summaries of event-locked curves
# --------------------------------------------------------------------------------------------------
def phase_stat(curve, offsets, phase, baseline_from=6, null=None):
    """Mean of curve over the offsets in `phase` (TRs, inclusive range) minus its mean over offsets with
    |k| >= baseline_from, and a two-sided p against the same statistic for each null curve."""
    offsets = np.asarray(offsets)
    sel = (offsets >= phase[0]) & (offsets <= phase[1])
    base = np.abs(offsets) >= baseline_from
    stat = lambda c: np.nanmean(c[..., sel], -1) - np.nanmean(c[..., base], -1)
    s = float(stat(np.asarray(curve)))
    if null is None:
        return s, np.nan
    ns = stat(np.asarray(null))
    p = min(1.0, 2 * min((1 + np.sum(ns >= s)) / (1 + len(ns)), (1 + np.sum(ns <= s)) / (1 + len(ns))))
    return s, p
