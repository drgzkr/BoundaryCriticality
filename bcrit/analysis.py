"""Boundaries, windows, the near-versus-far contrast, nulls and controls.

Everything takes a `BoundaryData` (bcrit.data) and boundary TRs on its concatenated timeline.
Boundaries can be one array shared by every ROI (event boundaries, global neural states), or a list
with one array per ROI (local neural states, for later).
"""
import numpy as np
from scipy.stats import zscore, spearmanr, gamma as gamma_dist

from . import d2 as _d2


# --------------------------------------------------------------------------------------------------
# Boundaries
# --------------------------------------------------------------------------------------------------
def _run_of(t, data):
    return np.searchsorted(np.asarray(data.run_starts), t, side='right') - 1


def lag_bounds(bounds, data, lag_s):
    """Shift stimulus-time boundaries into brain time by `lag_s` seconds (rounded to TRs). Boundaries
    pushed past the end of their run are dropped."""
    lag = int(round(lag_s / data.tr))
    b = np.asarray(bounds, int)
    out = b + lag
    keep = _run_of(out, data) == _run_of(b, data)
    keep &= out < data.T
    return out[keep]


DEFAULT_LAG_S = 4.5


def event_bounds_in_brain_time(data, lag_s=None):
    """Event boundaries moved into brain time. With lag_s None, the lag is DEFAULT_LAG_S minus what the
    dataset says its annotations already contain (so 0 for StudyForrest). Returns (bounds, lag used)."""
    if lag_s is None:
        lag_s = max(0.0, DEFAULT_LAG_S - data.event_lag_included_s)
    return lag_bounds(data.event_bounds, data, lag_s), lag_s


def onset_offset(stored_tr, reference_tr):
    """Median offset (TRs) from each reference onset to the nearest stored boundary: about 2 to 3 at a
    TR of 2 s means the stored boundaries already include a 4.5 s lag."""
    stored_tr = np.sort(np.asarray(stored_tr))
    d = [stored_tr[np.argmin(np.abs(stored_tr - r))] - r for r in np.asarray(reference_tr)]
    return float(np.median(d))


def gsbs_bounds(data, rois=None, kmax_frac=0.5, fast=True, show_progress=False):
    """Neural state boundaries from GSBS on the ROI x time matrix, fitted separately per run (global
    states across the given ROIs). Returns TR indices on the concatenated timeline and the fitted
    objects. Requires `statesegmentation` (pip install git+https://github.com/drgzkr/statesegmentation)."""
    from statesegmentation import GSBS
    cls = GSBS
    if fast:
        try:                                    # fast_GSBS exists in the drgzkr fork only
            from statesegmentation import fast_GSBS as cls
        except ImportError:
            pass
    rois = np.where(data.valid)[0] if rois is None else np.asarray(rois)
    bounds, objs = [], []
    for start, stop in data.run_edges:
        x = data.roi_ts[rois, start:stop].T
        g = cls(x=x, kmax=int((stop - start) * kmax_frac), statewise_detection=True)
        g.fit(showProgressBar=show_progress)
        bounds.append(np.where(np.asarray(g.bounds) > 0)[0] + start)
        objs.append(g)
    return np.concatenate(bounds), objs


def bounds_from_gsbs_objects(objs, data):
    """Boundaries from GSBS objects already fitted per run (e.g. loaded from Drive), in run order."""
    out = [np.where(np.asarray(o.bounds) > 0)[0] + s for o, (s, _) in zip(objs, data.run_edges)]
    return np.concatenate(out)


# --------------------------------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------------------------------
def windows(bounds, data, half, far_gap=None):
    """Near windows [b - half, b + half) around each boundary, and far windows of the same length
    centred between consecutive boundaries (run edges count as edges). A far window keeps at least
    `far_gap` TRs (default `half`) from either edge, so near and far windows do not overlap. Windows
    never cross a run edge. Returns two lists of (start, stop)."""
    far_gap = half if far_gap is None else far_gap
    b = np.unique(np.asarray(bounds, int))
    near, far = [], []
    for start, stop in data.run_edges:
        rb = b[(b >= start) & (b < stop)]
        for x in rb:
            if x - half >= start and x + half <= stop:
                near.append((x - half, x + half))
        edges = np.r_[start, rb, stop]
        for lo, hi in zip(edges[:-1], edges[1:]):
            c = (lo + hi) // 2
            s, e = c - half, c + half
            if s >= lo + far_gap and e <= hi - far_gap:
                far.append((s, e))
    return near, far


def common_half(bounds_list, data, h_max, min_windows=20, far_gap=None):
    """Largest half-width (<= h_max) that leaves at least `min_windows` near and far windows for every
    boundary set in `bounds_list`, so that all threads use the same window length. 0 if none does."""
    for h in range(h_max, 0, -1):
        if all(min(map(len, windows(b, data, h, far_gap))) >= min_windows for b in bounds_list):
            return h
    return 0


def interval_lengths(bounds, data, half, far_gap=None):
    """Lengths (TRs) of all intervals between boundaries (run edges count as edges), and of the ones
    long enough to hold a far window. Shows which events or states the far side is drawn from."""
    far_gap = half if far_gap is None else far_gap
    b = np.unique(np.asarray(bounds, int))
    all_len, far_len = [], []
    for start, stop in data.run_edges:
        rb = b[(b >= start) & (b < stop)]
        edges = np.r_[start, rb, stop]
        for lo, hi in zip(edges[:-1], edges[1:]):
            all_len.append(hi - lo)
            c = (lo + hi) // 2
            if c - half >= lo + far_gap and c + half <= hi - far_gap:
                far_len.append(hi - lo)
    return np.array(all_len), np.array(far_len)


def largest_half(bounds, data, h_max, min_windows=20):
    """Largest half-width (<= h_max) that leaves at least `min_windows` near and far windows each.
    Far windows need intervals of at least 4 * half TRs between boundaries, so short neural states
    force short windows. Returns 0 if no half-width works."""
    for h in range(h_max, 0, -1):
        near, far = windows(bounds, data, h)
        if min(len(near), len(far)) >= min_windows:
            return h
    return 0


def _balance(near, far, rng):
    """Subsample the larger set so both have the same number of windows (same total samples, so the
    finite-sample bias of the AR fit is the same on both sides)."""
    rng = np.random.default_rng(rng)
    n = min(len(near), len(far))
    pick = lambda w: [w[i] for i in np.sort(rng.choice(len(w), n, replace=False))]
    return pick(near), pick(far)


# --------------------------------------------------------------------------------------------------
# The contrast
# --------------------------------------------------------------------------------------------------
def _per_roi_bounds(bounds, n_rois):
    if isinstance(bounds, (list, tuple)) and len(bounds) == n_rois and np.ndim(bounds[0]) == 1:
        return list(bounds)
    return None


def d2_of_windows(x, wins, order, tr, integration='grid', fit_method='YuleWalker', demean=False,
                  return_kern=False):
    """d2 of one AR model fitted across all windows of x. demean=True removes each window's own mean
    first, so that differences in level between windows do not count as slow fluctuation (the original
    code z-scores all segments together and keeps those differences)."""
    if not wins:
        return (np.nan, None) if return_kern else np.nan
    segs = [x[s:e] - x[s:e].mean() if demean else x[s:e] for s, e in wins]
    r = _d2.calc_db(segs, order, tr, b=2, fit_method=fit_method, integration=integration)
    db = r.db if r.ok else np.nan
    return (db, r.kern) if return_kern else db


def contrast(data, bounds, half, order, rois=None, far_gap=None, balance=True, ts=None,
             integration='grid', rng=0, demean=False):
    """d2 near boundaries, d2 far from them, and delta = far - near for each ROI.
    Positive delta: closer to criticality near boundaries.

    ts   optional (n_rois, T) replacement for data.roi_ts (phase-randomised nulls, controls)
    Also returns the first AR coefficient near and far (phi1); at order 1, d2 is a fixed decreasing
    function of it, so phi1 says in plain terms what a difference in d2 is made of.
    """
    ts = data.roi_ts if ts is None else ts
    rois = np.where(data.valid)[0] if rois is None else np.asarray(rois)
    per_roi = _per_roi_bounds(bounds, ts.shape[0])
    if per_roi is None:
        near, far = windows(bounds, data, half, far_gap)
        if balance:
            near, far = _balance(near, far, rng)
    out = dict(near=np.full(ts.shape[0], np.nan), far=np.full(ts.shape[0], np.nan),
               n_near=np.zeros(ts.shape[0], int), n_far=np.zeros(ts.shape[0], int),
               phi1_near=np.full(ts.shape[0], np.nan), phi1_far=np.full(ts.shape[0], np.nan))
    for r in rois:
        if per_roi is not None:
            near, far = windows(per_roi[r], data, half, far_gap)
            if balance:
                near, far = _balance(near, far, rng)
        for side, w in (('near', near), ('far', far)):
            db, k = d2_of_windows(ts[r], w, order, data.tr, integration, demean=demean, return_kern=True)
            out[side][r] = db
            if k is not None:
                out[f'phi1_{side}'][r] = k[0]
        out['n_near'][r], out['n_far'][r] = len(near), len(far)
    out['delta'] = out['far'] - out['near']
    return out


# --------------------------------------------------------------------------------------------------
# Nulls
# --------------------------------------------------------------------------------------------------
def shift_bounds(bounds, data, rng):
    """Circularly shift the boundaries of each run by one random offset, which keeps the intervals
    between boundaries (except the one that wraps around the run end)."""
    rng = np.random.default_rng(rng)
    b = np.asarray(bounds, int)
    out = []
    for start, stop in data.run_edges:
        rb = b[(b >= start) & (b < stop)]
        L = stop - start
        off = rng.integers(1, L)
        out.append(start + (rb - start + off) % L)
    return np.sort(np.concatenate(out))


def phase_randomise(data, rng, ts=None):
    """Phase-randomised nulls: within each run, every ROI keeps its power spectrum and gets random
    phases (the same phases for every ROI, so correlations between ROIs are kept too). Autocorrelation
    is preserved; any timing relative to boundaries is destroyed."""
    rng = np.random.default_rng(rng)
    ts = data.roi_ts if ts is None else ts
    out = np.full_like(ts, np.nan)
    ok = ~np.isnan(ts).any(1)
    for start, stop in data.run_edges:
        x = ts[ok, start:stop]
        F = np.fft.rfft(x, axis=1)
        ph = np.exp(2j * np.pi * rng.random(F.shape[1]))
        ph[0] = 1
        if (stop - start) % 2 == 0:
            ph[-1] = 1
        out[ok, start:stop] = zscore(np.fft.irfft(F * ph, n=stop - start, axis=1), axis=1)
    return out


def null_deltas(data, bounds, kind, n, half, order, rois=None, rng=0, progress=True, ts=None, **kw):
    """(n, n_rois) deltas under the null. kind 'shift': boundaries moved, data real.
    kind 'phase': data phase-randomised, boundaries real. Per-ROI boundaries are shifted per ROI."""
    rng = np.random.default_rng(rng)
    per_roi = _per_roi_bounds(bounds, data.roi_ts.shape[0])
    it = range(n)
    if progress:
        try:
            from tqdm.auto import tqdm
            it = tqdm(it, desc=f'{kind} null')
        except ImportError:
            pass
    out = []
    for _ in it:
        seed = int(rng.integers(2 ** 31))
        if kind == 'shift':
            nb = [shift_bounds(b, data, seed) for b in per_roi] if per_roi else shift_bounds(bounds, data, seed)
            res = contrast(data, nb, half, order, rois, rng=seed, ts=ts, **kw)
        elif kind == 'phase':
            res = contrast(data, bounds, half, order, rois, ts=phase_randomise(data, seed, ts=ts), rng=seed, **kw)
        else:
            raise ValueError("kind must be 'shift' or 'phase'")
        out.append(res['delta'])
    return np.vstack(out)


def window_sweep(data, threads, halves, order, n_null=50, demean_options=(False, True), far_gap=None,
                 min_windows=20, rng=0, integration='grid', progress=True, ts=None):
    """Observed contrast and group-level nulls for each half-width, demeaning option and thread, at one
    AR order. Returns a list of dicts, one row per setting."""
    rows = []
    valid = data.valid
    for half in halves:
        for demean in demean_options:
            for name, b in threads.items():
                near, far = windows(b, data, half, far_gap)
                n = min(len(near), len(far))
                row = dict(thread=name, half=half, window_s=2 * half * data.tr, demean=demean, order=order,
                           n_near=len(near), n_far=len(far))
                if n < min_windows or order > 2 * half - 1:
                    rows.append(row)
                    continue
                kw = dict(far_gap=far_gap, integration=integration, demean=demean)
                obs = contrast(data, b, half, order, rng=rng, ts=ts, **kw)
                row.update(median_delta=float(np.nanmedian(obs['delta'][valid])),
                           share_positive=float(np.mean(obs['delta'][valid] > 0)),
                           phi1_near=float(np.nanmedian(obs['phi1_near'][valid])),
                           phi1_far=float(np.nanmedian(obs['phi1_far'][valid])))
                for kind in ('shift', 'phase'):
                    null = null_deltas(data, b, kind, n_null, half, order, rng=rng, progress=progress, ts=ts, **kw)
                    _, row[f'p_{kind}'], _ = group_test(obs['delta'], null, valid)
                rows.append(row)
    return rows


def p_greater(obs, null):
    """One-sided permutation p-value per ROI: how often the null is at least as large as observed."""
    valid = ~np.isnan(null)
    return (1 + np.sum((null >= obs) & valid, 0)) / (1 + valid.sum(0))


def p_less(obs, null):
    """One-sided permutation p-value per ROI: how often the null is at least as small as observed."""
    valid = ~np.isnan(null)
    return (1 + np.sum((null <= obs) & valid, 0)) / (1 + valid.sum(0))


def p_two_sided(obs, null):
    """Two-sided permutation p-value per ROI: twice the smaller tail, capped at 1. NaN where obs is NaN."""
    p = np.minimum(1, 2 * np.minimum(p_greater(obs, null), p_less(obs, null)))
    return np.where(np.isnan(obs), np.nan, p)


def group_test(delta, null, valid=None):
    """Median delta across ROIs against the medians of the null deltas: (observed median, two-sided p,
    null medians)."""
    valid = ~np.isnan(delta) if valid is None else valid
    obs = np.nanmedian(delta[valid])
    nm = np.nanmedian(null[:, valid], 1)
    p = min(1.0, 2 * min((1 + np.sum(nm >= obs)) / (1 + len(nm)), (1 + np.sum(nm <= obs)) / (1 + len(nm))))
    return float(obs), float(p), nm


def fdr_bh(p):
    """Benjamini-Hochberg adjusted p-values (NaN kept)."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    o = np.argsort(pv)
    ranked = pv[o] * len(pv) / np.arange(1, len(pv) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    tmp = np.empty_like(pv)
    tmp[o] = np.minimum(ranked, 1)
    q[ok] = tmp
    return q


# --------------------------------------------------------------------------------------------------
# Controls
# --------------------------------------------------------------------------------------------------
def remove_boundary_response(data, bounds, half, ts=None):
    """Regress out the average boundary-locked response (FIR, lags -half..half-1, per run) from every
    ROI, then z-score each run again. What is left cannot carry an evoked response at boundaries."""
    ts = (data.roi_ts if ts is None else ts).copy()
    b = np.asarray(bounds, int)
    ok = ~np.isnan(ts).any(1)
    for start, stop in data.run_edges:
        L = stop - start
        rb = b[(b >= start) & (b < stop)] - start
        X = np.zeros((L, 2 * half + 1))
        X[:, -1] = 1
        for j, lag in enumerate(range(-half, half)):
            t = rb + lag
            t = t[(t >= 0) & (t < L)]
            X[t, j] = 1
        Y = ts[ok, start:stop].T
        beta = np.linalg.lstsq(X, Y, rcond=None)[0]
        ts[ok, start:stop] = zscore(Y - X @ beta, axis=0).T
    return ts


def select_order(data, max_order=8, rois=None):
    """AIC-best AR order per ROI over the whole series (maximum-likelihood fit, runs as segments)."""
    rois = np.where(data.valid)[0] if rois is None else np.asarray(rois)
    best = {}
    for r in rois:
        segs = _d2.zscore_segments([data.roi_ts[r, s:e] for s, e in data.run_edges])
        T = sum(len(s) for s in segs)
        aic = [T * np.log(_d2.mle_ar(segs, p)[1] ** 2) + 2 * p for p in range(1, max_order + 1)]
        best[r] = int(np.argmin(aic)) + 1
    return best


# --------------------------------------------------------------------------------------------------
# Feasibility at fMRI sampling rates (plan M2)
# --------------------------------------------------------------------------------------------------
def hrf(dt, length=32.0):
    """Canonical double-gamma HRF (SPM shape) sampled every dt seconds, unit sum."""
    t = np.arange(0, length, dt)
    h = gamma_dist.pdf(t, 6) - gamma_dist.pdf(t, 16) / 6
    return h / h.sum()


def feasibility_sim(taus=(0.5, 1, 2, 5, 10, 20), tr=2.0, duration=3600, dt=0.1, order=2,
                    window_s=None, n_windows=None, rng=0):
    """Simulate neural AR(1) processes with time constants `taus` (seconds; longer = closer to
    criticality) at a fine step dt, convolve with the HRF, sample every TR, and compute d2. Returns
    d2 before and after the HRF and sampling, and the Spearman correlation of each with -tau.
    With window_s and n_windows, d2 is computed from that many pooled windows instead of the whole
    series, which is the regime of the boundary analysis."""
    rng = np.random.default_rng(rng)
    h = hrf(dt)
    step = int(round(tr / dt))
    neural, bold = [], []
    for tau in taus:
        phi = np.exp(-dt / tau)
        x = _d2.simulate_ar([phi], int(duration / dt), rng=rng)
        y = np.convolve(x, h)[:len(x)][::step]
        xs = x[::step]
        if window_s and n_windows:
            w = int(window_s / tr)
            starts = rng.choice(len(y) - w, n_windows, replace=False)
            xs = [xs[s:s + w] for s in starts]
            y = [y[s:s + w] for s in starts]
        rn = _d2.calc_db(xs, order, tr, integration='grid')
        rb = _d2.calc_db(y, order, tr, integration='grid')
        neural.append(rn.db if rn.ok else np.nan)
        bold.append(rb.db if rb.ok else np.nan)
    neural, bold = np.array(neural), np.array(bold)
    return dict(taus=np.array(taus), d2_sampled=neural, d2_bold=bold,
                rho_sampled=spearmanr(-np.array(taus), neural, nan_policy='omit')[0],
                rho_bold=spearmanr(-np.array(taus), bold, nan_policy='omit')[0])


def split_half(data, bounds, half, order, rois=None, rng=0, **kw):
    """Reliability of near-boundary d2 across ROIs: boundaries split at random into two halves, d2
    computed on each, then correlated across ROIs (Spearman)."""
    rng = np.random.default_rng(rng)
    b = np.unique(np.asarray(bounds, int))
    idx = rng.permutation(len(b))
    a, c = np.sort(b[idx[::2]]), np.sort(b[idx[1::2]])
    ts_rois = np.where(data.valid)[0] if rois is None else np.asarray(rois)
    near = []
    for bb in (a, c):
        wins, _ = windows(bb, data, half)
        near.append(np.array([d2_of_windows(data.roi_ts[r], wins, order, data.tr, **kw) for r in ts_rois]))
    return spearmanr(near[0], near[1], nan_policy='omit')[0], near
