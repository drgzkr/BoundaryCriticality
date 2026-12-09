"""Single subjects: loading with a cache, state boundaries (reused from earlier GSBS fits where they fit),
one summary per subject, and tests across subjects.

Each subject is reduced to a few numbers and curves, each corrected by that subject's own shift null
(observed minus the null mean), so that what is tested across subjects is the effect beyond what any
boundary placement with the same spacing would give. Across subjects the test is a sign flip.
"""
import os
from pathlib import Path

import numpy as np

from . import data as D, analysis as A, peri as P

SF_ALL_RUNS = (1, 2, 3, 4, 5, 6, 7, 8)


def subject_data(sub, flavour='native', runs=SF_ALL_RUNS, n_rois=400, cache_dir=None, drive=D.DRIVE, files=None):
    """One StudyForrest subject as BoundaryData, parcellated once and cached as a small .npz. `files`:
    one path per run (from data.discover_subject_files); default: the locations in data.SF."""
    f = None
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        f = Path(cache_dir) / f'sf_{flavour}_{sub}_runs{"".join(map(str, runs))}_schaefer{n_rois}.npz'
        if f.exists():
            z = np.load(f, allow_pickle=True)
            return D.BoundaryData('StudyForrest', sub, float(z['tr']), z['roi_ts'], z['labels'],
                                  list(z['run_starts']), z['event_bounds'], z['meta'].item())
    d = D.load('studyforrest', level=sub, flavour=flavour, runs=runs, n_rois=n_rois, drive=drive, files=files)
    if f is not None:
        np.savez_compressed(f, tr=d.tr, roi_ts=d.roi_ts, labels=d.labels, run_starts=d.run_starts,
                            event_bounds=d.event_bounds, meta=np.array(d.meta, dtype=object))
    return d


def subject_state_bounds(data, sub, cache_dir=None, reuse_existing=True, drive=D.DRIVE, progress=False):
    """Global neural state boundaries for one subject, per run. With reuse_existing, the GSBS objects
    already on Drive (Hippocampal_Director/StudyForrest_SingleSubGlobalGSBS_Results) are used for any run
    whose length matches. Those were fitted on native data with the Schaefer 400 atlas and, by the
    script that made them, the background (label 0) as an extra feature. Other runs are fitted here
    with GSBS on this subject's ROI time series. Returns (bounds, source per run)."""
    f = Path(cache_dir) / f'gsbs_{sub}_{data.meta.get("flavour", "")}_{len(data.run_starts)}runs.npz' if cache_dir else None
    if f is not None and f.exists():
        z = np.load(f, allow_pickle=True)
        return z['bounds'], list(z['source'])
    runs = data.meta.get('runs', list(range(1, len(data.run_starts) + 1)))
    bounds, source = [], []
    for (s, e), run in zip(data.run_edges, runs):
        got = None
        if reuse_existing:
            p = Path(drive) / D.SF['gsbs_global_sub'].format(sub=sub, run=run)
            if p.exists():
                try:
                    obj = np.load(p, allow_pickle=True).item()
                    if np.asarray(obj.bounds).shape[0] == e - s:
                        got = np.where(np.asarray(obj.bounds) > 0)[0] + s
                        source.append('existing')
                except Exception as err:          # unpickling needs statesegmentation installed
                    print(f'  {sub} run {run}: could not read the existing GSBS fit ({err})')
        if got is None:
            sub_data = D.BoundaryData(data.name, data.level, data.tr, data.roi_ts[:, s:e], data.labels, [0],
                                      np.array([], int), data.meta)
            b, _ = A.gsbs_bounds(sub_data, show_progress=progress)
            got = b + s
            source.append('fitted')
        bounds.append(got)
    bounds = np.concatenate(bounds)
    if f is not None:
        np.savez_compressed(f, bounds=bounds, source=np.array(source))
    return bounds, source


def summarise(data, threads, half=4, profile_half=2, step_half=4, offsets=np.arange(-10, 11),
              cleans=P.CLEAN_MODES, n_null=100, rng=0):
    """Per thread: the order-1 contrast for every window cleaning, the persistence profile without
    cleaning (profile_half) and with the step removed (step_half), the within-window variance profile,
    and the global co-fluctuation (RSS) around boundaries. Each is observed minus the mean of n_null
    shifted-boundary nulls, so 0 means no effect beyond chance."""
    rng = np.random.default_rng(rng)
    _, rss, _ = P.cofluctuation(data)
    out = {}
    for name, b in threads.items():
        r = {}
        for c in cleans:
            obs = P.contrast1(data, b, half, clean=c, rng=int(rng.integers(2 ** 31)))
            if 'n' not in obs:
                r[f'delta_{c}'] = np.nan
                continue
            null = P.contrast1_null(data, b, half, 'shift', n_null, rng=int(rng.integers(2 ** 31)), clean=c)
            v = data.valid
            r[f'delta_{c}'] = float(np.nanmedian(obs['delta'][v]) - np.nanmean(np.nanmedian(null[:, v], 1)))
            r[f'n_{c}'] = obs['n']
        for key, h, c in (('phi_none', profile_half, None), ('phi_step', step_half, 'step')):
            obs = P.profile(data, b, offsets, h, clean=c)
            null = P.profile_null(data, b, offsets, h, n_null, rng=int(rng.integers(2 ** 31)), clean=c)
            r[key] = np.nanmedian(obs['phi1'], 1) - np.nanmean(null['phi1'], 0)
            if key == 'phi_none':
                r['var_within'] = np.nanmedian(obs['var_within'], 1) - np.nanmean(null['var_within'], 0)
        o = P.event_locked(rss, b, data, offsets)
        nl = P.event_locked_null(rss, b, data, offsets, n_null, rng=int(rng.integers(2 ** 31)))
        r['rss'] = (o - nl.mean(0)) / nl.std(0)
        r['n_bounds'] = len(np.unique(b))
        out[name] = r
    out['offsets'] = np.asarray(offsets)
    return out


def sign_flip(x, n=10000, rng=0):
    """Mean across subjects (axis 0) and a two-sided sign-flip p for each column."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x).reshape(len(x), -1).any(1)]
    rng = np.random.default_rng(rng)
    m = x.mean(0)
    signs = rng.choice([-1, 1], size=(n, len(x)) + (1,) * (x.ndim - 1))
    null = (signs * x[None]).mean(1)
    p = (1 + np.sum(np.abs(null) >= np.abs(m), 0)) / (1 + n)
    return m, p, len(x)
