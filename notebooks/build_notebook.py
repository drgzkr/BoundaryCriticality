import json, sys

cells = []
def md(s): cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
def code(s): cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Criticality at boundaries

Are BOLD dynamics closer to criticality around boundaries than inside events? This notebook measures proximity to criticality, d2 (Sooter et al., 2026, PNAS; Python port in `bcrit/d2.py`), in windows around boundaries and in windows of the same length inside events, region by region, and compares the two against two nulls.

Two threads run on the same data with matched settings (one window length, one AR order, the same nulls and tests):

- **Thread A, event boundaries**: annotated by observers, in brain time (the haemodynamic lag is added unless the dataset's annotations already contain it).
- **Thread B, neural state boundaries**: found by GSBS in the brain data itself, already in brain time.

It runs on StudyForrest (group average or single subject) as set up. Other datasets plug in at **Load the data**: Sherlock is a stub in `bcrit/data.py`, and your own data needs only ROI x time arrays per run plus boundary onsets (see **Bring your own data**).

d2 is a KL divergence rate in bits per second: **lower means closer to criticality**. The statistic per region is delta = d2(far) minus d2(near), so a **positive delta means closer to criticality near boundaries**.

Project notes: vault `Projects/BoundaryCriticality/`.
''')

md('## Setup')
code(r'''
import os, sys, subprocess
IN_COLAB = 'google.colab' in sys.modules

if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    # Code: a copy of the repository on Drive is used if present, otherwise it is cloned.
    # The repository is private: cloning needs a GitHub token saved as the Colab secret GITHUB_TOKEN
    # (key icon in the left bar; a fine-grained token with read access to this repository is enough).
    REPO_ON_DRIVE = '/content/drive/My Drive/BoundaryCriticality'
    if os.path.isdir(REPO_ON_DRIVE):
        REPO = REPO_ON_DRIVE
    else:
        from google.colab import userdata
        token = userdata.get('GITHUB_TOKEN')
        REPO = '/content/BoundaryCriticality'
        if not os.path.isdir(REPO):
            subprocess.run(['git', 'clone', '-q',
                            f'https://{token}@github.com/drgzkr/BoundaryCriticality', REPO], check=True)
        subprocess.run(['git', '-C', REPO, 'pull', '-q'], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'nilearn',
                    'git+https://github.com/drgzkr/statesegmentation'], check=True)
else:
    REPO = os.path.abspath('..')
if REPO not in sys.path:
    sys.path.insert(0, REPO)

# Drop bcrit modules imported earlier in this session, so a pull takes effect without a restart.
# Objects made with the old code (data, results) still need the cells below to be run again.
for name in [m for m in sys.modules if m == 'bcrit' or m.startswith('bcrit.')]:
    del sys.modules[name]

import numpy as np
import matplotlib.pyplot as plt
from bcrit import data as D, analysis as A, d2
commit = subprocess.run(['git', '-C', REPO, 'log', '-1', '--format=%h %s'], capture_output=True, text=True).stdout.strip()
print('code from', REPO, '| commit', commit or 'unknown')
''')

md(r'''
## Parameters

Everything that changes a result is set here, and saved with the results.
''')
code(r'''
DATASET   = 'studyforrest'   # any name in D.LOADERS, or 'custom' (see Bring your own data)
LEVEL     = 'group'          # 'group', or a subject such as 'sub-01'
FLAVOUR   = 'hyper'          # single subjects only: 'hyper' or 'native'
N_ROIS    = 400              # Schaefer parcellation

HALF        = None           # window half-width in TRs, the same for both threads (windows are 2 * HALF TRs).
                             # None: the largest <= HALF_MAX that leaves MIN_WINDOWS near and far windows
                             # in both threads (neural states are often too short for wide windows)
HALF_MAX    = 5
MIN_WINDOWS = 20             # fewer near or far windows than this and a thread is not run
EVENT_LAG_S = None           # None: 4.5 s minus the lag the dataset's annotations already contain
                             # (StudyForrest's contain it, so 0 there); or a number in seconds
AR_ORDER    = None           # None: median AIC-best order, capped at 2 * HALF // 3 so that windows are at
                             # least three times the order. The same order is used in both threads
SENS_ORDERS = (1, 2, 3, 4)   # AR orders for the sensitivity check (observed deltas only)
DEMEAN_WINDOWS = False       # True: remove each window's own mean before fitting, so that differences in
                             # level between windows do not count as slow fluctuation (False = as in
                             # the original code, which z-scores all windows together)
FAR_GAP     = None           # minimum TRs between a far window and the nearest boundary; None = HALF

SWEEP_HALVES = (2, 3, 4)     # half-widths for the window-size sweep (windows of 4, 6, 8 TRs)
SWEEP_ORDER  = 1             # one AR order for every half-width in the sweep, so they are comparable
N_SWEEP_NULL = 50            # permutations per null in the sweep (group-level test only)
N_NULL      = 100            # permutations per null; about 20-40 s each for 400 ROIs
INTEGRATION = 'grid'         # 'grid' (fast) or 'quad' (as in the MATLAB code, about 8x slower)
SEED        = 0

OUT_DIR = '/content/drive/My Drive/BoundaryCriticality_results' if IN_COLAB else '../results'
os.makedirs(OUT_DIR, exist_ok=True)
''')

md(r'''
## Bring your own data

Two ways in. Either one 4-D image per run (NIfTI, or `.npy` with a reference NIfTI on the same grid), which is parcellated here with the Schaefer atlas, or ROI x time arrays per run that you have already extracted. Boundary onsets are per run, in TRs or seconds from the run start, in **stimulus time**; the lag is added below. If your onsets already include a lag, pass `meta={'event_lag_included_s': 4.5}` (or whatever it is) so it is not added twice. Set `DATASET = 'custom'` in Parameters and fill in the function; it is only called when `DATASET = 'custom'`.
''')
code(r'''
def custom_data():
    # Option 1: images, parcellated here
    # return D.from_niftis('MyData', tr=1.5,
    #                      run_files=['/content/drive/My Drive/mydata/run1.nii.gz',
    #                                 '/content/drive/My Drive/mydata/run2.nii.gz'],
    #                      event_onsets=[[12.0, 40.5, 77.0], [8.0, 51.0]], onset_unit='s',
    #                      n_rois=N_ROIS, level='group')
    #
    # Option 2: ROI x time arrays you already have
    # runs = [np.load('run1_rois.npy'), np.load('run2_rois.npy')]      # each (n_rois, T_run)
    # return D.from_arrays('MyData', tr=1.5, runs=runs, event_onsets=[[8, 27, 51], [5, 34]],
    #                      labels=None, level='group')
    raise NotImplementedError('fill in custom_data()')

# (defining the function does nothing; it is called in Load the data)
''')

md(r'''
## Load the data

A registered dataset is one line. To add one, write a loader in `bcrit/data.py` that ends in `from_niftis(...)` or `from_arrays(...)` and decorate it with `@register('name')`; it then works here with `DATASET = 'name'`.
''')
code(r'''
if DATASET == 'studyforrest':
    data = D.load('studyforrest', level=LEVEL, flavour=FLAVOUR, n_rois=N_ROIS)
elif DATASET == 'custom':
    data = custom_data()          # defined in Bring your own data
else:
    data = D.load(DATASET, level=LEVEL, n_rois=N_ROIS)
print(data.summary())
''')

md('### A look at the data')
code(r'''
fig, ax = plt.subplots(figsize=(14, 3))
s, e = data.run_edges[0]
for r in np.where(data.valid)[0][:5]:
    ax.plot(np.arange(s, e), data.roi_ts[r, s:e], lw=0.6)
for b in data.event_bounds[(data.event_bounds >= s) & (data.event_bounds < e)]:
    ax.axvline(b, color='k', lw=0.5, alpha=0.4)
ax.set(xlabel='TR', ylabel='z', title=f'{data.name}, run 1: five ROIs and event boundaries as stored')
plt.show()
''')

md(r'''
### Do the stored event boundaries already include the lag?

The StudyForrest boundaries come from `StudyForrest_annotations.npy`. The first run (9 December 2026) showed they sit 2 to 3 TRs after the onsets in the per-run `.tsv` files, which is what adding 4.5 s gives, so the loader records that they already contain the lag. This cell repeats the check on the data loaded now.
''')
code(r'''
if DATASET == 'studyforrest':
    import pandas as pd
    offsets = []
    for k, run in enumerate(data.meta['runs']):
        try:
            tsv = pd.read_csv(D.DRIVE / D.SF['event_tsv'].format(run=run), sep='\t')
        except Exception as err:
            print(f'run {run}: could not read the .tsv ({err})'); continue
        col = 'onset' if 'onset' in tsv.columns else tsv.columns[0]
        ref = np.floor(tsv[col].astype(float).values / data.tr).astype(int)
        s, e = data.run_edges[k]
        stored = data.event_bounds[(data.event_bounds >= s) & (data.event_bounds < e)] - s
        offsets.append(A.onset_offset(stored, ref))
    print('median offset of stored boundaries from .tsv onsets, per run (TRs):', offsets)
    print(f'the loader says the stored boundaries include {data.event_lag_included_s} s of lag')
''')

md(r'''
## Boundaries

Event boundaries in brain time, and neural state boundaries from GSBS fitted per run on the ROI x time matrix (global states across all ROIs). GSBS can take several minutes per run and is cached on Drive. Local states (GSBS per region, one boundary set per ROI) come later; `A.contrast` already accepts a list of boundary arrays, one per ROI.
''')
code(r'''
ev_bounds, lag_used = A.event_bounds_in_brain_time(data, EVENT_LAG_S)
print(f'{len(ev_bounds)} event boundaries; lag added here: {lag_used} s')

cache = os.path.join(OUT_DIR, f'{data.name}_{data.level}_gsbs_bounds.npy')
if os.path.exists(cache):
    state_bounds = np.load(cache)
else:
    state_bounds, _ = A.gsbs_bounds(data, show_progress=True)
    np.save(cache, state_bounds)
print(f'{len(state_bounds)} neural state boundaries')
THREADS = {'A_events': ev_bounds, 'B_states': state_bounds}
''')

md(r'''
## Matched settings

Both threads use one window length and one AR order. A far window needs at least `4 * HALF` TRs between two boundaries, so the half-width is the largest that leaves enough far windows in both threads. The table shows which events or states the far windows come from: if they come only from the longest ones, near and far differ in more than distance to a boundary.
''')
code(r'''
if HALF is None:
    HALF = A.common_half(list(THREADS.values()), data, HALF_MAX, MIN_WINDOWS, FAR_GAP)
assert HALF > 0, 'no half-width leaves enough far windows in both threads'

orders = A.select_order(data, max_order=8)
order_vals = np.array(list(orders.values()))
aic_order = int(np.median(order_vals))
if AR_ORDER is None:
    AR_ORDER = max(1, min(aic_order, 2 * HALF // 3))
print(f'HALF = {HALF} (windows of {2 * HALF} TRs, {2 * HALF * data.tr:.0f} s)')
print(f'AIC-best orders across ROIs (1, 2, ...): {np.bincount(order_vals)[1:]}; median {aic_order} '
      f'-> AR_ORDER = {AR_ORDER}')

for name, b in THREADS.items():
    near, far = A.windows(b, data, HALF, FAR_GAP)
    all_len, far_len = A.interval_lengths(b, data, HALF, FAR_GAP)
    print(f'{name}: {len(near)} near, {len(far)} far windows; intervals between boundaries: median '
          f'{np.median(all_len) * data.tr:.0f} s over all {len(all_len)}, '
          f'{np.median(far_len) * data.tr:.0f} s over the {len(far_len)} that give far windows')
''')

md(r'''
## Feasibility

The measure was built on spike counts in 40 ms bins. Two checks before trusting it on BOLD:

1. **Simulation.** Neural AR(1) processes with time constants from 0.5 to 20 s (longer is closer to criticality), convolved with the HRF and sampled at this TR. Does d2 still order them? A Spearman rho near 1 says yes.
2. **Split-half reliability.** Near-boundary d2 from two random halves of the boundaries, correlated across ROIs, for each thread.
''')
code(r'''
# One simulation is noisy at short windows, so the rank correlation is reported over several seeds and
# for order 1 as well as AR_ORDER. In the first runs, order 1 ordered the time constants after the HRF
# in every seed, while orders 2 and 3 from 8-TR windows did not (rho from -0.5 to 1).
n_win = min(len(A.windows(b, data, HALF, FAR_GAP)[1]) for b in THREADS.values())
for o in sorted({1, AR_ORDER}):
    rw = [A.feasibility_sim(tr=data.tr, order=o, rng=k)['rho_bold'] for k in range(5)]
    rp = [A.feasibility_sim(tr=data.tr, order=o, window_s=2 * HALF * data.tr, n_windows=n_win, rng=k)['rho_bold']
          for k in range(5)]
    print(f'order {o}: rho after HRF over 5 seeds, whole series {np.round(rw, 2)}; '
          f'{n_win} pooled windows of {2 * HALF} TRs {np.round(rp, 2)}')
sim_whole = A.feasibility_sim(tr=data.tr, order=AR_ORDER)
sim_win = A.feasibility_sim(tr=data.tr, order=AR_ORDER, window_s=2 * HALF * data.tr, n_windows=n_win)

fig, ax = plt.subplots(figsize=(5, 3.5))
for res, ls, lab in ((sim_whole, '-', 'whole series'), (sim_win, '--', 'pooled windows')):
    ax.plot(res['taus'], res['d2_sampled'], 'o' + ls, c='C0', label=f'neural, {lab}')
    ax.plot(res['taus'], res['d2_bold'], 's' + ls, c='C1', label=f'BOLD, {lab}')
ax.set(xscale='log', xlabel='neural time constant (s)', ylabel='d2 (bits/s)', title=f'one seed, AR order {AR_ORDER}')
ax.legend(fontsize=7); plt.show()

for name, b in THREADS.items():
    rho, _ = A.split_half(data, b, HALF, AR_ORDER, rng=SEED, integration=INTEGRATION)
    print(f'{name}: split-half reliability of near-boundary d2 across ROIs, rho = {rho:.2f}')
''')

md(r'''
## The shared analysis

Both threads call this, with `HALF` and `AR_ORDER`. It computes the observed contrast, both nulls, **two-sided** permutation p-values per ROI with FDR across ROIs, a two-sided group-level test of the median delta across ROIs against the null medians, and the control with the boundary-locked average response removed.
''')
code(r'''
KW = dict(integration=INTEGRATION, far_gap=FAR_GAP, demean=DEMEAN_WINDOWS)


def run_thread(name, bounds):
    near, far = A.windows(bounds, data, HALF, FAR_GAP)
    n = min(len(near), len(far))
    print(f'{name}: {len(bounds)} boundaries; windows of {2 * HALF} TRs; {len(near)} near and {len(far)} far '
          f'(balanced to {n} each); AR order {AR_ORDER}')
    if n < MIN_WINDOWS:
        print(f'  fewer than {MIN_WINDOWS} windows on one side: not run')
        return None
    obs = A.contrast(data, bounds, HALF, AR_ORDER, rng=SEED, **KW)
    null_shift = A.null_deltas(data, bounds, 'shift', N_NULL, HALF, AR_ORDER, rng=SEED, **KW)
    null_phase = A.null_deltas(data, bounds, 'phase', N_NULL, HALF, AR_ORDER, rng=SEED + 1, **KW)
    cleaned = A.remove_boundary_response(data, bounds, HALF)
    ctrl = A.contrast(data, bounds, HALF, AR_ORDER, ts=cleaned, rng=SEED, **KW)
    res = dict(half=HALF, order=AR_ORDER, n_windows=n, near=obs['near'], far=obs['far'], delta=obs['delta'],
               phi1_near=obs['phi1_near'], phi1_far=obs['phi1_far'],
               delta_no_evoked=ctrl['delta'], null_shift=null_shift, null_phase=null_phase,
               bounds=np.asarray(bounds))
    for k, null in (('shift', null_shift), ('phase', null_phase)):
        res[f'p_{k}'] = A.p_two_sided(obs['delta'], null)
        res[f'q_{k}'] = A.fdr_bh(res[f'p_{k}'])
        res[f'group_median_{k}'], res[f'group_p_{k}'], _ = A.group_test(obs['delta'], null, data.valid)
    return res


def report(name, res):
    if res is None:
        return
    v = data.valid
    d = res['delta'][v]
    print(f"{name}: median delta {np.nanmedian(d):+.4f} bits/s; delta > 0 in {np.mean(d > 0):.0%} of ROIs; "
          f"without the evoked response {np.nanmedian(res['delta_no_evoked'][v]):+.4f}")
    print(f"  first AR coefficient (lag-1 dependence), median across ROIs: near {np.nanmedian(res['phi1_near'][v]):.3f}, "
          f"far {np.nanmedian(res['phi1_far'][v]):.3f}")
    for k in ('shift', 'phase'):
        q = res[f'q_{k}'][v]
        print(f"  {k} null: group median two-sided p = {res[f'group_p_{k}']:.3f}; ROIs at q < .05: "
              f"{np.sum((q < .05) & (d > 0))} positive, {np.sum((q < .05) & (d < 0))} negative")
    nets = data.network()[v]
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.5))
    u = list(dict.fromkeys(nets))
    axs[0].boxplot([d[nets == n] for n in u], tick_labels=u)
    axs[0].axhline(0, c='k', lw=0.5); axs[0].set(ylabel='delta = d2 far - near (bits/s)', title=name)
    axs[1].hist(np.nanmedian(res['null_shift'][:, v], 1), 30, alpha=0.6, label='shift null')
    axs[1].hist(np.nanmedian(res['null_phase'][:, v], 1), 30, alpha=0.6, label='phase null')
    axs[1].axvline(np.nanmedian(d), c='k', label='observed')
    axs[1].set(xlabel='median delta across ROIs'); axs[1].legend()
    plt.tight_layout(); plt.show()


def save(name, res):
    if res is None:
        return
    tag = f"{data.name}_{data.level}_{name}"
    params = dict(HALF=HALF, HALF_MAX=HALF_MAX, DEMEAN_WINDOWS=DEMEAN_WINDOWS, FAR_GAP=FAR_GAP, MIN_WINDOWS=MIN_WINDOWS, EVENT_LAG_S=EVENT_LAG_S,
                  lag_used=lag_used, AR_ORDER=AR_ORDER, N_NULL=N_NULL, INTEGRATION=INTEGRATION, SEED=SEED,
                  N_ROIS=N_ROIS, FLAVOUR=FLAVOUR)
    np.savez_compressed(os.path.join(OUT_DIR, tag + '.npz'), labels=data.labels, params=str(params), **res)
    print('saved', os.path.join(OUT_DIR, tag + '.npz'))
''')

md(r'''
## Thread A: event boundaries
''')
code(r'''
res_A = run_thread('A_events', ev_bounds)
report('Thread A: event boundaries', res_A)
save('A_events', res_A)
''')

md(r'''
## Thread B: neural state boundaries
''')
code(r'''
res_B = run_thread('B_states', state_bounds)
report('Thread B: neural state boundaries', res_B)
save('B_states', res_B)
''')

md('## The two threads side by side')
code(r'''
assert res_A is not None and res_B is not None, 'both threads have to have run'
v = data.valid
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
axs[0].scatter(res_A['delta'][v], res_B['delta'][v], s=6)
axs[0].axhline(0, c='k', lw=0.5); axs[0].axvline(0, c='k', lw=0.5)
axs[0].set(xlabel='delta, event boundaries', ylabel='delta, neural state boundaries')
from scipy.stats import spearmanr
axs[0].set_title(f"across ROIs: rho = {spearmanr(res_A['delta'][v], res_B['delta'][v], nan_policy='omit')[0]:.2f}")

# how many event boundaries have a neural state boundary within HALF TRs, against shifted state boundaries
near_state = np.array([np.min(np.abs(state_bounds - b)) <= HALF for b in ev_bounds])
rng = np.random.default_rng(SEED)
chance = [np.mean([np.min(np.abs(A.shift_bounds(state_bounds, data, rng.integers(2**31)) - b)) <= HALF
                   for b in ev_bounds]) for _ in range(200)]
axs[1].hist(chance, 20, color='0.7', label='state boundaries shifted')
axs[1].axvline(near_state.mean(), c='k', label='observed')
axs[1].set(xlabel=f'share of event boundaries with a state boundary within {HALF} TRs'); axs[1].legend()
plt.tight_layout(); plt.show()
''')

md(r'''
## Window size

The same contrast at several window lengths, each with and without removing every window's own mean, at one AR order (`SWEEP_ORDER`) so that the rows are comparable. Shorter windows let far windows come from shorter events and states, and place near windows more tightly on the boundary, but each window holds fewer samples, which limits the AR order (order 1 needs at least 2 samples per window; a rule of thumb is a window of at least three times the order). With order 1, d2 is a fixed decreasing function of the first AR coefficient, so the table also gives that coefficient near and far: a negative delta means the signal is less autocorrelated near boundaries.

Each row has its own group-level test against both nulls (`N_SWEEP_NULL` permutations). These are several looks at the same data, so read the table for consistency across rows rather than for the smallest p.
''')
code(r'''
import pandas as pd
sweep = pd.DataFrame(A.window_sweep(data, THREADS, SWEEP_HALVES, SWEEP_ORDER, n_null=N_SWEEP_NULL,
                                    far_gap=FAR_GAP, min_windows=MIN_WINDOWS, rng=SEED,
                                    integration=INTEGRATION, progress=False))
pd.set_option('display.width', 160)
print(sweep.round(4).to_string(index=False))
sweep.to_csv(os.path.join(OUT_DIR, f'{data.name}_{data.level}_window_sweep_order{SWEEP_ORDER}.csv'), index=False)

fig, axs = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
for ax, dm in zip(axs, (False, True)):
    for name in THREADS:
        r = sweep[(sweep.thread == name) & (sweep.demean == dm)]
        ax.plot(r.window_s, r.median_delta, 'o-', label=name)
    ax.axhline(0, c='k', lw=0.5)
    ax.set(xlabel='window length (s)', title=f"each window demeaned: {dm}")
axs[0].set_ylabel(f'median delta, AR order {SWEEP_ORDER} (bits/s)'); axs[0].legend()
plt.tight_layout(); plt.show()
''')

md(r'''
## Sensitivity to the AR order

The observed delta of both threads at each order in `SENS_ORDERS` (no nulls), with the same windows. Orders above `2 * HALF - 2` leave too few samples per window and are skipped. If the sign or size of the effect depends on the order, the result at `AR_ORDER` should not be read on its own.
''')
code(r'''
sens = {}
use_orders = [o for o in SENS_ORDERS if o <= 2 * HALF - 2]
for name, b in THREADS.items():
    sens[name] = [np.nanmedian(A.contrast(data, b, HALF, o, rng=SEED, **KW)['delta'][data.valid])
                  for o in use_orders]
    print(name, {o: round(float(m), 4) for o, m in zip(use_orders, sens[name])})
fig, ax = plt.subplots(figsize=(5, 3.5))
for name, m in sens.items():
    ax.plot(use_orders, m, 'o-', label=name)
ax.axhline(0, c='k', lw=0.5); ax.axvline(AR_ORDER, c='0.6', ls=':', label='AR_ORDER')
ax.set(xlabel='AR order', ylabel='median delta across ROIs (bits/s)', xticks=use_orders); ax.legend()
plt.show()
np.save(os.path.join(OUT_DIR, f'{data.name}_{data.level}_order_sensitivity.npy'),
        dict(orders=use_orders, HALF=HALF, **sens), allow_pickle=True)
''')

md(r'''
### On the brain

The delta of each thread on the inflated fsaverage5 surface, lateral and medial views of both hemispheres. Parcel values are painted through Schaefer's own surface annotations (`bcrit/surface.py`), which put every vertex in the right parcel; projecting the volumetric atlas onto the surface would mislabel about 28% of vertices. Red: closer to criticality near boundaries. The colour scale is symmetric and set at the 99th percentile of |delta|, so a single extreme parcel does not wash out the map; the title says how many parcels lie beyond it. Subcortical parcels have no surface and are not shown.
''')
code(r'''
from bcrit import surface
for name, res in (('event boundaries', res_A), ('neural state boundaries', res_B)):
    vals = np.where(v, res['delta'], np.nan)
    surface.plot_parcels(vals, title=f'delta, {name}', n_rois=N_ROIS, label='d2 far - near (bits/s)')
plt.show()
''')

md(r'''
## Still to add

- **Local and global states** within thread B: boundaries from GSBS per region (local) next to the whole-brain fit above (global). Existing single-subject GSBS results on Drive are listed in the project plan.
- **Sherlock**: finish `load_sherlock` in `bcrit/data.py` once the group-average file is located.
- **Single subjects**: set `LEVEL = 'sub-01'` etc. and loop; summarise across subjects with a sign-flip test on the per-subject median delta.
- **Equivalence with the MATLAB code**: not checked yet (Dora).
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python'),
                                     language_info=dict(name='python'), colab=dict(provenance=[])),
          nbformat=4, nbformat_minor=5)
for i, c in enumerate(nb['cells']):
    c['id'] = f'c{i:02d}'
json.dump(nb, open(sys.argv[1], 'w'), indent=1)
print(len(cells), 'cells')
