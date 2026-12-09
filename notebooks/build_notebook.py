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
from bcrit import data as D, analysis as A, d2, peri as P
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
AR_ORDER    = 1              # 1: the order at which d2 reliably orders timescales in windows this short
                             # (feasibility section). None: median AIC-best order, capped at 2 * HALF // 3
SENS_ORDERS = (1, 2, 3, 4)   # AR orders for the sensitivity check (observed deltas only)
DEMEAN_WINDOWS = False       # True: remove each window's own mean before fitting, so that differences in
                             # level between windows do not count as slow fluctuation (False = as in
                             # the original code, which z-scores all windows together)
FAR_GAP     = None           # minimum TRs between a far window and the nearest boundary; None = HALF

SWEEP_HALVES = (2, 3, 4)     # half-widths for the window-size sweep (windows of 4, 6, 8 TRs)
SWEEP_ORDER  = 1             # one AR order for every half-width in the sweep, so they are comparable
N_SWEEP_NULL = 50            # permutations per null in the sweep (group-level test only)

PROFILE_OFFSETS = np.arange(-10, 11)   # TRs from the boundary for the peri-boundary profiles
PROFILE_HALF    = 2          # window half-width for the profiles (windows of 4 TRs); order 1 throughout
STAY_WITHIN     = True       # profile windows may not reach the neighbouring boundary
N_PROFILE_NULL  = 500        # shifted-boundary permutations for profiles, variance and co-fluctuation
PROFILE_DATA    = 'raw'      # 'raw', or 'no_pc1': with the global anticorrelated component regressed out

STEP_HALVES  = (3, 4)        # half-widths for the step-removed contrast (a step needs a few samples per side)
STEP_PROFILE_HALF = 4        # half-width for the step-removed persistence profile
N_STEP_NULL  = 500           # permutations for the step-removed contrast and profile
TRANSITION_PHASES = {'drop': (-1, 0), 'surge': (2, 3)}   # TR offsets summarised in the transition section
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
## Demeaning and the global anticorrelated dynamics

The sweep can give opposite signs with and without per-window demeaning. One explanation: naturalistic BOLD is dominated by flips between two anticorrelated global states, with each region stepping up or down at a flip depending on its direction. Without demeaning, far windows sit at different stable levels, and those level differences count as slow fluctuation, so far looks more persistent. With demeaning, the levels are gone and the step inside a near window looks persistent. Because the steps go both ways, the average boundary-locked response cancels them, so the evoked-response control cannot catch this.

The test: regress out the first principal component across regions (which tracks the flips; `P.remove_global`) and rerun the sweep. If the two versions converge, the flips explain the divergence.
''')
code(r'''
g = P.global_component(data, 'pc1')
var_pc1 = []
for s, e in data.run_edges:
    X = data.roi_ts[data.valid, s:e]
    S = np.linalg.svd(X - X.mean(1, keepdims=True), compute_uv=False)
    var_pc1.append(S[0] ** 2 / np.sum(S ** 2))
print(f'PC1 explains {np.mean(var_pc1):.0%} of the variance across regions (mean over runs)')

fig, ax = plt.subplots(figsize=(14, 2.5))
s, e = data.run_edges[0]
ax.plot(np.arange(s, e), g[s:e], c='k', lw=0.8)
for b in state_bounds[(state_bounds >= s) & (state_bounds < e)]:
    ax.axvline(b, c='C1', lw=0.6, alpha=0.6)
for b in ev_bounds[(ev_bounds >= s) & (ev_bounds < e)]:
    ax.axvline(b, c='C0', lw=0.6, alpha=0.6, ls='--')
ax.set(xlabel='TR', ylabel='PC1 (z)', title='run 1: global component, state boundaries (orange), event boundaries (blue, dashed)')
plt.show()

ts_nopc1 = P.remove_global(data, 'pc1')
sweep_nopc1 = pd.DataFrame(A.window_sweep(data, THREADS, SWEEP_HALVES, SWEEP_ORDER, n_null=N_SWEEP_NULL,
                                          far_gap=FAR_GAP, min_windows=MIN_WINDOWS, rng=SEED,
                                          integration=INTEGRATION, progress=False, ts=ts_nopc1))
print('with PC1 regressed out:')
print(sweep_nopc1.round(4).to_string(index=False))
sweep_nopc1.to_csv(os.path.join(OUT_DIR, f'{data.name}_{data.level}_window_sweep_order{SWEEP_ORDER}_noPC1.csv'), index=False)

fig, axs = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
for ax, (lab, sw) in zip(axs, (('raw', sweep), ('PC1 regressed out', sweep_nopc1))):
    for name in THREADS:
        for dm, ls in ((False, '-'), (True, '--')):
            r = sw[(sw.thread == name) & (sw.demean == dm)]
            ax.plot(r.window_s, r.median_delta, 'o' + ls, c='C0' if name == 'A_events' else 'C1',
                    label=f'{name}, demeaned' if dm else name)
    ax.axhline(0, c='k', lw=0.5); ax.set(xlabel='window length (s)', title=lab)
axs[0].set_ylabel(f'median delta, AR order {SWEEP_ORDER} (bits/s)'); axs[0].legend(fontsize=7)
plt.tight_layout(); plt.show()
''')

md(r'''
## Peri-boundary profiles

Persistence as a function of time from the boundary, instead of one near-versus-far number. Windows of `2 * PROFILE_HALF` TRs are centred at every offset in `PROFILE_OFFSETS` from each boundary, one AR(1) model is fitted per offset and region across all boundaries, and the profile is the median across regions of the lag-1 coefficient φ (higher = more persistent = lower d2, closer to criticality). With `STAY_WITHIN`, a window after a boundary may not reach the next boundary, and one before may not reach back to the previous one, so long offsets come from long events or states (the count per offset is shown).

Critical slowing down predicts φ rising before the boundary and dropping after it. The grey band is the 2.5 to 97.5 percentile of the same profile with boundaries shifted at random (`N_PROFILE_NULL`). The pre-minus-post statistic is the mean profile before the boundary minus after it (offset 0 excluded), with a two-sided p against the same statistic under the null. Both demeaning options are shown.
''')
code(r'''
prof_ts = ts_nopc1 if PROFILE_DATA == 'no_pc1' else None
PROF = {}
for name, b in THREADS.items():
    for dm in (False, True):
        kw = dict(ts=prof_ts, demean=dm, stay_within=STAY_WITHIN)
        obs = P.profile(data, b, PROFILE_OFFSETS, PROFILE_HALF, **kw)
        null = P.profile_null(data, b, PROFILE_OFFSETS, PROFILE_HALF, N_PROFILE_NULL, rng=SEED, **kw)
        PROF[name, dm] = (obs, null)
np.save(os.path.join(OUT_DIR, f'{data.name}_{data.level}_profiles_{PROFILE_DATA}.npy'),
        {f'{k[0]}_demean{k[1]}': v for k, v in PROF.items()}, allow_pickle=True)


def plot_profiles(measure, ylabel, title):
    fig, axs = plt.subplots(2, 2, figsize=(13, 6.5), sharex=True)
    for col, dm in enumerate((False, True)):
        for row, name in enumerate(THREADS):
            ax = axs[row, col]
            obs, null = PROF[name, dm]
            m = np.nanmedian(obs[measure], 1)
            lo, hi = np.nanpercentile(null[measure], [2.5, 97.5], axis=0)
            ax.fill_between(PROFILE_OFFSETS * data.tr, lo, hi, color='0.85', label='shifted boundaries, 95%')
            ax.plot(PROFILE_OFFSETS * data.tr, m, 'o-', c='C0' if name == 'A_events' else 'C1', ms=3, label='observed')
            ax.axvline(0, c='k', lw=0.5)
            stat, p = P.pre_post(m, PROFILE_OFFSETS, null[measure])
            ax.set_title(f'{name}, demeaned: {dm}   pre - post = {stat:+.3g}, p = {p:.3f}', fontsize=9)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 1:
                ax.set_xlabel('time from boundary (s)')
            ax2 = ax.twinx(); ax2.bar(PROFILE_OFFSETS * data.tr, obs['n'], width=1.2, color='C2', alpha=0.15)
            ax2.set_yticks([])
    axs[0, 0].legend(fontsize=7, loc='lower left')
    fig.suptitle(title); plt.tight_layout(); plt.show()


plot_profiles('phi1', 'lag-1 coefficient φ (median across regions)',
              f'Persistence around boundaries ({PROFILE_DATA}; green bars: windows per offset)')
''')

md(r'''
## Variance around boundaries

Rising variance is the other classic early-warning sign of a critical transition. The z-scored signal at each offset is split into the variance within windows (each window around its own mean: fluctuation) and the variance of the window means across boundaries (how differently boundaries move the level), plus the mean level itself (the boundary-locked response, which averages out when steps go both ways). Same windows, nulls and pre-minus-post test as the profiles.
''')
code(r'''
plot_profiles('var_within', 'variance within windows (median across regions)', f'Fluctuation around boundaries ({PROFILE_DATA})')
plot_profiles('var_between', 'variance of window means across boundaries', f'Spread of levels around boundaries ({PROFILE_DATA})')
plot_profiles('level', 'mean level (z)', f'Boundary-locked response ({PROFILE_DATA})')
''')

md(r'''
## Dynamic functional connectivity

Two views, both at the level of the seven Yeo networks (network means of the regions).

1. **Co-fluctuation around boundaries.** The edge time series z_A(t) z_B(t) gives connectivity at every TR without choosing a sliding window (Esfahlani et al., 2020). Averaged at each offset from the boundaries, it shows how coupling between networks changes through a boundary; the global co-fluctuation amplitude (root sum of squares over all region pairs) shows moments of brain-wide co-activation. Each value is shown as a z-score against shifted boundaries. Default with dorsal attention is the classic anticorrelated pair.
2. **Connectivity near versus far.** Network FC (Pearson r) in the pooled near windows minus the pooled far windows of the main contrast (`HALF`, each window demeaned), tested per network pair against shifted boundaries.
''')
code(r'''
E, rss, net_names = P.cofluctuation(data, prof_ts)
iu = np.triu_indices(len(net_names), 1)
pair_names = [f'{net_names[i]}-{net_names[j]}' for i, j in zip(*iu)]
fig, axs = plt.subplots(2, 3, figsize=(16, 8), gridspec_kw=dict(width_ratios=[1, 1.4, 1.4]))
for row, (name, b) in enumerate(THREADS.items()):
    obs_rss = P.event_locked(rss, b, data, PROFILE_OFFSETS)
    null_rss = P.event_locked_null(rss, b, data, PROFILE_OFFSETS, N_PROFILE_NULL, rng=SEED)
    lo, hi = np.percentile(null_rss, [2.5, 97.5], axis=0)
    ax = axs[row, 0]
    ax.fill_between(PROFILE_OFFSETS * data.tr, lo, hi, color='0.85'); ax.plot(PROFILE_OFFSETS * data.tr, obs_rss, 'o-', ms=3)
    ax.axvline(0, c='k', lw=0.5); ax.set(title=f'{name}: global co-fluctuation (RSS)', xlabel='time from boundary (s)')

    pairs = E[iu[0], iu[1]]
    obs_p = P.event_locked(pairs, b, data, PROFILE_OFFSETS)
    null_p = P.event_locked_null(pairs, b, data, PROFILE_OFFSETS, N_PROFILE_NULL, rng=SEED)
    z = (obs_p - null_p.mean(0)) / null_p.std(0)
    ax = axs[row, 1]
    im = ax.imshow(z, aspect='auto', cmap='RdBu_r', vmin=-4, vmax=4,
                   extent=[PROFILE_OFFSETS[0] * data.tr - 1, PROFILE_OFFSETS[-1] * data.tr + 1, len(pair_names) - 0.5, -0.5])
    ax.set_yticks(range(len(pair_names))); ax.set_yticklabels(pair_names, fontsize=6)
    ax.axvline(0, c='k', lw=0.5); ax.set(title=f'{name}: network-pair co-fluctuation (z vs shifted)', xlabel='time from boundary (s)')
    plt.colorbar(im, ax=ax, fraction=0.03)

    diff, fn, ff, _ = P.fc_near_far(data, b, HALF, ts=prof_ts, far_gap=FAR_GAP, rng=SEED)
    null_fc = P.fc_near_far_null(data, b, HALF, N_PROFILE_NULL, rng=SEED, ts=prof_ts, far_gap=FAR_GAP)
    pv = np.minimum(1, 2 * np.minimum((1 + (null_fc >= diff).sum(0)) / (1 + len(null_fc)),
                                      (1 + (null_fc <= diff).sum(0)) / (1 + len(null_fc))))
    q = np.full_like(pv, np.nan); q[iu] = A.fdr_bh(pv[iu]); q.T[iu] = q[iu]
    ax = axs[row, 2]
    lim = np.nanmax(np.abs(diff[iu]))
    im = ax.imshow(np.where(np.eye(len(net_names), dtype=bool), np.nan, diff), cmap='RdBu_r', vmin=-lim, vmax=lim)
    for i, j in zip(*np.where(q < .05)):
        ax.text(j, i, '*', ha='center', va='center', fontsize=12)
    ax.set_xticks(range(len(net_names))); ax.set_xticklabels(net_names, rotation=60, fontsize=7)
    ax.set_yticks(range(len(net_names))); ax.set_yticklabels(net_names, fontsize=7)
    ax.set_title(f'{name}: FC near - far (* q < .05)'); plt.colorbar(im, ax=ax, fraction=0.04)
    i_d, i_a = net_names.index('Default'), net_names.index('DorsAttn')
    print(f'{name}: Default-DorsAttn FC near {fn[i_d, i_a]:+.3f}, far {ff[i_d, i_a]:+.3f}, '
          f'difference p = {pv[i_d, i_a]:.3f}')
plt.tight_layout(); plt.show()
''')

md(r'''
## Persistence with the step removed

The profiles above show a level step at boundaries, which dominates every near-versus-far comparison. Here each window is cleaned before fitting, in four ways, and the order-1 contrast is recomputed (vectorised, `P.contrast1`, checked against the main contrast in the tests):

- `none`: as the original code;
- `demean`: each window's own mean removed;
- `detrend`: each window's straight line removed;
- `step`: the mean on each side of the boundary removed separately, so a level step at the boundary is gone. Far windows get the same treatment with the step placed at their centre, so both sides lose the same degrees of freedom and the same small-sample bias.

If proximity to criticality differs around boundaries beyond the step itself, it should survive `step`. The step-removed persistence profile follows (windows of `2 * STEP_PROFILE_HALF` TRs, with the step removed at the boundary's position in each window).
''')
code(r'''
rows = []
for half in STEP_HALVES:
    for name, b in THREADS.items():
        for c in P.CLEAN_MODES:
            obs = P.contrast1(data, b, half, clean=c, rng=SEED)
            row = dict(thread=name, half=half, window_s=2 * half * data.tr, clean=c, n=obs.get('n', 0),
                       median_delta=np.nanmedian(obs['delta'][data.valid]),
                       share_positive=np.mean(obs['delta'][data.valid] > 0),
                       phi1_near=np.nanmedian(obs['phi1_near'][data.valid]),
                       phi1_far=np.nanmedian(obs['phi1_far'][data.valid]))
            for kind in ('shift', 'phase'):
                if row['n'] < MIN_WINDOWS:
                    row[f'p_{kind}'] = np.nan
                    continue
                null = P.contrast1_null(data, b, half, kind, N_STEP_NULL, rng=SEED, clean=c)
                _, row[f'p_{kind}'], _ = A.group_test(obs['delta'], null, data.valid)
            rows.append(row)
step_table = pd.DataFrame(rows)
print(step_table.round(4).to_string(index=False))
step_table.to_csv(os.path.join(OUT_DIR, f'{data.name}_{data.level}_step_removed_contrast.csv'), index=False)

fig, axs = plt.subplots(1, len(STEP_HALVES), figsize=(6 * len(STEP_HALVES), 3.5), sharey=True)
for ax, half in zip(np.atleast_1d(axs), STEP_HALVES):
    for k, name in enumerate(THREADS):
        r = step_table[(step_table.half == half) & (step_table.thread == name)]
        x = np.arange(len(P.CLEAN_MODES)) + (k - 0.5) * 0.35
        ax.bar(x, r.median_delta, 0.35, label=name)
        for xi, (_, rr) in zip(x, r.iterrows()):
            if rr.p_shift < .05 and rr.p_phase < .05:
                ax.text(xi, rr.median_delta, '*', ha='center', va='bottom' if rr.median_delta > 0 else 'top')
    ax.axhline(0, c='k', lw=0.5); ax.set_xticks(range(len(P.CLEAN_MODES))); ax.set_xticklabels(P.CLEAN_MODES)
    ax.set_title(f'windows of {2 * half * data.tr:.0f} s (* p < .05 under both nulls)')
np.atleast_1d(axs)[0].set_ylabel('median delta, order 1 (bits/s)'); np.atleast_1d(axs)[0].legend()
plt.tight_layout(); plt.show()
''')
code(r'''
fig, axs = plt.subplots(1, 2, figsize=(13, 3.5), sharey=True)
for ax, (name, b) in zip(axs, THREADS.items()):
    obs = P.profile(data, b, PROFILE_OFFSETS, STEP_PROFILE_HALF, clean='step', stay_within=STAY_WITHIN)
    null = P.profile_null(data, b, PROFILE_OFFSETS, STEP_PROFILE_HALF, N_STEP_NULL, rng=SEED, clean='step',
                          stay_within=STAY_WITHIN)
    m = np.nanmedian(obs['phi1'], 1)
    lo, hi = np.nanpercentile(null['phi1'], [2.5, 97.5], axis=0)
    ax.fill_between(PROFILE_OFFSETS * data.tr, lo, hi, color='0.85', label='shifted boundaries, 95%')
    ax.plot(PROFILE_OFFSETS * data.tr, m, 'o-', ms=3, c='C0' if name == 'A_events' else 'C1', label='observed')
    ax.axvline(0, c='k', lw=0.5)
    stat, pp = P.pre_post(m, PROFILE_OFFSETS, null['phi1'])
    ax.set(title=f'{name}: step removed, pre - post = {stat:+.3g}, p = {pp:.3f}', xlabel='time from boundary (s)')
axs[0].set_ylabel('lag-1 coefficient φ (median across regions)'); axs[0].legend(fontsize=7)
plt.tight_layout(); plt.show()
''')

md(r'''
## Transition dynamics

What a transition looks like in brain-wide coupling. The global co-fluctuation amplitude (RSS over all region pairs) and the network-pair co-fluctuation are averaged at each offset from the boundaries, with and without the global component (PC1), against shifted boundaries. The table summarises two phases relative to the baseline (offsets at least 6 TRs away): `drop` and `surge`, as set in `TRANSITION_PHASES` (TR offsets), with two-sided p against the null.
''')
code(r'''
versions = {'raw': None, 'no_pc1': ts_nopc1}
rows = []
fig, axs = plt.subplots(2, 2, figsize=(13, 6.5), sharex=True)
for col, (vname, vts) in enumerate(versions.items()):
    E_v, rss_v, net_v = P.cofluctuation(data, vts)
    for row_i, (name, b) in enumerate(THREADS.items()):
        obs = P.event_locked(rss_v, b, data, PROFILE_OFFSETS)
        null = P.event_locked_null(rss_v, b, data, PROFILE_OFFSETS, N_PROFILE_NULL, rng=SEED)
        lo, hi = np.percentile(null, [2.5, 97.5], axis=0)
        ax = axs[row_i, col]
        ax.fill_between(PROFILE_OFFSETS * data.tr, lo, hi, color='0.85')
        ax.plot(PROFILE_OFFSETS * data.tr, obs, 'o-', ms=3, c='C0' if name == 'A_events' else 'C1')
        ax.axvline(0, c='k', lw=0.5); ax.set_title(f'{name}, {vname}: global co-fluctuation (RSS)', fontsize=9)
        row = dict(thread=name, data=vname)
        for ph, rng_ in TRANSITION_PHASES.items():
            row[ph], row[f'p_{ph}'] = P.phase_stat(obs, PROFILE_OFFSETS, rng_, null=null)
        rows.append(row)
for ax in axs[1]:
    ax.set_xlabel('time from boundary (s)')
plt.tight_layout(); plt.show()
transition_table = pd.DataFrame(rows)
print(transition_table.round(4).to_string(index=False))
transition_table.to_csv(os.path.join(OUT_DIR, f'{data.name}_{data.level}_transition_rss.csv'), index=False)
''')
code(r'''
# network-pair co-fluctuation without the global component, z against shifted boundaries
E_v, rss_v, net_v = P.cofluctuation(data, ts_nopc1)
iu = np.triu_indices(len(net_v), 1)
pair_names = [f'{net_v[i]}-{net_v[j]}' for i, j in zip(*iu)]
fig, axs = plt.subplots(1, 2, figsize=(14, 5))
for ax, (name, b) in zip(axs, THREADS.items()):
    pairs = E_v[iu[0], iu[1]]
    obs = P.event_locked(pairs, b, data, PROFILE_OFFSETS)
    null = P.event_locked_null(pairs, b, data, PROFILE_OFFSETS, N_PROFILE_NULL, rng=SEED)
    z = (obs - null.mean(0)) / null.std(0)
    im = ax.imshow(z, aspect='auto', cmap='RdBu_r', vmin=-4, vmax=4,
                   extent=[PROFILE_OFFSETS[0] * data.tr - 1, PROFILE_OFFSETS[-1] * data.tr + 1, len(pair_names) - 0.5, -0.5])
    ax.set_yticks(range(len(pair_names))); ax.set_yticklabels(pair_names, fontsize=6)
    ax.axvline(0, c='k', lw=0.5); ax.set(title=f'{name}: network-pair co-fluctuation, PC1 removed (z)', xlabel='time from boundary (s)')
    plt.colorbar(im, ax=ax, fraction=0.03)
plt.tight_layout(); plt.show()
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
- **Single subjects**: see `notebooks/single_subjects.ipynb`.
- **Single subjects and Sherlock** for the profile, variance and connectivity analyses as well.
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python'),
                                     language_info=dict(name='python'), colab=dict(provenance=[])),
          nbformat=4, nbformat_minor=5)
for i, c in enumerate(nb['cells']):
    c['id'] = f'c{i:02d}'
json.dump(nb, open(sys.argv[1], 'w'), indent=1)
print(len(cells), 'cells')
