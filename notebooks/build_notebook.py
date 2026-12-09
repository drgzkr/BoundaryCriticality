import json, sys

cells = []
def md(s): cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
def code(s): cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Criticality at boundaries

Are BOLD dynamics closer to criticality around boundaries than inside events? This notebook measures proximity to criticality, d2 (Sooter et al., 2026, PNAS; Python port in `bcrit/d2.py`), in windows around boundaries and in windows of the same length inside events, region by region, and compares the two against two nulls.

Two threads run on the same data, windows and nulls:

- **Thread A, event boundaries**: annotated by observers, shifted by the haemodynamic lag.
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
sys.path.insert(0, REPO)

import numpy as np
import matplotlib.pyplot as plt
from bcrit import data as D, analysis as A, d2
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

HALF_A      = 5              # thread A window half-width in TRs: windows are 2 * HALF_A TRs long
HALF_B      = None           # thread B: None picks the largest half-width (<= HALF_A) that leaves
                             # MIN_WINDOWS far windows; neural states are often too short for HALF_A
MIN_WINDOWS = 20             # fewer near or far windows than this and a thread is not run
EVENT_LAG_S = 4.5            # thread A only: haemodynamic lag added to stimulus-time boundaries
AR_ORDER    = None           # None: the median AIC-best order across ROIs (feasibility section)
N_NULL      = 100            # permutations per null; about 20-40 s each for 400 ROIs
INTEGRATION = 'grid'         # 'grid' (fast) or 'quad' (as in the MATLAB code, about 8x slower)
SEED        = 0

OUT_DIR = '/content/drive/My Drive/BoundaryCriticality_results' if IN_COLAB else '../results'
os.makedirs(OUT_DIR, exist_ok=True)
''')

md(r'''
## Bring your own data

Two ways in. Either one 4-D image per run (NIfTI, or `.npy` with a reference NIfTI on the same grid), which is parcellated here with the Schaefer atlas, or ROI x time arrays per run that you have already extracted. Boundary onsets are per run, in TRs or seconds from the run start, in **stimulus time** (the lag is added below). Set `DATASET = 'custom'` in Parameters and fill in the function; it is only called when `DATASET = 'custom'`.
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
ax.set(xlabel='TR', ylabel='z', title=f'{data.name}, run 1: five ROIs and event boundaries (stimulus time)')
plt.show()
''')

md(r'''
### Are the StudyForrest annotations already lag-shifted?

The event TRs come from `StudyForrest_annotations.npy`. The HippoDirector notebook built its boundaries from the per-run `.tsv` files and added 4.5 s itself, so the `.npy` may or may not include the lag. This cell compares the two; if the `.npy` boundaries sit 2 to 3 TRs after the `.tsv` onsets, set `EVENT_LAG_S = 0`.
''')
code(r'''
if DATASET == 'studyforrest':
    import pandas as pd
    run = data.meta['runs'][0]
    try:
        tsv = pd.read_csv(D.DRIVE / D.SF['event_tsv'].format(run=run), sep='\t')
        print('tsv columns:', list(tsv.columns))
        onset_col = 'onset' if 'onset' in tsv.columns else tsv.columns[0]
        tsv_tr = np.floor(tsv[onset_col].astype(float).values / data.tr).astype(int)
        npy_tr = data.event_bounds[data.event_bounds < data.run_edges[0][1]]
        print('first tsv onsets (TR, no lag):', tsv_tr[:10])
        print('first npy boundaries (TR):    ', npy_tr[:10])
    except Exception as err:
        print('could not compare:', err)
''')

md(r'''
## Feasibility

The measure was built on spike counts in 40 ms bins. Three checks before trusting it on BOLD:

1. **Simulation.** Neural AR(1) processes with time constants from 0.5 to 20 s (longer is closer to criticality), convolved with the HRF and sampled at this TR. Does d2 still order them? A Spearman rho near 1 says yes.
2. **AR order.** The AIC-best order per ROI on the whole series.
3. **Split-half reliability.** Near-boundary d2 from two random halves of the boundaries, correlated across ROIs.
''')
code(r'''
sim_whole = A.feasibility_sim(tr=data.tr)
sim_win = A.feasibility_sim(tr=data.tr, window_s=2 * HALF_A * data.tr, n_windows=60)
print(f"whole series: rho sampled {sim_whole['rho_sampled']:.2f}, after HRF {sim_whole['rho_bold']:.2f}")
print(f"60 pooled windows of {2 * HALF_A} TRs: rho sampled {sim_win['rho_sampled']:.2f}, after HRF {sim_win['rho_bold']:.2f}")

fig, ax = plt.subplots(figsize=(5, 3.5))
for res, ls, lab in ((sim_whole, '-', 'whole series'), (sim_win, '--', 'pooled windows')):
    ax.plot(res['taus'], res['d2_sampled'], 'o' + ls, c='C0', label=f'neural, {lab}')
    ax.plot(res['taus'], res['d2_bold'], 's' + ls, c='C1', label=f'BOLD, {lab}')
ax.set(xscale='log', xlabel='neural time constant (s)', ylabel='d2 (bits/s)')
ax.legend(fontsize=7); plt.show()
''')
code(r'''
orders = A.select_order(data, max_order=8)
order_vals = np.array(list(orders.values()))
if AR_ORDER is None:
    AR_ORDER = int(np.median(order_vals))
print('AIC-best orders across ROIs (1, 2, ...):', np.bincount(order_vals)[1:], '-> AR_ORDER =', AR_ORDER)
# The order is capped per thread so that each window is at least 3 times longer than the model order
# (see run_thread); both threads report the order they used.
''')
code(r'''
ev_bounds = A.lag_bounds(data.event_bounds, data, EVENT_LAG_S)
rho, _ = A.split_half(data, ev_bounds, HALF_A, min(AR_ORDER, 2 * HALF_A // 3), rng=SEED, integration=INTEGRATION)
print(f'split-half reliability of near-boundary d2 across ROIs (event boundaries): rho = {rho:.2f}')
''')

md(r'''
## The shared analysis

Both threads call this. Each uses its own window half-width, and caps the AR order so that windows are at least three times longer than the model order. It computes the observed contrast, both nulls, one-sided permutation p-values with FDR across ROIs, and the control with the boundary-locked average response removed.
''')
code(r'''
def run_thread(name, bounds, half):
    near, far = A.windows(bounds, data, half)
    n = min(len(near), len(far))
    order = max(1, min(AR_ORDER, 2 * half // 3))
    print(f'{name}: {len(bounds)} boundaries; windows of {2 * half} TRs; {len(near)} near and {len(far)} far '
          f'(balanced to {n} each); AR order {order}')
    if n < MIN_WINDOWS:
        print(f'  fewer than {MIN_WINDOWS} windows on one side: not run')
        return None
    obs = A.contrast(data, bounds, half, order, integration=INTEGRATION, rng=SEED)
    null_shift = A.null_deltas(data, bounds, 'shift', N_NULL, half, order, rng=SEED, integration=INTEGRATION)
    null_phase = A.null_deltas(data, bounds, 'phase', N_NULL, half, order, rng=SEED + 1, integration=INTEGRATION)
    cleaned = A.remove_boundary_response(data, bounds, half)
    ctrl = A.contrast(data, bounds, half, order, ts=cleaned, integration=INTEGRATION, rng=SEED)
    res = dict(half=half, order=order, n_windows=n, near=obs['near'], far=obs['far'], delta=obs['delta'], delta_no_evoked=ctrl['delta'],
               p_shift=A.p_greater(obs['delta'], null_shift), p_phase=A.p_greater(obs['delta'], null_phase),
               null_shift=null_shift, null_phase=null_phase, bounds=np.asarray(bounds))
    res['q_shift'], res['q_phase'] = A.fdr_bh(res['p_shift']), A.fdr_bh(res['p_phase'])
    return res


def report(name, res):
    if res is None:
        return
    v = data.valid
    d = res['delta'][v]
    print(f"{name}: median delta {np.nanmedian(d):+.4f} bits/s; "
          f"delta > 0 in {np.mean(d > 0):.0%} of ROIs; "
          f"q < .05: {np.sum(res['q_shift'][v] < .05)} ROIs (shift null), "
          f"{np.sum(res['q_phase'][v] < .05)} (phase null); "
          f"median delta without evoked response {np.nanmedian(res['delta_no_evoked'][v]):+.4f}")
    nets = data.network()[v]
    fig, axs = plt.subplots(1, 2, figsize=(13, 3.5))
    u = list(dict.fromkeys(nets))
    axs[0].boxplot([d[nets == n] for n in u], labels=u)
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
    params = dict(HALF_A=HALF_A, HALF_B=HALF_B, MIN_WINDOWS=MIN_WINDOWS, EVENT_LAG_S=EVENT_LAG_S, AR_ORDER=AR_ORDER, N_NULL=N_NULL,
                  INTEGRATION=INTEGRATION, SEED=SEED, N_ROIS=N_ROIS, FLAVOUR=FLAVOUR)
    np.savez_compressed(os.path.join(OUT_DIR, tag + '.npz'), labels=data.labels, params=str(params), **res)
    print('saved', os.path.join(OUT_DIR, tag + '.npz'))
''')

md(r'''
## Thread A: event boundaries

Annotated boundaries, moved into brain time by `EVENT_LAG_S`.
''')
code(r'''
res_A = run_thread('A_events', ev_bounds, HALF_A)
report('Thread A: event boundaries', res_A)
save('A_events', res_A)
''')

md(r'''
## Thread B: neural state boundaries

GSBS on the ROI x time matrix, fitted per run: global neural states across all ROIs. The boundaries are found in the brain data, so no lag is added. Fitting can take several minutes per run and is cached on Drive.

Neural states are often shorter than the event windows allow: a far window needs at least `4 * half` TRs between two boundaries. With `HALF_B = None` the half-width is chosen as the largest that still leaves `MIN_WINDOWS` far windows, and printed.

Local states (GSBS per region, one boundary set per ROI) come later: `A.contrast` already accepts a list of boundary arrays, one per ROI.
''')
code(r'''
cache = os.path.join(OUT_DIR, f'{data.name}_{data.level}_gsbs_bounds.npy')
if os.path.exists(cache):
    state_bounds = np.load(cache)
else:
    state_bounds, _ = A.gsbs_bounds(data, show_progress=True)
    np.save(cache, state_bounds)
print(f'{len(state_bounds)} neural state boundaries; median state length '
      f'{np.median(np.diff(state_bounds)) * data.tr:.1f} s')
''')
code(r'''
half_B = HALF_B or A.largest_half(state_bounds, data, HALF_A, MIN_WINDOWS)
res_B = run_thread('B_states', state_bounds, half_B) if half_B else None
if not half_B:
    print('no half-width leaves enough far windows: states are too short for a near/far contrast')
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

# how many event boundaries have a neural state boundary within HALF_A TRs
near_state = np.array([np.min(np.abs(state_bounds - b)) <= HALF_A for b in ev_bounds])
axs[1].bar([f'event boundaries\nwith a state boundary\nwithin {HALF_A} TRs', 'without'],
           [near_state.sum(), (~near_state).sum()])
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
