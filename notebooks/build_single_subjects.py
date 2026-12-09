"""Writes notebooks/single_subjects.ipynb: python notebooks/build_single_subjects.py notebooks/single_subjects.ipynb"""
import json, sys

cells = []
def md(s): cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
def code(s): cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r'''
# Criticality and transitions at boundaries: single subjects

The group-average analyses (`boundary_criticality.ipynb`) on every StudyForrest subject separately, then tested across subjects. Averaging across people smooths the level steps at boundaries; in single subjects only the HRF blurs them.

Per subject and per thread (A: event boundaries, B: neural state boundaries), `bcrit.subjects.summarise` computes:

- the order-1 near-versus-far contrast with each window cleaning (`none`, `demean`, `detrend`, `step`);
- the persistence profile around boundaries, without cleaning and with the step removed;
- the within-window variance profile;
- the global co-fluctuation (RSS) around boundaries.

Each value is the subject's observed value minus the mean of that subject's own shifted-boundary null, so 0 means no effect beyond chance. Across subjects: mean, standard error and a two-sided sign-flip test.

Subjects are processed one at a time and each summary is saved on Drive, so the notebook can be stopped and rerun; finished subjects are loaded, not recomputed. Parcellated data and state boundaries are cached too.
''')

md('## Setup')
code(r'''
import os, sys, subprocess
IN_COLAB = 'google.colab' in sys.modules

if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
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
for name in [m for m in sys.modules if m == 'bcrit' or m.startswith('bcrit.')]:
    del sys.modules[name]

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from bcrit import data as D, analysis as A, peri as P, subjects as S
commit = subprocess.run(['git', '-C', REPO, 'log', '-1', '--format=%h %s'], capture_output=True, text=True).stdout.strip()
print('code from', REPO, '| commit', commit or 'unknown')
''')

md('## Parameters')
code(r'''
SUBJECT_DIR = None                   # a folder of single-subject run files, e.g.
                                     # '/content/drive/My Drive/<folder>'; files are found by the sub-XX and
                                     # run-N in their names. None: the default StudyForrest_Data locations
SUBJECTS   = D.SF['subjects']        # or a few first, e.g. ['sub-01', 'sub-02']
FLAVOUR    = 'native'                # 'native' (all 8 runs, matches the existing GSBS fits) or 'hyper'
RUNS       = S.SF_ALL_RUNS if FLAVOUR == 'native' else D.SF['runs']
N_ROIS     = 400

REUSE_EXISTING_GSBS = True           # reuse the single-subject GSBS fits already on Drive where run lengths
                                     # match (fitted on native data; their script included the background,
                                     # label 0, as a 401st feature). False: fit every run here (slow)

HALF            = 4                  # main contrast windows: 2 * HALF TRs
PROFILE_HALF    = 2                  # profile windows without cleaning
STEP_HALF       = 4                  # profile windows with the step removed
PROFILE_OFFSETS = np.arange(-10, 11)
N_SUBJ_NULL     = 100                # shifted-boundary permutations per subject (used for the correction)
SEED            = 0

OUT_DIR   = '/content/drive/My Drive/BoundaryCriticality_results' if IN_COLAB else '../results'
CACHE_DIR = os.path.join(OUT_DIR, 'cache')
SUMMARY_DIR = os.path.join(OUT_DIR, f'single_subjects_{FLAVOUR}')
os.makedirs(SUMMARY_DIR, exist_ok=True)
''')

md(r'''
## The files

With `SUBJECT_DIR` set, every file under it with a subject and a run in its name is listed, by flavour (hyperaligned if its path mentions it, otherwise native; leave-one-out averages are marked and not used). Check that the table shows the subjects and runs you expect before running the loop.
''')
code(r'''
FILES = None
if SUBJECT_DIR:
    found = pd.DataFrame(D.discover_subject_files(SUBJECT_DIR))
    if found.empty:
        print('no files with sub-XX and run-N in their names under', SUBJECT_DIR)
    else:
        print(found.groupby(['flavour', 'subject']).run.apply(lambda r: ' '.join(map(str, sorted(r)))).to_string())
        use = found[found.flavour == FLAVOUR]
        FILES = {s: g.set_index('run').path.to_dict() for s, g in use.groupby('subject')}
        missing = {s: [r for r in RUNS if r not in FILES.get(s, {})] for s in SUBJECTS}
        missing = {s: m for s, m in missing.items() if m}
        if missing:
            print('subjects missing runs (skipped):', missing)
''')

md(r'''
## Per subject

Each subject: load (cached), event boundaries (the StudyForrest annotations already contain the lag), state boundaries (existing fits or new ones, cached), summary (saved). A subject whose files are missing is skipped with a message.
''')
code(r'''
SUMMARIES, SOURCES = {}, {}
for sub in SUBJECTS:
    f = os.path.join(SUMMARY_DIR, f'{sub}.npy')
    if os.path.exists(f):
        SUMMARIES[sub] = np.load(f, allow_pickle=True).item()
        print(f'{sub}: loaded saved summary')
        continue
    try:
        files = None
        if FILES is not None:
            files = [FILES[sub][r] for r in RUNS]          # KeyError if a run is missing: skipped below
        d = S.subject_data(sub, FLAVOUR, RUNS, N_ROIS, cache_dir=CACHE_DIR, files=files)
    except Exception as err:
        print(f'{sub}: skipped, could not load ({err})')
        continue
    ev, lag = A.event_bounds_in_brain_time(d)
    st, src = S.subject_state_bounds(d, sub, CACHE_DIR, REUSE_EXISTING_GSBS)
    SOURCES[sub] = src
    summ = S.summarise(d, {'A_events': ev, 'B_states': st}, half=HALF, profile_half=PROFILE_HALF,
                       step_half=STEP_HALF, offsets=PROFILE_OFFSETS, n_null=N_SUBJ_NULL, rng=SEED)
    summ['meta'] = dict(T=d.T, tr=d.tr, n_valid=int(d.valid.sum()), n_event=len(ev), n_state=len(st), gsbs_source=src,
                        median_state_s=float(np.median(np.diff(np.unique(st))) * d.tr))
    np.save(f, summ, allow_pickle=True)
    SUMMARIES[sub] = summ
    print(f"{sub}: {d.T} TRs, {len(ev)} event and {len(st)} state boundaries "
          f"(median state {summ['meta']['median_state_s']:.0f} s; GSBS: {', '.join(sorted(set(src)))})")
print(f'{len(SUMMARIES)} subjects')
''')

md(r'''
## Across subjects: persistence near versus far, by window cleaning

Per subject, the median across regions of delta (d2 far minus near, order 1), corrected by the subject's own null. Positive: closer to criticality near boundaries. The question is whether anything survives `step`.
''')
code(r'''
subs = list(SUMMARIES)
OFFS = SUMMARIES[subs[0]]['offsets']
TR = SUMMARIES[subs[0]]['meta'].get('tr', 2.0)
rows = []
for name in ('A_events', 'B_states'):
    for c in P.CLEAN_MODES:
        x = np.array([SUMMARIES[s][name][f'delta_{c}'] for s in subs])
        m, p, n = S.sign_flip(x, rng=SEED)
        rows.append(dict(thread=name, clean=c, mean=m, sem=np.nanstd(x, ddof=1) / np.sqrt(n), n=n,
                         share_positive=np.nanmean(x > 0), p_signflip=p))
across = pd.DataFrame(rows)
print(across.round(4).to_string(index=False))
across.to_csv(os.path.join(OUT_DIR, f'single_subjects_{FLAVOUR}_contrast.csv'), index=False)

fig, ax = plt.subplots(figsize=(8, 3.5))
for k, name in enumerate(('A_events', 'B_states')):
    r = across[across.thread == name]
    x = np.arange(len(P.CLEAN_MODES)) + (k - 0.5) * 0.35
    ax.bar(x, r['mean'], 0.35, yerr=r['sem'], label=name, capsize=3)
    for s in subs:
        ax.scatter(x, [SUMMARIES[s][name][f'delta_{c}'] for c in P.CLEAN_MODES], s=6, c='k', alpha=0.4, zorder=3)
    for xi, (_, rr) in zip(x, r.iterrows()):
        if rr.p_signflip < .05:
            ax.text(xi, ax.get_ylim()[1] * 0.9, '*', ha='center')
ax.axhline(0, c='k', lw=0.5); ax.set_xticks(range(len(P.CLEAN_MODES))); ax.set_xticklabels(P.CLEAN_MODES)
ax.set_ylabel('delta beyond null (bits/s)'); ax.legend(); ax.set_title('per subject (dots), mean ± sem, * sign-flip p < .05')
plt.tight_layout(); plt.show()
''')

md(r'''
## Across subjects: profiles

Mean across subjects of each null-corrected curve (0 = chance), ± sem, with the sign-flip p at each offset marked where it is below 0.05 (uncorrected; read the shape, not single points). The before-minus-after difference of each subject's curve is tested across subjects too.
''')
code(r'''
def across_curve(key, ax, title, ylabel):
    for name, col in (('A_events', 'C0'), ('B_states', 'C1')):
        X = np.array([SUMMARIES[s][name][key] for s in subs])
        m, p, n = S.sign_flip(X, rng=SEED)
        se = np.nanstd(X, 0, ddof=1) / np.sqrt(n)
        t = OFFS * TR
        ax.fill_between(t, m - se, m + se, color=col, alpha=0.2)
        ax.plot(t, m, '-', c=col, label=name)
        ax.plot(t[p < .05], m[p < .05], 'o', c=col, ms=4)
        pre, post = OFFS < 0, OFFS > 0
        d_pp = np.nanmean(X[:, pre], 1) - np.nanmean(X[:, post], 1)
        mp, pp, _ = S.sign_flip(d_pp, rng=SEED)
        print(f'{title}, {name}: pre - post = {mp:+.4f}, sign-flip p = {pp:.3f} (n = {n})')
    ax.axhline(0, c='k', lw=0.5); ax.axvline(0, c='k', lw=0.5)
    ax.set(title=title, xlabel='time from boundary (s)', ylabel=ylabel); ax.legend(fontsize=7)


fig, axs = plt.subplots(2, 2, figsize=(13, 7))
across_curve('phi_none', axs[0, 0], 'persistence, no cleaning', 'φ beyond null')
across_curve('phi_step', axs[0, 1], 'persistence, step removed', 'φ beyond null')
across_curve('var_within', axs[1, 0], 'variance within windows', 'variance beyond null')
across_curve('rss', axs[1, 1], 'global co-fluctuation (RSS)', 'z against shifted boundaries')
plt.tight_layout(); plt.show()
''')

md(r'''
## Notes

- The GSBS source per run is stored in each subject's summary (`meta['gsbs_source']`). With `REUSE_EXISTING_GSBS = True`, existing fits are used where their run length matches; they included the background as a feature.
- Saved summaries are not recomputed when parameters change. Delete `SUMMARY_DIR` (or change `FLAVOUR`) after changing `HALF`, the profile settings or `N_SUBJ_NULL`.
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python'),
                                     language_info=dict(name='python'), colab=dict(provenance=[])),
          nbformat=4, nbformat_minor=5)
for i, c in enumerate(nb['cells']):
    c['id'] = f's{i:02d}'
json.dump(nb, open(sys.argv[1], 'w'), indent=1)
print(len(cells), 'cells')
