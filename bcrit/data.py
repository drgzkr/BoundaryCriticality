"""Datasets, all reduced to one structure: `BoundaryData`.

Every analysis in this package reads only a `BoundaryData`, so adding a dataset means writing one
function that returns one. Three routes in:

    from_arrays(...)        ROI x time arrays per run and boundary onsets per run, from anywhere
    from_niftis(...)        one 4-D NIfTI per run plus boundary onsets: parcellated here (Schaefer)
    load('studyforrest', level='group')     a registered loader; see LOADERS

To register a new dataset, write a function that ends in `from_arrays` or `from_niftis`, decorate it
with `@register('name')`, and it becomes available as `load('name', ...)` in the notebook.

Paths are relative to the Google Drive root on Colab and follow the notebooks they came from (see
the data table in the project plan). Nothing here writes to the data folders.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import zscore

DRIVE = Path('/content/drive/My Drive')


@dataclass
class BoundaryData:
    name: str
    level: str                   # 'group' or a subject label such as 'sub-01'
    tr: float                    # seconds
    roi_ts: np.ndarray           # (n_rois, T), z-scored within each run, runs concatenated
    labels: np.ndarray           # (n_rois,) region names
    run_starts: list             # first TR of each run on the concatenated timeline
    event_bounds: np.ndarray     # TR indices of annotated event boundaries, as stored in the dataset
    meta: dict = field(default_factory=dict)   # 'event_lag_included_s': lag already in event_bounds

    @property
    def event_lag_included_s(self):
        """Haemodynamic lag (s) already contained in event_bounds; 0 means stimulus time."""
        return float(self.meta.get('event_lag_included_s', 0.0))

    @property
    def T(self):
        return self.roi_ts.shape[1]

    @property
    def run_edges(self):
        """[(start, stop), ...] for each run."""
        s = list(self.run_starts) + [self.T]
        return list(zip(s[:-1], s[1:]))

    @property
    def valid(self):
        """ROIs with data (no NaN rows)."""
        return ~np.isnan(self.roi_ts).any(1)

    def network(self):
        """Yeo network name per ROI, for Schaefer labels such as '7Networks_LH_Vis_1'."""
        return np.array([l.split('_')[2] if l.count('_') >= 3 else l for l in self.labels])

    def summary(self):
        return (f'{self.name} ({self.level}): {self.roi_ts.shape[0]} ROIs ({self.valid.sum()} with data), '
                f'{self.T} TRs in {len(self.run_starts)} runs, TR {self.tr} s, '
                f'{len(self.event_bounds)} event boundaries')


# --------------------------------------------------------------------------------------------------
# Generic constructors
# --------------------------------------------------------------------------------------------------
def from_arrays(name, tr, runs, event_onsets=None, labels=None, level='group', onset_unit='tr', meta=None):
    """BoundaryData from per-run ROI x time arrays.

    runs          list of (n_rois, T_run) arrays, one per run, in order
    event_onsets  list (one entry per run) of boundary onsets within that run, or None
    onset_unit    'tr' (indices) or 's' (seconds from run start; converted with floor(onset / tr))
    """
    parts, starts, bounds, t = [], [], [], 0
    for i, r in enumerate(runs):
        r = np.asarray(r, float)
        z = np.full_like(r, np.nan)
        ok = (~np.isnan(r).any(1)) & (np.nanstd(r, 1) > 0)
        z[ok] = zscore(r[ok], axis=1)
        parts.append(z)
        starts.append(t)
        if event_onsets is not None:
            on = np.asarray(event_onsets[i], float)
            idx = np.floor(on / tr).astype(int) if onset_unit == 's' else on.astype(int)
            idx = idx[(idx >= 0) & (idx < r.shape[1])]
            bounds.append(idx + t)
        t += r.shape[1]
    roi_ts = np.concatenate(parts, 1)
    labels = np.asarray(labels if labels is not None else [f'roi{i + 1}' for i in range(roi_ts.shape[0])])
    eb = np.unique(np.concatenate(bounds)) if bounds else np.array([], int)
    return BoundaryData(name, level, float(tr), roi_ts, labels, starts, eb, meta or {})


def schaefer(reference_img, n_rois=400, networks=7):
    """Schaefer atlas resampled to the data grid (nearest neighbour) and its labels."""
    from nilearn import datasets, image
    a = datasets.fetch_atlas_schaefer_2018(n_rois=n_rois, yeo_networks=networks, resolution_mm=2)
    labels = [l.decode() if isinstance(l, bytes) else l for l in a['labels']]
    labels = np.array([l for l in labels if l != 'Background'])
    img = image.resample_to_img(image.load_img(a['maps']), reference_img, interpolation='nearest',
                                force_resample=True, copy_header=True)
    return np.asarray(img.get_fdata()).astype(int), labels


def roi_means(data4d, atlas, n_rois):
    """(n_rois, T) mean over each parcel's non-zero voxels; NaN rows for parcels without data."""
    T = data4d.shape[-1]
    flat = data4d.reshape(-1, T)
    a = atlas.reshape(-1)
    out = np.full((n_rois, T), np.nan)
    for r in range(1, n_rois + 1):
        x = np.nan_to_num(np.asarray(flat[a == r], np.float32))
        x = x[np.abs(x).sum(1) != 0]
        if len(x):
            out[r - 1] = x.mean(0)
    return out


def _load_4d(src):
    """4-D float32 array from a NIfTI path, a .npy path, or an array."""
    if isinstance(src, (str, Path)) and str(src).endswith('.npy'):
        try:
            return np.asarray(np.load(src, mmap_mode='r'), np.float32)
        except ValueError:                       # object array: cannot be memory-mapped
            return np.asarray(np.load(src, allow_pickle=True), np.float32)
    if isinstance(src, (str, Path)):
        from nilearn import image
        return image.load_img(str(src)).get_fdata(dtype=np.float32, caching='unchanged')
    return np.asarray(src, np.float32)


def from_niftis(name, tr, run_files, event_onsets=None, reference=None, n_rois=400, level='group',
                onset_unit='tr', meta=None):
    """BoundaryData from one 4-D image per run (NIfTI or .npy), parcellated with Schaefer `n_rois`.
    `reference` is a NIfTI on the same grid, needed when the runs are .npy arrays."""
    from nilearn import image
    ref = image.load_img(str(reference or run_files[0]))
    if ref.ndim == 4:
        ref = image.index_img(ref, 0)
    atlas, labels = schaefer(ref, n_rois)
    runs = [roi_means(_load_4d(f), atlas, n_rois) for f in run_files]
    return from_arrays(name, tr, runs, event_onsets, labels, level, onset_unit, meta)


# --------------------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------------------
LOADERS = {}


def register(name):
    def deco(fn):
        LOADERS[name] = fn
        return fn
    return deco


def load(name, **kw):
    if name not in LOADERS:
        raise KeyError(f'unknown dataset {name!r}; registered: {sorted(LOADERS)}')
    return LOADERS[name](**kw)


# --------------------------------------------------------------------------------------------------
# StudyForrest
# --------------------------------------------------------------------------------------------------
SF = dict(
    tr=2.0,
    subjects=['sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-05', 'sub-06', 'sub-09', 'sub-10', 'sub-14',
              'sub-15', 'sub-16', 'sub-17', 'sub-18', 'sub-19', 'sub-20'],
    runs=(1, 2, 3, 5, 6, 7, 8),           # run 4 was used to fit the hyperalignment
    group_hyper='StudyForrest_Data/preGSBS_run-{run}_wholeBrain_mean.npy',
    reference='StudyForrest_Data/sub-01_movie_run-1_hyperaligned.nii',
    annotations='StudyForrest_Data/StudyForrest_annotations.npy',
    sub_hyper='StudyForrest_Data/SingleSubject/hyperaligned/{sub}_movie_run-{run}_hyperaligned.nii',
    sub_native=('StudyForrest_Data/SingleSubject/non_hyperaligned/waligned_{sub}_ses-movie_task-movie'
                '_run-{run}_space-T1w_desc-unsmDenoised_bold.nii'),
    event_tsv='Hippocampal_Director/StudyForrest_Annotations/events run{run}.tsv',
    # The annotations dictionary already contains the 4.5 s lag: its boundaries are floor((t + 4.5) / 2)
    # of the .tsv onsets t (2 to 3 TRs later), checked in the notebook run of 9 December 2026.
    event_lag_included_s=4.5,
    gsbs_global_sub='Hippocampal_Director/StudyForrest_SingleSubGlobalGSBS_Results/GSBS_{sub}_run{run}Schaefer_400_ROIs.npy',
)


def discover_subject_files(root, exts=('.nii', '.nii.gz', '.npy')):
    """Find single-subject run files anywhere under `root` by the subject and run in their names
    (sub-01 / sub01, run-1 / run1 / run_1). Returns a DataFrame-like list of dicts with subject, run,
    flavour ('hyper' if the path mentions hyperalignment, otherwise 'native') and path, sorted.
    Files without both a subject and a run in their name are ignored."""
    import re
    root = Path(root)
    out = []
    for f in root.rglob('*'):
        name = f.name.lower()
        if not f.is_file() or not name.endswith(exts):
            continue
        ms = re.search(r'sub[-_]?(\d+)', name)
        mr = re.search(r'run[-_]?(\d+)', name)
        if not (ms and mr):
            continue
        rel = str(f.relative_to(root)).lower()
        flavour = 'hyper' if ('hyper' in rel and 'non_hyper' not in rel and 'non-hyper' not in rel
                              and 'nonhyper' not in rel) else 'native'
        if 'loo' in rel:
            flavour += '_loo'
        out.append(dict(subject=f'sub-{int(ms.group(1)):02d}', run=int(mr.group(1)), flavour=flavour, path=str(f)))
    return sorted(out, key=lambda r: (r['flavour'], r['subject'], r['run']))


def studyforrest_event_onsets(runs, drive=DRIVE):
    """Event boundary TRs per run from the annotations dictionary (non-zero entries of 'event')."""
    ann = np.load(drive / SF['annotations'], allow_pickle=True).item()
    return [np.where(np.asarray(ann[r]['event']) != 0)[0] for r in runs]


@register('studyforrest')
def load_studyforrest(level='group', flavour='hyper', runs=SF['runs'], n_rois=400, drive=DRIVE, files=None):
    """level 'group': the group-averaged hyperaligned arrays used in the Flipping paper.
    level 'sub-XX': one subject, flavour 'hyper' (hyperaligned) or 'native'. `files` (one path per run,
    in the order of `runs`) overrides the default locations, e.g. from discover_subject_files."""
    drive = Path(drive)
    if files is not None:
        files = [Path(f) for f in files]
    elif level == 'group':
        files = [drive / SF['group_hyper'].format(run=r) for r in runs]
    else:
        key = 'sub_hyper' if flavour == 'hyper' else 'sub_native'
        files = [drive / SF[key].format(sub=level, run=r) for r in runs]
    # the atlas is resampled to the subject's own first run when it is a NIfTI, in case single-subject
    # files are not on the group grid; the group arrays (.npy) need the group reference image
    ref = files[0] if level != 'group' and not str(files[0]).endswith('.npy') else drive / SF['reference']
    return from_niftis('StudyForrest', SF['tr'], files, studyforrest_event_onsets(runs, drive),
                       reference=ref, n_rois=n_rois, level=level,
                       meta=dict(runs=list(runs), flavour=flavour if level != 'group' else 'hyper',
                                 event_lag_included_s=SF['event_lag_included_s']))


# --------------------------------------------------------------------------------------------------
# Sherlock (to fill in)
# --------------------------------------------------------------------------------------------------
SHERLOCK = dict(
    tr=1.5,                                 # Chen et al. (2017); check against the file headers
    scenes='Hippocampal_Director/Sherlock_Annotations/movie_scenes_continued.csv',   # 'Onset' in TRs
    group=None,                             # group-average file: not located yet
    subject=None,                           # single-subject files: Luna's Drive copy (BoundaryReinstatement)
)


@register('sherlock')
def load_sherlock(level='group', n_rois=400, drive=DRIVE):
    """Sherlock in the same form as StudyForrest. To finish it: set SHERLOCK['group'] and
    SHERLOCK['subject'] to the file paths, check whether the scene onsets are on the concatenated
    timeline of both runs or per run, and return from_niftis(...) as load_studyforrest does."""
    raise NotImplementedError('Sherlock loader not written yet; see the docstring and the project plan')
