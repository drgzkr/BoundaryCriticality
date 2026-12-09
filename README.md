# BoundaryCriticality

Are brain dynamics closer to criticality around event boundaries and neural state boundaries than inside events? Proximity to criticality is measured with d2 (Sooter et al., 2026, PNAS), ported here from MATLAB to Python, on StudyForrest and Sherlock fMRI, single subjects and group averages.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/drgzkr/BoundaryCriticality/blob/main/notebooks/boundary_criticality.ipynb)

Project notes (question, plan, decisions, log): Obsidian vault, `Projects/BoundaryCriticality/`.

## What is here

| Path | What it does |
|---|---|
| `bcrit/d2.py` | Port of `src/` from [prox_crit_toolkit](https://github.com/sam-sooter/prox_crit_toolkit): AR fits (Yule-Walker, maximum likelihood), the critical manifold, and `calc_db` |
| `bcrit/data.py` | Every dataset as one `BoundaryData` (ROI x time, runs, event boundaries); StudyForrest loader, Sherlock stub, `from_arrays` and `from_niftis` for any other data |
| `bcrit/analysis.py` | Boundary lags, GSBS boundaries, near and far windows, the d2 contrast, shift and phase-randomised nulls, FDR, evoked-response control, feasibility checks |
| `bcrit/surface.py` | Parcel values on the inflated fsaverage5 surface through Schaefer's surface annotations (exact, unlike projecting the volumetric atlas) |
| `bcrit/peri.py` | Around boundaries: persistence profiles (vectorised AR(1)), window cleaning (demean, detrend, step removal), variance, co-fluctuation and network FC, global-component removal |
| `bcrit/subjects.py` | Single subjects: cached loading, state boundaries (reusing earlier GSBS fits where they fit), null-corrected summaries, sign-flip tests |
| `notebooks/boundary_criticality.ipynb` | The analysis on Colab: feasibility, thread A (event boundaries), thread B (neural state boundaries), comparison |
| `notebooks/single_subjects.ipynb` | The same analyses per StudyForrest subject, tested across subjects (resumable: finished subjects are loaded) |
| `notebooks/build_notebook.py` | Writes the notebook from Python source (`python notebooks/build_notebook.py notebooks/boundary_criticality.ipynb`); edit either, but keep them in step |
| `tests/` | `pytest`: internal checks of the port, and the analysis on synthetic data with and without a planted effect |

## The analysis in one paragraph

For each region, windows of 2 x half TRs are cut around every boundary (near) and centred between boundaries (far), the same number of each. One AR model is fitted across all near windows and one across all far windows, and d2 is computed for each (bits per second, lower is closer to criticality). The statistic is delta = d2(far) - d2(near), so positive means closer to criticality near boundaries. Both threads use the same window length (the widest that leaves enough far windows for both) and the same AR order. The delta is tested two-sided, per region with FDR and as a median across regions, against boundaries shifted at random within each run and against phase-randomised nulls of the data (same power spectrum, random phases). It is checked again after regressing out the boundary-locked average response, and across AR orders. Event boundaries get the haemodynamic lag only if the dataset's annotations do not already contain it (StudyForrest's do).

## Adding a dataset

Write a function in `bcrit/data.py` that returns `from_niftis(...)` (one 4-D image per run, parcellated with Schaefer) or `from_arrays(...)` (ROI x time arrays per run), decorate it with `@register('name')`, and set `DATASET = 'name'` in the notebook. Boundary onsets go in per run, in TRs or seconds, in stimulus time. For a one-off, fill in `custom_data()` in the notebook instead.

## Status

9 December 2026: two StudyForrest group runs (kept under `notebooks/runs/`), fixes from their reports (no double lag, two-sided tests, matched settings across threads), and a window-size sweep not yet run on real data.

**Equivalence with MATLAB.** For d2 (b = 2), the port reproduces the values and error bars MATLAB stored in the toolkit's demo live script (mouse V1 spike counts: full session, WAKE, NREM, REM) to the printed precision. `tests/test_matlab_reference.py` reruns that comparison when `BCRIT_YMV15` points to the toolkit's `demo/ephys_data/YMV15.mat`. An independent review (9 December 2026) found the optimiser unreliable for d4 and d6, because the repeated root that every point on those manifolds has at z = 1 drifts numerically inside the unit circle; this is fixed by dividing that root out before applying the constraint. d4 and d6 are not used in the analysis and have not been compared with MATLAB output.

## Licence

`bcrit/d2.py` is an adaptation of prox_crit_toolkit and is under its licence, CC BY-NC 4.0, with attribution to Sooter, Fontenele, Barreiro, Ly, Hengen and Shew (2026). The rest of the repository: to be decided.
