"""Parcel values on the inflated fsaverage surface.

Values are painted through the official Schaefer surface annotations (CBIG repository), not by
projecting the volumetric atlas with vol_to_surf, which puts the wrong parcel, or none, on about
28% of fsaverage5 vertices. The annotation code follows `parcel_pattern_to_surface` in
StateSpaceTrajectories/neuro_tools/plotting.py. Parcel i in the annotation is ROI i in the
volumetric Schaefer atlas with the same number of parcels and networks, which is the order
bcrit.data uses (400 parcels, 7 networks).
"""
import urllib.request
from pathlib import Path

import numpy as np

_ANNOT_URL = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/"
              "brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/FreeSurfer5.3/"
              "{mesh}/label/{hemi}.Schaefer2018_{n}Parcels_{k}Networks_order.annot")


def schaefer_surface_labels(n_rois=400, networks=7, mesh='fsaverage5'):
    """Parcel id per vertex for each hemisphere, numbered like the volumetric atlas (left 1..n/2,
    right n/2+1..n); 0 is the medial wall. Annotations are downloaded once into nilearn's data
    directory."""
    import nibabel as nib
    from nilearn.datasets import get_data_dirs
    out, offset = [], 0
    for hemi in ('lh', 'rh'):
        path = (Path(get_data_dirs()[0]) / 'schaefer_2018_fsaverage' / mesh
                / f'{hemi}.Schaefer2018_{n_rois}Parcels_{networks}Networks_order.annot')
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix('.part')
            url = _ANNOT_URL.format(mesh=mesh, hemi=hemi, n=n_rois, k=networks)
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, 'wb') as f:
                f.write(r.read())
            tmp.rename(path)
        labels, _, names = nib.freesurfer.read_annot(str(path))
        out.append(np.where(labels > 0, labels + offset, 0))
        offset += len(names) - 1
    return out[0], out[1]


def parcels_to_surface(values, n_rois=400, networks=7, mesh='fsaverage5'):
    """One value per parcel (atlas order) to per-vertex textures; NaN on the medial wall and for
    parcels whose value is NaN."""
    values = np.asarray(values, float)
    if values.shape != (n_rois,):
        raise ValueError(f'expected {n_rois} values, got shape {values.shape}')
    tex = []
    for lab in schaefer_surface_labels(n_rois, networks, mesh):
        t = np.full(lab.shape, np.nan)
        t[lab > 0] = values[lab[lab > 0] - 1]
        tex.append(t)
    return tex[0], tex[1]


def plot_parcels(values, title='', n_rois=400, networks=7, mesh='fsaverage5', cmap='RdBu_r',
                 vmax=None, robust=99, label='', axes=None):
    """Lateral and medial views of both hemispheres on the inflated surface, with a symmetric
    colour scale around zero.

    vmax    colour limit; by default the `robust` percentile of |values|, so that one extreme parcel
            does not wash out the rest (values beyond it are drawn at the end of the scale and the
            title says how many there are)
    axes    four 3-D matplotlib axes to draw into; a new figure is made if None
    """
    import matplotlib.pyplot as plt
    from matplotlib import colors, cm
    from nilearn import datasets, plotting

    values = np.asarray(values, float)
    finite = values[np.isfinite(values)]
    if vmax is None:
        vmax = float(np.percentile(np.abs(finite), robust)) if robust else float(np.abs(finite).max())
    n_clip = int(np.sum(np.abs(finite) > vmax))

    fs = datasets.fetch_surf_fsaverage(mesh)
    tex = parcels_to_surface(values, n_rois, networks, mesh)
    if axes is None:
        fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), subplot_kw={'projection': '3d'})
    else:
        fig = axes[0].figure
    views = [('left', 'lateral'), ('left', 'medial'), ('right', 'lateral'), ('right', 'medial')]
    for ax, (hemi, view) in zip(axes, views):
        i = 0 if hemi == 'left' else 1
        t = np.clip(tex[i], -vmax, vmax)
        plotting.plot_surf_stat_map(fs[f'infl_{hemi}'], t, hemi=hemi, view=view,
                                    bg_map=fs[f'sulc_{hemi}'], bg_on_data=True, cmap=cmap,
                                    vmin=-vmax, vmax=vmax, symmetric_cbar=True, colorbar=False,
                                    axes=ax, figure=fig)
        ax.set_title(f'{hemi[0].upper()} {view}', fontsize=9)
    sm = cm.ScalarMappable(norm=colors.Normalize(-vmax, vmax), cmap=cmap)
    cb = fig.colorbar(sm, ax=list(axes), fraction=0.015, pad=0.02)
    cb.set_label(label, fontsize=9)
    if n_clip:
        title = f'{title}  ({n_clip} parcel{"s" if n_clip > 1 else ""} beyond the colour scale)'
    fig.suptitle(title, fontsize=11)
    return fig
