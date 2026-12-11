'''
Surface variables of the IGCM life cycles LC1 (left column) and LC2 (right column) at one time (default Day 0) against
latitude: surface pressure p_s (top), surface potential temperature theta_s (middle) and surface zonal wind u_s (bottom).
Each panel compares the model zonal mean (p_s, and theta and u on the lowest model level; translucent red) with the NH MLM
states computed on theta levels every 1 K (output_sfc_dth1/; blue) and every 2 K (output_sfc/, the standard set-up of
compute_mlm_lc_equalmass.py; grey dashed), drawn back to front in that order. Only the columns are titled (LC1, LC2); both columns
share the axis limits of each row.

Formatted for a journal: full text width (6.7 x 6.0 in), Computer Modern serif at 8-10 pt, panel labels (a)-(f).

Usage: python lc_surface_vars_dth_lc1_lc2.py [YYYYMMDDHH]     (default 2001010000)
Output: empirical-normal-modes/figures/lifecycles/lc1_lc2_surface_vars_MLM_1K_2K_vs_zonal-mean_day<N>.{pdf,png}
'''
import os
import sys
import shutil
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import enm
from enm.io import read_lc_tradv   # LC data: one 60-degree wavelength, true longitudes (enm.io.igcm_lifecycles)

# journal style: full text width (~17 cm), LaTeX Computer Modern serif, 8-10 pt text
USETEX = shutil.which('latex') is not None
plt.rcParams.update({"text.usetex": USETEX, "font.family": "serif",
                     "font.serif": ["Computer Modern Roman"] if USETEX else ["DejaVu Serif"],
                     "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3,
                     "ytick.major.size": 3, "lines.linewidth": 1.0, "savefig.dpi": 300})
here = os.path.dirname(os.path.abspath(__file__))
outd = os.path.abspath(os.path.join(here, '..', '..', 'figures', 'lifecycles'))
pp = enm.get_physical_params()
DATE = sys.argv[1] if len(sys.argv) > 1 else '2001010000'
DAY = int(DATE[6:8])
EXPS = ('lc1', 'lc2')
# back to front: zonal mean (translucent red), 1 K (blue), 2 K (grey dashed)
ZM_KW = dict(c='tab:red', alpha=0.35, lw=2.4, zorder=1)
RUNS = (('output_sfc_dth1', r'MLM state, $\Delta\theta = 1$ K', dict(c='tab:blue', lw=1.0, zorder=2)),
        ('output_sfc', r'MLM state, $\Delta\theta = 2$ K', dict(c='0.35', lw=0.8, ls=(0, (3.5, 2)), zorder=3)))
VARS = (('surface_pressure', 0.01, r'$p_s\,[\mathrm{hPa}]$'),
        ('surface_potential_temperature', 1., r'$\theta_s\,[\mathrm{K}]$'),
        ('surface_zonal_wind', 1., r'$u_s\,[\mathrm{m\,s^{-1}}]$'))

fig, axs = plt.subplots(3, 2, figsize=(6.7, 4.9), sharex=True, sharey='row', layout='constrained')   # same limits per row
for j, exp in enumerate(EXPS):
    ds = read_lc_tradv(exp, DATE, physical_params=pp)
    lat = ds.latitude.values
    low = int(np.argmax(ds.p.values[0].mean(axis=(1, 2))))                  # lowest model level
    zm = (ds.ps.values[0].mean(axis=-1), ds.theta.values[0, low].mean(axis=-1), ds.u.values[0, low].mean(axis=-1))
    mlm = [(xr.open_dataset(os.path.join(here, f, f'mlm_nh_{exp}_{DATE}.nc')).sortby('latitude'), lab, kw)
           for f, lab, kw in RUNS]
    for i, ((name, sc, ylab), z) in enumerate(zip(VARS, zm)):
        a = axs[i, j]
        a.plot(lat, z*sc, label='zonal mean', **ZM_KW)
        for m, lab, kw in mlm:
            a.plot(m.latitude.values, m[name].values*sc, label=lab, **kw)
        if name == 'surface_zonal_wind':
            a.axhline(0, c='k', lw=.4, zorder=0)
        if j == 0:
            a.set_ylabel(ylab)                                            # shared rows: label the left column only
        a.set_xlim(0, 90); a.set_xticks(range(0, 91, 15))
        a.grid(lw=.3, alpha=.5)
    axs[0, j].set_title(exp.upper(), pad=15)
    axs[-1, j].set_xlabel(r'$\phi\,[\mathrm{degrees}]$')
    for m, lab, _ in mlm:
        print(f'{exp} {lab}: p_s [{m.surface_pressure.min().item()/100:.1f}, {m.surface_pressure.max().item()/100:.1f}] hPa, '
              f'theta_s [{m.surface_potential_temperature.min().item():.1f}, '
              f'{m.surface_potential_temperature.max().item():.1f}] K, '
              f'u_s [{m.surface_zonal_wind.min().item():.2f}, {m.surface_zonal_wind.max().item():.2f}] m/s')
axs[0, 0].legend(loc='upper left', handlelength=2.2, borderpad=0.4, labelspacing=0.3, framealpha=1)
# panel labels above the top-left corner of each panel, right-aligned left of the y tick marks and tick labels
# (left column: all aligned with the leftmost tick label of the column)
fig.draw_without_rendering()
r = fig.canvas.get_renderer()
for j in range(2):
    lefts = [min([t.get_window_extent(r).x0 for t in a.get_yticklabels() if t.get_visible() and t.get_text()]
                 or [a.get_window_extent(r).x0]) for a in axs[:, j]]
    for i, a in enumerate(axs[:, j]):
        bb = a.get_window_extent(r)
        x_frac = (min(lefts) - bb.x0)/bb.width
        a.annotate(f'({"abcdef"[2*i + j]})', xy=(x_frac, 1), xycoords='axes fraction', xytext=(-5, 3),
                   textcoords='offset points', ha='right', va='bottom')
p = os.path.join(outd, f'lc1_lc2_surface_vars_MLM_1K_2K_vs_zonal-mean_day{DAY}')
for ext in ('pdf', 'png'):                                                  # vector for the paper, raster for viewing
    fig.savefig(f'{p}.{ext}', bbox_inches='tight', pad_inches=0.02); print('saved', f'{p}.{ext}')
plt.close(fig)
