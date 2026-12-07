'''
Compare NH MLM states from compute_mlm_2010012218_equalmass.py (ERA5 2010-01-22 18 UTC) with the old
implementation (compute_mlm_2010012218_equalmass.py --legacy: the IDL's interpolation, fixed PV levels and the IDL
spike chop, threshold 0.75 PVU up to 270.5 K plus the area test). The PV cut plotted is the effective one: for the old implementation the PV of the contour kcut at which
the integrals are actually cut (the first positive-PV contour emptied by the chop, chosen by the area-or-threshold
test), not the 0.9/0.1 blend stored in pvmaxth; for the equal-mass runs q_c (pvcap_nh).
1. equalmass_<tag>_surface_2010012218.png : PV cut against theta (all levels), surface pressure, theta and zonal wind
2. equalmass_<tag>_u_whole_2010012218.png : zonal wind and theta over the whole domain, one panel per run
and print, for each state, the minimum surface pressure, p_s at the pole and the equator, and the extremes of u_s.

Usage: python ERA5_2010012218_equalmass_runs_plots.py [--thmax=K] <tag> <suffix>:<label> [<suffix>:<label> ...]
       --thmax=K: show the PV cut only up to theta = K (linear axes; surface figure saved as ..._surface_thK_...)
       (suffix as given to compute_mlm_2010012218_equalmass.py; the label may contain spaces and LaTeX)
Output: empirical-normal-modes/figures/implementation_paper/mlm_2010012218/
'''
import os
import shutil
import sys
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm

plt.rcParams.update({"text.usetex": shutil.which('latex') is not None, "font.family": "Helvetica"})
here = os.path.dirname(os.path.abspath(__file__))
outd = os.path.abspath(os.path.join(here, '..', '..', 'figures', 'implementation_paper', 'mlm_2010012218'))
os.makedirs(outd, exist_ok=True)
date_label = '2010-01-22 18:00 UTC'
opts = [a for a in sys.argv[1:] if a.startswith('--')]
args = [a for a in sys.argv[1:] if not a.startswith('--')]
THMAX = None
for o in opts:
    if o.startswith('--thmax='):
        THMAX = float(o.split('=', 1)[1])
    else:
        raise SystemExit(f'unknown option {o}\n' + __doc__)
if len(args) < 2:
    raise SystemExit(__doc__)
tag = args[0]
runs = [('montgomery_modrq_idlchop', 'old implementation (fixed PV levels, IDL chop)', 'k')]
for i, a in enumerate(args[1:]):
    sfx, lab = a.split(':', 1)
    runs.append((f'equalmass_{sfx}', lab, f'C{i}'))
wide = LinearSegmentedColormap.from_list('wide_diverging', [
    (0.00, '#2d004b'), (0.12, '#3f0fa8'), (0.25, '#1f6fd6'), (0.37, '#38c7e6'), (0.47, '#d8f3f7'), (0.50, '#ffffff'),
    (0.53, '#fff6c2'), (0.62, '#ffd23f'), (0.72, '#ff8c1a'), (0.82, '#e0301e'), (0.91, '#a50f3c'), (1.00, '#4a0024')])
fmt = lambda v: f'${v:.0f}$'


def effective_cut(m):
    '''NH PV cut [PVU] on each level (NaN where nothing is cut).'''
    chopped = m.spike_chopped_nh.values[0]
    if 'pvlev_th' in m:                                   # equal-mass runs: q_c itself
        return np.where(chopped, m.pvcap_nh.values[0]*1e6, np.nan)
    pv = m.pvlev.values; mass = m.bsmass.values[0]        # fixed PV levels (SI), mass (pvlev, thlev)
    pos = np.where(pv > 0)[0]; pos = pos[np.argsort(pv[pos])]
    out = np.full(mass.shape[1], np.nan)
    for j in np.where(chopped)[0]:
        empty = pos[mass[pos, j] <= 0.]
        if empty.size:
            out[j] = pv[empty[0]]*1e6                      # kcut: first contour emptied by the chop
    return out


def save(fig, name, dpi=200):
    p = os.path.join(outd, f'equalmass_{tag}_{name}_2010012218.png'); fig.savefig(p, dpi=dpi, bbox_inches='tight'); plt.close(fig)
    print('saved', p, flush=True)


D, M = {}, {}
for n, *_ in runs:
    D[n] = xr.open_dataset(os.path.join(here, 'output', f'mlm_nh_2010012218_{n}.nc')).sortby('latitude')
    M[n] = xr.open_dataset(os.path.join(here, 'output', f'mass_circ_2010012218_{n}.nc')).sortby('thlev')
    at = M[n].attrs
    if 'qc_bottom' in at:
        print(n, '| qc_bottom %g PVU, qc_theta_lo %s, qc_k %s, qc_measure %s, cut_excess %s'
              % (at['qc_bottom']*1e6, at.get('qc_theta_lo'), at.get('qc_k', 2), at.get('qc_measure', 'area'), at.get('cut_excess')))

# 1. surface ------------------------------------------------------------------------------------
fig, axs = plt.subplots(2, 2, figsize=(11, 8), layout='constrained'); axs = axs.ravel()
print(f'\n{"run":34s} | min p_s (lat)      | p_s pole | p_s eq  | max u_s (lat)     | min u_s (lat)')
for n, lab, c in runs:
    d, m = D[n], M[n]
    la = d.latitude.values; ps = d.surface_pressure.values/100; us = d.surface_zonal_wind.values
    ths = d.surface_potential_temperature.values; th = m.thlev.values
    cut = effective_cut(m)
    axs[0].plot(cut, th, c=c, lw=1.3, label=lab)
    print(n, '| effective cut', [(t, round(float(cut[abs(th - t).argmin()]), 2)) for t in (230, 250, 260, 270, 275, 280, 290, 300, 320, 400, 800)])
    for a, y in zip(axs[1:], (ps, ths, us)):
        a.plot(la, y, c=c, lw=1.3, label=lab)
    ip = np.nanargmin(ps); iu, ju = np.nanargmax(us), np.nanargmin(us)
    print(f'{n:34s} | {ps[ip]:7.1f} ({la[ip]:4.1f}N) | {ps[-1]:7.1f}  | {ps[0]:7.1f} | {us[iu]:5.1f} ({la[iu]:4.1f}N)     | {us[ju]:6.1f} ({la[ju]:4.1f}N)')
    ok = np.isfinite(us)
    print('   u_s at', [(L, round(float(np.interp(L, la[ok], us[ok])), 1)) for L in (40, 50, 55, 60, 65, 70, 75, 80, 85)])
    s = (la > 30)
    print('   max u_s poleward of 30N %.1f at %.1f; min u_s poleward of 30N %.1f at %.1f; pole/eq lat %.2f/%.2f'
          % (np.nanmax(us[s]), la[s][np.nanargmax(us[s])], np.nanmin(us[s]), la[s][np.nanargmin(us[s])], la[-1], la[0]), flush=True)
a = axs[0]
a.set_xlabel('PV at which the integrals are cut [PVU]'); a.set_ylabel(r'$\theta\,[\mathrm{K}]$')
if THMAX is None:
    a.set_xscale('log'); a.set_yscale('log')
    tk = [220, 250, 300, 400, 500, 700, 1000, 1500, 2000, 3000]
    a.set_yticks(tk, labels=[f'${v}$' for v in tk]); a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_title('PV cut (NH), all levels', fontsize=10)
else:
    th0 = min(float(M[n].thlev.min()) for n, *_ in runs)
    cmax = max(np.nanmax(np.where(M[n].thlev.values <= THMAX, effective_cut(M[n]), np.nan)) for n, *_ in runs)
    a.set_ylim(th0, THMAX); a.set_xlim(0, 1.05*cmax)
    a.set_title(rf'PV cut (NH), $\theta \leq {THMAX:g}$ K', fontsize=10)
a.legend(fontsize=7, loc='upper left' if THMAX is None else 'lower right')
for a, yl, t in zip(axs[1:], (r'$p_s\,[\mathrm{hPa}]$', r'$\theta_s\,[\mathrm{K}]$', r'$u_s\,[\mathrm{ms}^{-1}]$'),
                    ('Surface pressure', 'Surface potential temperature', 'Surface zonal wind')):
    a.set_xlim(0, 90); a.set_xticks([0, 15, 30, 45, 60, 75, 90]); a.set_xlabel(r'$\phi$'); a.set_ylabel(yl); a.set_title(t, fontsize=10)
axs[3].axhline(0, c='k', lw=.6, ls=':')
for a in axs: a.grid(lw=.3, alpha=.6)
fig.suptitle(f'NH MLM states: equal-mass PV bins with a smooth PV cut vs the old implementation, {date_label}', fontsize=11)
save(fig, 'surface' + ('' if THMAX is None else f'_th{THMAX:g}'))

# 2. zonal wind, whole domain -------------------------------------------------------------------
S = []
for n, lab, _ in runs:
    d = D[n]; u = d.zonal_wind.values.T; t = d.potential_temperature_field.values.T
    keep = np.isfinite(u) & np.isfinite(t)
    S.append((lab, d.latitude.values, d.pressure.values/100, np.where(keep, u, np.nan), np.where(keep, t, np.nan),
              d.surface_pressure.values/100))
du = 5.
umax = du*np.ceil(max(np.nanmax(np.abs(x[3])) for x in S)/du); levels = np.arange(-umax, umax + du/2, du)
p_top = min(np.nanmin(np.where(np.isfinite(x[3]), x[2][:, None], np.nan)) for x in S)
p_bot = 1.03*max(x[5].max() for x in S)
ul = [v for v in np.arange(-10*np.ceil(umax/10), 10*np.ceil(umax/10) + 1, 10.) if v != 0]
thl = np.array([250, 260, 270, 280, 290, 300, 320, 340, 360, 380, 400, 450, 500, 600, 700, 800, 1000, 1200, 1500, 2000, 2500])
thlab = np.array([250, 270, 290, 320, 360, 400, 500, 700, 1000, 1500, 2500])
nc = min(3, len(S)); nr = int(np.ceil(len(S)/nc))
fig, axs = plt.subplots(nr, nc, figsize=(6*nc, 4.8*nr), sharex=True, sharey=True, layout='constrained', squeeze=False)
axs = axs.ravel()
for a, (lab, la, p, u, t, ps) in zip(axs, S):
    im = a.pcolormesh(la, p, u, cmap=wide, norm=BoundaryNorm(levels, wide.N), shading='nearest', rasterized=True)
    cs = a.contour(la, p, u, levels=ul, colors='k', linewidths=.45, linestyles=['dotted' if v < 0 else 'dashed' for v in ul])
    a.clabel(cs, levels=[v for v in ul if v % 20 == 0], fontsize=6, fmt=fmt)
    cs = a.contour(la, p, t, levels=thl, colors='k', linewidths=.5); a.clabel(cs, levels=thlab, fontsize=6, fmt=fmt)
    a.plot(la, ps, c='k', lw=.8); a.set_title(lab, fontsize=10)
for a in axs[len(S):]:
    a.set_visible(False)
a = axs[0]; a.set_yscale('log'); a.set_ylim(p_bot, p_top); a.set_xlim(0, 90); a.set_xticks([0, 15, 30, 45, 60, 75, 90])
tk = [v for v in [0.1, 0.3, 1, 3, 10, 30, 100, 200, 300, 500, 700, 1000] if p_top <= v <= p_bot]
for i, a in enumerate(axs[:len(S)]):
    a.set_yticks(tk, labels=[f'${v:g}$' for v in tk]); a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.tick_params(labelbottom=True); a.set_xlabel(r'$\phi$')
    if i % nc == 0:
        a.set_ylabel(r'$p\,[\mathrm{hPa}]$')
fig.colorbar(im, ax=axs[:len(S)].tolist(), label=r'$u\,[\mathrm{ms}^{-1}]$', shrink=.85, pad=.01)
fig.suptitle('NH MLM zonal wind (colour; dashed $u>0$, dotted $u<0$, every 10 m/s) and potential temperature (solid), '
             'whole domain, ' + date_label, fontsize=11)
save(fig, 'u_whole')
