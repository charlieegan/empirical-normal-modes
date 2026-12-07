'''
Full-sphere mass and circulation integrals for ERA5 2010012218, from the legacy tradv input:
the default pipeline (enm.interpolation.apply_isentropic_interpolation + enm.integrals.get_bgs_input:
columns sorted by theta, equal-mass PV bins, cut at q_c(theta)) and the legacy one
(enm.legacy.apply_isentropic_interpolation_idl + get_bgs_input_full_sphere_idl: fixed PV levels,
IDL spike chop). There is no IDL reference for the full-sphere integrals, so this runs consistency
checks, saves both sets of integrals for tests/background/test_bgs_full_sphere_2010012218.py and
plots the PV cuts and the integrals.
'''
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable

from enm.io.legacy_tradv import read_tradv, to_current_repo_format, read_tradv_orography
from enm.interpolation import apply_isentropic_interpolation
from enm.integrals import get_bgs_input
from enm.legacy import apply_isentropic_interpolation_idl, get_bgs_input_full_sphere_idl

PVU = 1e6


def colorbar(im, ax):
    """Colorbar matched to the height of im's axes."""
    cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
    return plt.colorbar(im, cax=cax)


plot_figs = True
nbound = 1       # legacy lower boundary: model level counted from the ground (backwa_pvinv_ERAI.pro: 2)
lmovelb = False  # legacy: move the lower boundary to zero geopotential (backwa_pvinv_ERAI.pro: True)

date = '201001'
time = '2218'
dtime = date + time

HEAD_PATH = f"/storage/research/diamet/swrmethn/inv3/tradv/diag_2009/dihead{dtime}"
DATA_PATH = f"/storage/research/diamet/swrmethn/inv3/tradv/diag_2009/diout{dtime}"
OROG_PATH = '/storage/research/diamet/swrmethn/4sol/orogout_erainterim'
HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, 'figs')

ds = read_tradv(HEAD_PATH, DATA_PATH)

## Default: sorted columns, no polar modification; equal-mass bins and the cut at q_c
ds_int, ds_surf = to_current_repo_format(ds)
ds_der = apply_isentropic_interpolation(ds_int, ds_surf, exp_type="ERA5")
runs = {'default': get_bgs_input(ds_der)}

## Legacy: the IDL's interpolation, fixed PV levels and the IDL spike chop
ds_int, ds_surf = to_current_repo_format(ds)
zs = read_tradv_orography(OROG_PATH, ds.sizes['latitude'], ds.sizes['longitude'])
ds_der_idl = apply_isentropic_interpolation_idl(ds_int, ds_surf, exp_type="ERA5", nbound=nbound,
                                                lmovelb=lmovelb, zs=zs)
runs['idl'] = get_bgs_input_full_sphere_idl(ds_der_idl, exp_type='ERA5', thref=380.)

for mode, run in runs.items():
    run.to_netcdf(os.path.join(HERE, f"mass_circ_full_sphere_{mode}_era5_{dtime}.nc"))

#################################################################################
# Consistency checks

get = lambda mode, name: runs[mode][name].values[0]
thlev = runs['default']['thlev'].values  # top -> bottom
results = []


def check(name, ok, detail=''):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ''))


for mode in runs:
    psmass = get(mode, 'psmass')
    has_mass = psmass > 0
    frac = get(mode, 'bsmass')[0][has_mass] / psmass[has_mass]
    check(f'[{mode}] bottom entry holds the layer mass above the lower boundary',
          np.all(frac > 0.98), f"bsmass[0]/psmass: min {frac.min():.4f}, max {frac.max():.4f}")
    a = get(mode, 'bsarea')
    check(f'[{mode}] fractional area within [0, 1]',
          np.nanmin(a) >= -1e-12 and np.nanmax(a) <= 1 + 1e-12,
          f"range {np.nanmin(a):.4g} .. {np.nanmax(a):.4g}")
    m = get(mode, 'bsmass')
    check(f'[{mode}] bsmass non-increasing in PV',
          np.all(np.diff(m, axis=0) <= 1e-12 * np.nanmax(np.abs(m))))
    pmax, pmin = get(mode, 'pvmaxth'), get(mode, 'pvminth')
    ok = np.isfinite(pmax) & np.isfinite(pmin)
    check(f'[{mode}] pvminth <= pvmaxth on every level with data', np.all(pmin[ok] <= pmax[ok]))

pvlev_idl = runs['idl']['pvlev'].values * PVU
i0 = int(np.searchsorted(pvlev_idl, 0.))
check('[idl] PV levels symmetric about 0',
      np.allclose(pvlev_idl, -pvlev_idl[::-1]) and pvlev_idl[i0] == 0.,
      f"{len(pvlev_idl)} levels, {pvlev_idl[0]:g} .. {pvlev_idl[-1]:g} PVU")

# Default: contour PVs ascending; the cut at q_c; equal-mass bins below the cut
pvth = get('default', 'pvlev_th')
n_bins = runs['default'].attrs['n_bins']
fin = np.isfinite(pvth)
check('[default] contour PVs strictly increasing on every level',
      all(np.all(np.diff(pvth[fin[:, k], k]) > 0) for k in range(len(thlev)) if fin[:, k].any()))
for hem, sgn in (('nh', 1.), ('sh', -1.)):
    cut = get('default', f'spike_chopped_{hem}')
    qc = get('default', f'pvcap_{hem}')
    ext = get('default', 'pvmaxth' if hem == 'nh' else 'pvminth')
    check(f'[default] {hem.upper()} PV extreme is the cut q_c where cut',
          np.allclose(sgn * ext[cut], qc[cut], rtol=0., atol=0.), f"{int(cut.sum())} levels cut")
    # bins between consecutive contours below the cut (all but the last bin, which also holds
    # the air beyond q_c) hold equal mass, to within one grid cell
    nb = get('default', f'n_bins_{hem}').astype(int)
    spread = []
    for k in np.where(nb >= 3)[0]:
        idx = (n_bins + sgn * np.arange(nb[k])).astype(int)  # contours 0 .. nb-1 of this pole
        bsm = get('default', 'bsmass')[:, k]
        # mass beyond each contour: q > c (north), or the cap q <= -c = whole layer - bsmass (south)
        beyond = bsm[idx] if hem == 'nh' else bsm[0] - bsm[idx]
        bins = -np.diff(beyond)
        if not bins.sum() > 0.:  # no air of this sign on the level (near the ground)
            continue
        spread.append(np.ptp(bins) / np.mean(bins))
    spread = np.array(spread)
    check(f'[default] {hem.upper()} equal-mass bins below the cut',
          np.median(spread) < 0.05,
          f"(max - min)/mean bin mass: median {np.median(spread):.3g}, max {spread.max():.3g}, "
          f"over {len(spread)} levels")

print(f"{sum(results)}/{len(results)} checks passed")

#################################################################################
# Plots

if plot_figs:
    os.makedirs(FIG_DIR, exist_ok=True)

    def effective_cut_idl(hem):
        '''PV of the first contour the IDL chop emptied (NaN where not chopped).'''
        a = get('idl', 'bsarea')
        out = np.full(len(thlev), np.nan)
        for k in range(len(thlev)):
            if not get('idl', f'spike_chopped_{hem}')[k]:
                continue
            if hem == 'nh':
                empty = np.where(a[i0 + 1:, k] == 0.)[0]
                out[k] = pvlev_idl[i0 + 1 + empty[0]] if empty.size else np.nan
            else:
                whole = a[0, k]
                empty = np.where(whole - a[:i0, k][::-1] == 0.)[0]
                out[k] = -pvlev_idl[i0 - 1 - empty[0]] if empty.size else np.nan
        return out

    ## 1. The PV cut: default q_c (with q_area and f) against the IDL chop's effective cut
    fig, ax = plt.subplots(1, 2, dpi=200, figsize=(12, 5.5), layout='tight')
    for hem, col in (('nh', 'C0'), ('sh', 'C1')):
        ax[0].plot(get('default', f'pvcap_{hem}') * PVU, thlev, color=col, lw=1.5,
                   label=f'default $q_c$ {hem.upper()}')
        ax[0].plot(get('default', f'q_area_{hem}') * PVU, thlev, color=col, lw=0.7, ls=':',
                   label=f'$q_{{area}}$ {hem.upper()}')
        ax[0].plot(effective_cut_idl(hem), thlev, color=col, lw=1., ls='--',
                   label=f'IDL chop (first emptied contour) {hem.upper()}')
        ax[1].plot(get('default', f'f_cov_{hem}'), thlev, color=col, label=hem.upper())
    ax[0].set_xscale('log')
    ax[0].set_xlim(0.5, 200)
    ax[0].set_xlabel('PV (Lait PVU)')
    ax[0].set_title('PV cut', fontsize=10)
    ax[1].set_xlabel('fraction of the hemisphere where the isentrope is above the ground')
    ax[1].set_title('$f$, the blend variable of $q_c$', fontsize=10)
    for a in ax:
        a.set_yscale('log')
        a.set_ylabel('theta (K)')
        a.legend(fontsize=7)
    fig.savefig(os.path.join(FIG_DIR, f'full_sphere_pv_cut_{dtime}.png'))

    ## 2. bsmass and bscirc: default over (contour index, theta), IDL over (PV, theta)
    def sym(arr, n=31):
        amax = np.nanmax(np.abs(arr))
        amax = amax if amax > 0 else 1.
        return np.linspace(-amax, amax, n), TwoSlopeNorm(0., -amax, amax)

    fig, ax = plt.subplots(2, 2, dpi=200, figsize=(12, 9), layout='tight')
    for j, (mode, x, xlab) in enumerate((
            ('default', runs['default']['pvlev'].values, 'signed PV contour index'),
            ('idl', pvlev_idl, 'PV contour (Lait PVU)'))):
        with np.errstate(divide='ignore', invalid='ignore'):
            logm = np.where(get(mode, 'bsmass') > 0, np.log10(get(mode, 'bsmass')), np.nan)
        im = ax[0, j].contourf(x, thlev, logm.T, levels=31, cmap='viridis')
        colorbar(im, ax[0, j])
        ax[0, j].set_title(f'log10 bsmass, {mode}', fontsize=10)
        levels, norm = sym(get(mode, 'bscirc'))
        im = ax[1, j].contourf(x, thlev, get(mode, 'bscirc').T, levels=levels, norm=norm,
                               cmap='RdBu_r')
        colorbar(im, ax[1, j])
        ax[1, j].set_title(f'bscirc, {mode}', fontsize=10)
        for i in range(2):
            ax[i, j].set_yscale('log')
            ax[i, j].set_ylabel('theta (K)')
            ax[i, j].set_xlabel(xlab)
            if mode == 'idl':
                ax[i, j].set_xscale('symlog', linthresh=1.)
    fig.savefig(os.path.join(FIG_DIR, f'full_sphere_integrals_{dtime}.png'))

    print(f"Figures saved to {FIG_DIR}")
    plt.show()
