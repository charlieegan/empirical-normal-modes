'''
NH MLM (OT background) states for the IGCM baroclinic life cycles LC1 and LC2.

Pipeline (the set-up of the implementation paper):
1. enm.io.read_lc_tradv: the TRADV files hold one 60-degree wavelength of the wavenumber-6 flow, northern hemisphere
   only. The life cycles are hemispherically symmetric, so the southern hemisphere is made by mirroring
   (latitude -> -latitude, v -> -v, PV -> -PV) to give the full sphere the integrals need.
2. enm.interpolation.apply_isentropic_interpolation: columns sorted by theta, no polar modification. The air between
   the lowest model level (sigma = 0.9859) and the surface is included as a well-mixed layer (surface_layer=True;
   --no_surface_layer leaves it out). Theta levels 244-400 K every 2 K, or with --dth=<K> [--th0=<K>] th0, th0+dth, ...
   up to at most 400 K (default th0 = 244).
3. enm.integrals.get_bgs_input with 40 equal-mass PV bins per level and pole and no PV cut (cut=False): the bins span
   each level's whole PV range.
4. atmosphere_bgs: the q >= 0 half is solved (pmin=1, ot_tol=1e-4; small seeds are merged if the solve fails) and
   post-processed (eps=1e-3, Lag_cell_8 neighbourhoods, res=[256,256]).

With --from_integrals=<DIR>, steps 1-3 are skipped and the integrals are read from <DIR>/mass_circ_<exp>_<date>.nc
(as written by this script, e.g. from the published data), so the raw TRADV files are not needed.
With --out_dir=<DIR>, output goes to <DIR> instead of figures_scripts/lifecycles/output[_sfc][_dth<K>[_th0<K>]].
The raw data directory can be set with the environment variable LC_DIR (see enm.io.igcm_lifecycles).

Usage: python compute_mlm_lc_equalmass.py [--no_surface_layer] [--dth=K [--th0=K]] [--from_integrals=DIR]
       [--out_dir=DIR] <lc1|lc2> <YYYYMMDDHH> [<YYYYMMDDHH> ...]
Output: mlm_nh_<exp>_<date>.nc and (unless --from_integrals) mass_circ_<exp>_<date>.nc in the output folder.
'''
import os
import sys
import time
import traceback
import numpy as np
import xarray as xr
import enm
import atmosphere_bgs
from enm.io.legacy_tradv import to_current_repo_format
from enm.io import read_lc_tradv   # LC data: one 60-degree wavelength, true longitudes (enm.io.igcm_lifecycles)
from enm.io.igcm_lifecycles import LC_DIR as lc_dir
from enm.interpolation import apply_isentropic_interpolation
from enm.integrals import get_bgs_input

_flag = lambda name: next((a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith(name + '=')), None)
SURFACE_LAYER = '--no_surface_layer' not in sys.argv[1:]
DTH, TH0 = (float(_flag('--dth')) if _flag('--dth') else None), float(_flag('--th0') or 244.)
THLEV = None if DTH is None else np.arange(TH0, 400. + 1e-9, DTH)
FROM_INTEGRALS = _flag('--from_integrals')
_fmt = lambda x: f'{x:g}'
out_dir = _flag('--out_dir') or os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'output' + ('_sfc' if SURFACE_LAYER else '')
    + ('' if DTH is None else f'_dth{_fmt(DTH)}' + ('' if TH0 == 244. else f'_th0{_fmt(TH0)}')))
os.makedirs(out_dir, exist_ok=True)
pp = enm.get_physical_params()


def mirror_to_sphere(ds):
    '''Full sphere from northern-hemisphere data (latitudes > 0, north -> south), assuming
    hemispheric symmetry: the south is the north with latitude, v and PV changed in sign.'''
    if not (ds.latitude.values > 0).all():
        raise ValueError('expected northern-hemisphere data only')
    south = ds.isel(latitude=slice(None, None, -1))                # equator -> pole
    south = south.assign_coords(latitude=-south.latitude.values)  # -> equator to south pole
    for name in ('v', 'pv'):
        if name in south:
            south[name] = -south[name]
    return xr.concat([ds, south], dim='latitude', data_vars='minimal', coords='minimal',
                     compat='override')


def northern_half(full):
    pv = full.pvlev.values; lat = full.latitude.values
    return full.isel(pvlev=np.where(pv >= 0)[0], latitude=np.where(lat >= 0)[0]).sortby('latitude', ascending=False)


def merge_small_seeds(dl, ratio=1e-3):
    M, Zg, T, top = dl.mass_grid, dl.zam_grid, dl.th_grid, dl.top_grid
    n = 0
    for c in range(M.shape[1]):
        while True:
            rows = np.where(~np.isnan(M[:, c]) & ~top[:, c])[0]
            if len(rows) < 2:
                break
            m = M[rows, c]; small = np.where(m < ratio*m.max())[0]
            if len(small) == 0:
                break
            j = small[np.argmin(m[small])]; i = j - 1 if j > 0 else j + 1
            rs, rk = rows[j], rows[i]; ms = M[rs, c] + M[rk, c]
            Zg[rk, c] = (M[rs, c]*Zg[rs, c] + M[rk, c]*Zg[rk, c])/ms; M[rk, c] = ms
            M[rs, c] = np.nan; Zg[rs, c] = np.nan; n += 1
    idx = ~np.isnan(Zg)
    dl.y = np.vstack([Zg[idx], T[idx]]).T; dl.tmn = M[idx]; dl.is_top = top[idx]
    return n


def solve(ds_nh, merge):
    dl = atmosphere_bgs.DataLoader(ds_integrals=ds_nh, pmin=1, physical_params=pp)
    nm = merge_small_seeds(dl) if merge else 0
    print(f'seeds {len(dl.tmn)} (merged {nm})', flush=True)
    solv = atmosphere_bgs.OTSolver(dl); solv.ot_tol = 1e-4
    t = time.time()
    solv.get_bgs(verbose=False, max_its=500)
    print(f'solve time {time.time() - t:.1f} s', flush=True)
    if not solv.runstats.get('converged'):
        raise RuntimeError('OT solve did not converge')
    return dl, solv, nm


def integrals(exp, date):
    '''Full-sphere integrals (steps 1-3 of the module docstring), written to out_dir.'''
    ds = read_lc_tradv(exp, date, physical_params=pp)
    ds_int, ds_surf = to_current_repo_format(mirror_to_sphere(ds))
    der = apply_isentropic_interpolation(ds_int, ds_surf, exp_type='IGCM', physical_params=pp,
                                         surface_layer=SURFACE_LAYER, thlev=THLEV)
    full = get_bgs_input(der, physical_params=pp, cut=False)
    full.attrs['southern_hemisphere'] = 'mirrored from the northern hemisphere'
    full.to_netcdf(os.path.join(out_dir, f'mass_circ_{exp}_{date}.nc'))
    return full


def run(exp, date):
    tag = f'{exp}_{date}'
    if FROM_INTEGRALS:
        full = xr.load_dataset(os.path.join(FROM_INTEGRALS, f'mass_circ_{tag}.nc'))
    else:
        full = integrals(exp, date)
    try:
        dl, solv, nm = solve(northern_half(full), merge=False)
    except Exception:
        traceback.print_exc()
        print('--- retrying with small seeds merged', flush=True)
        dl, solv, nm = solve(northern_half(full), merge=True)
    print(f'{tag}: OT converged in {len(solv.runstats["maxerr"])} its; small seeds merged: {nm}', flush=True)
    mlm = atmosphere_bgs.PostProcessor(solv, dl.bscirc, dl.pvlevs, dl.thlevs, dl.data_dict['pvmaxth'],
                                       eps=1e-3, nb_type='Lag_cell_8', res=[256, 256])
    data_dict = atmosphere_bgs.data_io.get_mlm_data_dict(mlm)
    ds_out = atmosphere_bgs.data_io.save_bgs_to_netCDF(data_dict, experiment_type=f'IGCM_{tag}_NH_MLM')
    ds_out.attrs.update(small_seeds_merged=nm, n_seeds=len(dl.tmn))
    path = os.path.join(out_dir, f'mlm_nh_{tag}.nc')
    ds_out.to_netcdf(path)
    print('saved', path, flush=True)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    exp, dates = args[0], args[1:]
    for date in dates:
        run(exp, date)
