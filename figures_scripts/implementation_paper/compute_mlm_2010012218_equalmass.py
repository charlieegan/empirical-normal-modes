'''
NH MLM (OT background) state for ERA5 2010-01-22 18 UTC with the default pipeline:
enm.interpolation.apply_isentropic_interpolation (columns sorted by theta, no polar modification)
and enm.integrals.get_bgs_input (40 equal-mass PV bins per level and pole, cut at q_c(theta): a
log-space blend of 1 PVU and the PV whose contour encloses AREACUT, with weight 3f^2 - 2f^3, f the
fraction of the hemisphere where the isentrope is above the ground; the excess circulation of the
air beyond the cut goes to the first bin).
With --legacy, the old implementation instead: enm.legacy.apply_isentropic_interpolation_idl
(Montgomery method, polar modification of r and zeta) and get_bgs_input_full_sphere_idl (fixed PV
levels, IDL spike chop).
q >= 0 half, ot_tol=1e-4, eps=1e-3, res=[256,256]; small seeds are merged if the solve fails.

Usage: python compute_mlm_2010012218_equalmass.py [--legacy] [--no_surface_layer] [--cap_lat=DEG] [suffix [qc_bottom [n_bins]]]
       suffix: appended to the output names; qc_bottom: q_c in PVU where the isentrope is
       underground across the hemisphere (default 1); n_bins: bins per pole (default 40).
       --no_surface_layer: leave out the air below the lowest model level (the default includes it).
       --cap_lat=DEG: q_area encloses the polar cap poleward of DEG (AREACUT = (1 - sin DEG)/2 of the sphere)
       instead of the default (EMUCUT = 0.985, 80.1 N); only the new cut is affected, not the legacy code.
       With --legacy only suffix is used, and replaces the default name montgomery_modrq_idlchop.
Output: figures_scripts/implementation_paper/output/mlm_nh_<tag>.nc and mass_circ_<tag>.nc, with tag
        2010012218_equalmass[_suffix] (default) or 2010012218_<suffix or montgomery_modrq_idlchop> (--legacy)
'''
import os
import sys
import time
import traceback
import numpy as np
import enm
import atmosphere_bgs
from enm.io.legacy_tradv import read_tradv, to_current_repo_format
from enm.interpolation import apply_isentropic_interpolation
from enm.integrals import get_bgs_input
from enm.legacy import apply_isentropic_interpolation_idl, get_bgs_input_full_sphere_idl

dtime = '2010012218'
tradv_dir = '/storage/research/diamet/swrmethn/inv3/tradv/diag_2009'
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
os.makedirs(out_dir, exist_ok=True)
LEGACY = '--legacy' in sys.argv[1:]
SURFACE_LAYER = '--no_surface_layer' not in sys.argv[1:]
CAP = [a for a in sys.argv[1:] if a.startswith('--cap_lat=')]
CAP_LAT = float(CAP[0].split('=')[1]) if CAP else None
if CAP_LAT is not None:
    import enm.integrals.isentropic_integrals as _ii
    _ii.AREACUT = 0.5*(1. - np.sin(np.radians(CAP_LAT)))   # read by _q_area_pole at call time
    print(f'polar cap for q_area: poleward of {CAP_LAT} N, AREACUT = {_ii.AREACUT:.6g}', flush=True)
args = [a for a in sys.argv[1:] if a not in ('--legacy', '--no_surface_layer') and not a.startswith('--cap_lat=')]
SUFFIX = args[0] if len(args) > 0 else None
QC_BOTTOM = (float(args[1]) if len(args) > 1 else 1.)*1e-6
N_BINS = int(args[2]) if len(args) > 2 else 40
if LEGACY:
    tag = f'{dtime}_' + (SUFFIX or 'montgomery_modrq_idlchop')
else:
    tag = f'{dtime}_equalmass' + (f'_{SUFFIX}' if SUFFIX else '')
pp = enm.get_physical_params()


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
    print(f'seeds {len(dl.tmn)} (merged {nm}); Z/theta range', dl.y.min(0), dl.y.max(0),
          'mass range', dl.tmn.min(), dl.tmn.max(), flush=True)
    solv = atmosphere_bgs.OTSolver(dl); solv.ot_tol = 1e-4
    t = time.time()
    solv.get_bgs(verbose=True, max_its=500)
    print(f'solve time {time.time() - t:.1f} s', flush=True)
    if not solv.runstats.get('converged'):
        raise RuntimeError('OT solve did not converge')
    return dl, solv, nm


ds = read_tradv(f'{tradv_dir}/dihead{dtime}', f'{tradv_dir}/diout{dtime}', date=int(dtime), physical_params=pp)
ds_int, ds_surf = to_current_repo_format(ds)
if LEGACY:
    der = apply_isentropic_interpolation_idl(ds_int, ds_surf, exp_type='ERA5', physical_params=pp)
    full = get_bgs_input_full_sphere_idl(der, exp_type='ERA5', thref=380., physical_params=pp)
else:
    der = apply_isentropic_interpolation(ds_int, ds_surf, exp_type='ERA5', physical_params=pp,
                                         surface_layer=SURFACE_LAYER)
    full = get_bgs_input(der, physical_params=pp, n_bins=N_BINS, qc_bottom=QC_BOTTOM)
    if CAP_LAT is not None:
        full.attrs.update(cap_lat=CAP_LAT, areacut=0.5*(1. - np.sin(np.radians(CAP_LAT))))
full.to_netcdf(os.path.join(out_dir, f'mass_circ_{tag}.nc'))

try:
    dl, solv, nm = solve(northern_half(full), merge=False)
except Exception:
    traceback.print_exc()
    print('--- retrying with small seeds merged', flush=True)
    dl, solv, nm = solve(northern_half(full), merge=True)
print(f'OT converged in {len(solv.runstats["maxerr"])} its; small seeds merged: {nm}', flush=True)
mlm = atmosphere_bgs.PostProcessor(solv, dl.bscirc, dl.pvlevs, dl.thlevs, dl.data_dict['pvmaxth'],
                                   eps=1e-3, nb_type='Lag_cell_8', res=[256, 256])
data_dict = atmosphere_bgs.data_io.get_mlm_data_dict(mlm)
ds_out = atmosphere_bgs.data_io.save_bgs_to_netCDF(data_dict, experiment_type=f'ERA5_{tag}_NH_MLM')
ds_out.attrs.update(small_seeds_merged=nm, n_seeds=len(dl.tmn))
if CAP_LAT is not None:
    ds_out.attrs.update(cap_lat=CAP_LAT)
path = os.path.join(out_dir, f'mlm_nh_{tag}.nc')
ds_out.to_netcdf(path)
print('saved', path)
