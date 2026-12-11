'''
Disturbance zonal wind at 850 hPa in an IGCM baroclinic life cycle (LC1 or LC2), Days 0-5, relative to two reference
states, each obtained simply by subtracting the reference from the full 3D state:

  top row:    u'(lambda, phi) = u(lambda, phi) - [u](phi)       ([u]: model zonal mean of u on the 850 hPa surface)
  bottom row: u'(lambda, phi) = u(lambda, phi) - u_MLM(phi)     (u_MLM: zonal wind of the NH MLM state at 850 hPa,
                                                                 linear in log p, interpolated to the model latitudes)

u at 850 hPa is interpolated linearly in log p between model levels (lc_sector_maps.field_on_pressure). Maps on a sector
of two wavelengths (120 degrees of longitude), equator to 80 N (north polar stereographic); the LC files hold one
60-degree wavelength (enm.io.read_lc_tradv), repeated to fill the sector. Both rows share one colour scale, symmetric
about 0 (white), nonlinear: bands 0.5 m/s wide near zero, widening to 10 m/s at large |u'|, each an equal
colour step, covering the full range (no saturation); contours every 2.5 m/s (dashed < 0, no
zero line). Dotted: latitude and longitude every 20 degrees.

MLM states on theta levels every 1 K (output_sfc_dth1/) by default; --dth=K selects K-kelvin spacing (--dth=2: output_sfc/),
and the file name then gets the suffix _dth<K>.

Usage: python lc_u850_disturbance.py [lc1|lc2] [--dth=K]
Output: empirical-normal-modes/figures/lifecycles/<lc>_u850_disturbance_from_zonal-mean_and_MLM[_dth<K>].png
'''
import os
import sys
import shutil
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import enm
from lc_sector_maps import SectorAxes, sector_field, field_on_pressure, centred_levels, PC
from enm.io import read_lc_tradv   # LC data: one 60-degree wavelength, true longitudes (enm.io.igcm_lifecycles)

plt.rcParams.update({"text.usetex": shutil.which('latex') is not None, "font.family": "Helvetica"})
here = os.path.dirname(os.path.abspath(__file__))
outd = os.path.abspath(os.path.join(here, '..', '..', 'figures', 'lifecycles'))
os.makedirs(outd, exist_ok=True)
pp = enm.get_physical_params()
DTH = next((a.split('=')[1] for a in sys.argv[1:] if a.startswith('--dth=')), '1')
args = [a for a in sys.argv[1:] if not a.startswith('--dth=')]
EXP = args[0] if args else 'lc1'
FOLDER = 'output_sfc' + ('' if DTH == '2' else f'_dth{DTH}')
SUFFIX = '' if DTH == '1' else f'_dth{DTH}'
DAYS = range(6)
NWAVE, LAT0, LAT1, P_MAP, USTEP = 2, 0., 80., 850., 2.5   # sectors: equator to 80 N
BANDS = [0.5, 1, 1.5, 2, 3, 4, 5, 7.5, 10, 15, 20, 30, 40, 50]   # positive colour-band edges (m/s), mirrored for u' < 0


def mlm_u_at(m, p_hPa, lat):
    '''MLM zonal wind at p_hPa (linear in log p), interpolated to the latitudes lat.'''
    lp = np.log(m.pressure.values)
    u = m.zonal_wind.transpose('latitude', 'pressure').values
    u_p = np.array([np.interp(np.log(p_hPa*100.), lp[np.isfinite(r)], r[np.isfinite(r)]) for r in u])
    la = m.latitude.values
    o = np.argsort(la)
    return np.interp(lat, la[o], u_p[o])


rows = {'zm': [], 'mlm': []}
for d in DAYS:
    date = f'200101{d:02d}00'
    ds = read_lc_tradv(EXP, date, physical_params=pp)
    sector = float(ds.attrs['zonal_sector_deg'])
    u850 = field_on_pressure(ds, 'u', P_MAP)                                # (lat, lon), one wavelength
    lat = u850.latitude.values
    u_zm = u850.mean('longitude')                                            # zonal mean on the 850 hPa surface
    m = xr.open_dataset(os.path.join(here, FOLDER, f'mlm_nh_{EXP}_{date}.nc'))
    u_mlm = xr.DataArray(mlm_u_at(m, P_MAP, lat), coords={'latitude': lat}, dims='latitude')
    rows['zm'].append(sector_field(ds, u850 - u_zm, NWAVE))
    rows['mlm'].append(sector_field(ds, u850 - u_mlm, NWAVE))
    print(f'{EXP} Day {d}: u - [u] [{np.nanmin(rows["zm"][-1][2]):6.1f}, {np.nanmax(rows["zm"][-1][2]):5.1f}], '
          f'u - u_MLM [{np.nanmin(rows["mlm"][-1][2]):6.1f}, {np.nanmax(rows["mlm"][-1][2]):5.1f}] m/s; '
          f'max |[u] - u_MLM| = {np.nanmax(abs(u_zm.values - u_mlm.values)):.2f} m/s')

# colours: nonlinear, symmetric about 0 (white) -- narrow bands near zero, wider at large |u'|, each band an equal colour
# step -- so weak early disturbances are visible and nothing saturates (bands cover the full range of the plotted
# latitudes); contour lines every USTEP
fmax = max(np.nanmax(abs(np.where(x[0][:, None] <= LAT1, x[2], np.nan))) for r in rows.values() for x in r)
pos = [b for b in BANDS if b < fmax] + [next(b for b in BANDS if b >= fmax)]
lev = np.array([-b for b in pos[::-1]] + [0.] + pos)
cmap = plt.get_cmap('RdBu_r', len(lev) - 1)
norm = BoundaryNorm(lev, cmap.N)
clev = [v for v in np.arange(-USTEP*np.ceil(fmax/USTEP), fmax + USTEP, USTEP) if v != 0]
sa = SectorAxes(sector, NWAVE, LAT0, LAT1)
fig = plt.figure(figsize=(13, 3.25), layout='constrained')
axs = fig.subplots(2, len(DAYS), subplot_kw=dict(projection=sa.proj), gridspec_kw=dict(wspace=0.02, hspace=0.02))
row_lab = {'zm': "$u - [u]$\n(model zonal mean)", 'mlm': "$u - u_{\\mathrm{MLM}}$\n(MLM state)"}
for i, key in enumerate(('zm', 'mlm')):
    for j, ((la, lo, f), d) in enumerate(zip(rows[key], DAYS)):
        a = axs[i, j]
        sa.setup(a, dlat=20., dlon=20.)
        a.spines['geo'].set_edgecolor('k'); a.spines['geo'].set_linewidth(0.8)
        im = a.contourf(lo, la, f, levels=lev, cmap=cmap, norm=norm, transform=PC)
        a.contour(lo, la, f, levels=clev, colors='k', linewidths=.3, transform=PC)
        if i == 0:
            a.set_title(f'Day {d}', fontsize=11)
    axs[i, 0].text(-0.06, 0.5, row_lab[key], transform=axs[i, 0].transAxes, ha='right', va='center', fontsize=11)
fig.colorbar(im, ax=axs, label=r"$u'\,[\mathrm{m\,s^{-1}}]$", shrink=.9, pad=.01,
             ticks=[v for v in lev if abs(v) in (0, 1, 2, 5, 10, 20, 40)], spacing='uniform',
             format=matplotlib.ticker.FuncFormatter(lambda v, _: f'${v:g}$'))
fig.suptitle(f'{EXP.upper()}: disturbance zonal wind at {P_MAP:.0f} hPa (contours every {USTEP:g} m/s, dashed $<0$; colour bands nonlinear)\n'
             f'two wavelengths, equator to {LAT1:.0f}$^\\circ$N; dotted: latitude and longitude every $20^\\circ$; '
             f'MLM on $\\theta$ levels every {DTH} K', fontsize=11)
p = os.path.join(outd, f'{EXP}_u850_disturbance_from_zonal-mean_and_MLM{SUFFIX}.png')
fig.savefig(p, dpi=200, bbox_inches='tight'); plt.close(fig); print('saved', p)
