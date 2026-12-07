import xarray as xr
import os

import atmosphere_bgs
import enm

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from mpl_toolkits.axes_grid1 import make_axes_locatable

def colorbar(im, ax):
    """Colorbar matched to the height of im's axes, regardless of the image's aspect ratio
    (plt.colorbar(im, ax=ax) sizes off the full axes bounding box, not the image extent, so it
    comes out oversized whenever imshow's own aspect makes the image shorter than its axes)."""
    cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
    return plt.colorbar(im, cax=cax)

# 0. Define the simulation parameters
# Physical constants used in every step (the integrals were computed with the defaults; the
# DataLoader checks this against the integrals' attributes). p00 is both the reference pressure of
# potential temperature and of the OT cost function.
physical_params = enm.get_physical_params()
ot_tol = 1e-4       # tolerance for optimal transport problem
eps = 1e-3          # smoothing parameter, if None then set depending on data type later on
res = [2**8,2**8]   # resolution of gridded data in latitude and log(pressure)
pmin = 1
chop_modes = ['idl']  # integrals to run: 'idl', the legacy full-sphere IDL chop (tests/integrals/test_full_sphere_integrals_2010012218.py)

# 1. Load mass and circulation integrals and define input data for the background state computation
print('Loading input data')

base_dir = os.path.dirname(os.path.abspath(__file__))

date = '201001'
time = '2218'
dtime = date+time

input_datas = []
dss = []
ds_integrals_pos = {}  # per chop mode: PV levels >= 0
ds_integrals_neg = {}  # per chop mode: PV levels <= 0, mass counted from the minimum PV

for mode in chop_modes:
    input_path = os.path.join(base_dir, "..", "integrals", f"mass_circ_full_sphere_{mode}_era5_{dtime}.nc")
    output_path = os.path.join(base_dir, f"otbgs_era5_{dtime}_pvcap_{mode}.nc")
    
    ds_integrals_full = xr.load_dataset(input_path)

    # Split into the positive- and negative-PV halves (PV = 0 belongs to both).
    pvlev = ds_integrals_full['pvlev'].values
    ds_pos = ds_integrals_full.isel(pvlev=np.where(pvlev >= 0.)[0])
    ds_neg = ds_integrals_full.isel(pvlev=np.where(pvlev <= 0.)[0])

    # bsmass/bsarea/bscirc are integrals over the region q > pvlev. For q <= 0, use the southern
    # cap q <= pvlev instead, i.e. full layer - value. The lowest PV entry is the whole
    # finite-PV layer on each theta level (and the cap values become 0 there).
    #   bsmass, bsarea : mass/area of the cap q <= pvlev (counted up from the minimum PV).
    #   bscirc : the circulation along the contour, which for a zonally symmetric state is 2*pi
    #            times its absolute angular momentum. By Stokes this is the integral of absolute
    #            vorticity over the region bounded only by the contour: the cap q <= pvlev, with
    #            a minus sign for the same (eastward) direction round the contour, i.e.
    #            -(full layer - value) = value - full layer. The q > pvlev integral itself only
    #            equals this when the layer covers the whole sphere (full-layer circulation 0);
    #            where the layer meets the ground it also contains the circulation round the
    #            ground-intersection edges (e.g. the Arctic patch's edge at low theta).
    for name in ('bsmass', 'bsarea', 'bscirc'):
        full_layer = ds_integrals_full[name].isel(pvlev=0)  # (time, thlev); isel selects by index so pvlev=0 refers to the lowest PV level (-60PVU)
        cap = full_layer - ds_neg[name]
        new = -cap if name == 'bscirc' else cap
        ds_neg = ds_neg.assign({name: new.transpose(*ds_neg[name].dims)})
        # Arithmetic drops attributes: keep the units, and describe the new region.
        ds_neg[name].attrs = dict(ds_integrals_full[name].attrs)
        if name == 'bscirc':
            ds_neg[name].attrs['long_name'] = (
                'circulation along the PV contour (eastward), = -(integral of absolute vorticity '
                'over the cap q <= pvlev), divided by the area of the sphere')
            ds_neg[name].attrs['description'] = ('-(circulation of the cap q <= pvlev): '
                                                 'circulation with q > pvlev minus that of the '
                                                 'full layer')
        else:
            ds_neg[name].attrs['long_name'] = ds_neg[name].attrs['long_name'].replace(
                'q > pvlev', 'q <= pvlev')
            ds_neg[name].attrs['description'] = (f'{name[2:]} with q <= pvlev on each theta '
                                                 f'level: full layer minus {name[2:]} with q > pvlev')

    # pzon (the only latitude-dependent variable): keep the northern hemisphere for q >= 0 and
    # the southern for q <= 0, with latitudes as |lat|, both ordered pole -> equator. An equator
    # row, if the grid has one, goes to both.
    lat = ds_integrals_full['latitude'].values
    lat_attrs = dict(ds_integrals_full['latitude'].attrs)
    ds_pos = ds_pos.isel(latitude=np.where(lat >= 0.)[0])
    ds_neg = ds_neg.isel(latitude=np.where(lat <= 0.)[0])
    ds_neg = ds_neg.assign_coords(latitude=np.abs(ds_neg['latitude'].values))
    for ds_half, hem in ((ds_pos, 'northern'), (ds_neg, 'southern')):
        ds_half['latitude'].attrs = {**lat_attrs, 'units': 'degrees',
                                     'long_name': f'absolute latitude ({hem} hemisphere)'}
        ds_half['pzon'].attrs['long_name'] += f' ({hem} hemisphere)'
    ds_pos = ds_pos.sortby('latitude', ascending=False)
    ds_neg = ds_neg.sortby('latitude', ascending=False)

    # Mirror the negative half so that it looks like a northern hemisphere to the loader:
    # PV order reversed (row 0 = PV 0, the whole-hemisphere contour, with cumulative mass
    # decreasing towards the pole), PV levels as magnitudes, and the hemisphere's PV extreme
    # |pvminth| as pvmaxth. bscirc, -(circulation of the southern cap), is already positive and
    # decreasing towards the pole, like the northern caps' circulation.
    ds_neg = ds_neg.isel(pvlev=slice(None, None, -1))
    attrs = {name: dict(ds_neg[name].attrs) for name in ('pvlev', 'pvmaxth', 'pvminth')}
    ds_neg = ds_neg.assign_coords(pvlev=-ds_neg['pvlev'].values)
    ds_neg = ds_neg.assign(pvmaxth=-ds_neg['pvminth'], pvminth=-ds_neg['pvmaxth'])
    ds_neg['pvlev'].attrs = {**attrs['pvlev'], 'long_name': 'magnitude of Lait-modified PV '
                             'contour level, southern (PV <= 0) half mirrored: PV = -pvlev'}
    ds_neg['pvmaxth'].attrs = {**attrs['pvminth'], 'long_name': '-(minimum Lait-modified PV on '
                               'the isentropic level), i.e. the largest |PV| of the mirrored half'}
    ds_neg['pvminth'].attrs = {**attrs['pvmaxth'], 'long_name': '-(maximum Lait-modified PV on '
                               'the isentropic level)'}
    for name in ('bsmass', 'bsarea', 'bscirc'):
        for key in ('long_name', 'description'):
            if key in ds_neg[name].attrs:
                ds_neg[name].attrs[key] = (ds_neg[name].attrs[key]
                                           .replace('q <= pvlev', 'q <= -pvlev')
                                           .replace('q > pvlev', 'q > -pvlev'))

    ds_integrals_pos[mode] = ds_pos
    ds_integrals_neg[mode] = ds_neg

for mode in chop_modes:
    for k, ds in enumerate([ds_integrals_pos[mode],ds_integrals_neg[mode]]):
        
        input_data = atmosphere_bgs.DataLoader(ds_integrals=ds,pmin=pmin,physical_params=physical_params)
        input_datas.append(input_data)
        
        # 2. Solve the optimal transport problem to get Laguerre diagram
        print('Solving optimal transport problem')
        solv = atmosphere_bgs.OTSolver(input_data)
        solv.ot_tol = ot_tol
        solv.get_bgs(verbose=True)

        # 3. Apply post processing steps to obtain gridded smooth solution in geophysical (s,p) and isentropic (lat,theta) coordinates
        print('Obtaining smooth gridded solution')
        bscirc = input_data.bscirc
        pvlevs = input_data.pvlevs
        thlevs = input_data.thlevs
        pvmaxth = input_data.data_dict['pvmaxth']   # previously 'MAX PV ON THETA LEVELS'
                
        mlm = atmosphere_bgs.PostProcessor(solv,bscirc,pvlevs,thlevs,pvmaxth,eps=eps,nb_type='Lag_cell_8',res=res,make_surface_adjustments=True)

        # 4. Put gridded data into an xarray Dataset
        print('Saving gridded data in netCDF format')

        data_dict = atmosphere_bgs.data_io.get_mlm_data_dict(mlm)
        ds = atmosphere_bgs.data_io.save_bgs_to_netCDF(data_dict) #,file_path=output_path)
        
        dss.append(ds)

# 5. Join the two hemispheric solutions into one global state per chop mode. dss holds
# [northern (q >= 0), southern (q <= 0, mirrored)] for each mode in turn; join_hemispheres maps
# the southern half back (latitude and Ertel PV sign-flipped) and puts both on common pressure
# and theta grids.
ds_global = {}
for i, mode in enumerate(chop_modes):
    ds_nh, ds_sh = dss[2*i], dss[2*i + 1]
    output_path = os.path.join(base_dir, f"otbgs_era5_{dtime}_full_sphere_{mode}.nc")
    ds_global[mode] = atmosphere_bgs.data_io.join_hemispheres(ds_nh, ds_sh, file_path=output_path)

# 6. Plot the joined global states: zonal wind (colour, with dashed contours for u >= 0 and
# dotted for u < 0) and geopotential (solid contours), against latitude and pseudo-height
# h = -H log(p/p00).
plot_global = True
H = physical_params['H']     # m, scale height for pseudo-height
p00 = physical_params['p00'] # Pa, reference pressure for pseudo-height
du = 10.         # m/s, zonal wind contour interval
dphi = 2e4       # m2 s-2, geopotential contour interval

if plot_global:
    fig_dir = os.path.join(base_dir, 'figs')
    os.makedirs(fig_dir, exist_ok=True)
    pseudo_height = lambda p: -H * np.log(p / p00) / 1e3   # km

    fig, ax = plt.subplots(1, len(ds_global), dpi=200, figsize=(7*len(ds_global), 5),
                           layout='tight', squeeze=False)
    umax = max(float(np.nanmax(np.abs(ds['zonal_wind']))) for ds in ds_global.values())
    umax = du * np.ceil(umax / du)
    u_levels = np.arange(-umax, umax + du/2, du)

    for a, (mode, ds) in zip(ax[0], ds_global.items()):
        lat = ds['latitude'].values
        h = pseudo_height(ds['pressure'].values)
        u = ds['zonal_wind'].values.T           # (pressure, latitude)
        phi = ds['geopotential'].values.T

        im = a.contourf(lat, h, u, levels=u_levels, cmap='RdBu_r', extend='both')
        cb = colorbar(im, a)
        cb.set_label(f"zonal wind [{ds['zonal_wind'].attrs.get('units', 'm s-1')}]")
        cs = a.contour(lat, h, u, levels=u_levels, colors='k', linewidths=0.5,
                       linestyles=['dotted' if lev < 0 else 'dashed' for lev in u_levels])
        a.clabel(cs, levels=u_levels[::2], fontsize=6, fmt='%.0f')

        phi_levels = np.arange(dphi * np.floor(np.nanmin(phi) / dphi),
                               np.nanmax(phi) + dphi, dphi)
        cs = a.contour(lat, h, phi, levels=phi_levels, colors='k', linewidths=0.8,
                       linestyles='solid')
        a.clabel(cs, fontsize=6, fmt=lambda v: f'{v/1e4:.0f}')

        # lower boundary of the MLM state
        a.plot(lat, pseudo_height(ds['surface_pressure'].values), 'k', lw=1.5)

        a.set_xlim(-90, 90)
        a.set_xticks(np.arange(-90, 91, 30))
        # extend below h = 0 so the surface (where p_s > p00) and the fields above it are visible
        h_surf = pseudo_height(ds['surface_pressure'].values)
        a.set_ylim(min(0., np.nanmin(h_surf)) - 1., np.nanmax(h))
        a.set_xlabel('latitude (degrees)')
        a.set_ylabel(f'pseudo-height -H log(p/p00) (km), H = {H/1e3:g} km')
        a.set_title(f'{mode} chop: zonal wind (colour; dashed u >= 0, dotted u < 0, every {du:g} m/s)\n'
                    f'geopotential (solid, every {dphi/1e4:g}x10$^4$ m$^2$ s$^{{-2}}$, labels in 10$^4$ m$^2$ s$^{{-2}}$)',
                    fontsize=8)

    fig.savefig(os.path.join(fig_dir, f'global_mlm_u_phi_{dtime}.png'))
    print(f'Global MLM figure saved to {fig_dir}')

# 6b. Further plots of the global state from the IDL chop only: potential temperature and zonal
# angular momentum against latitude and pseudo-height, surface pressure with surface zonal wind,
# and surface potential temperature.
plot_global_fields = True

if plot_global_fields:
    fig_dir = os.path.join(base_dir, 'figs')
    os.makedirs(fig_dir, exist_ok=True)
    pseudo_height = lambda p: -H * np.log(p / p00) / 1e3   # km

    ds = ds_global['idl']
    lat = ds['latitude'].values
    h = pseudo_height(ds['pressure'].values)
    h_surf = pseudo_height(ds['surface_pressure'].values)

    def lat_height_axes(a):
        a.plot(lat, h_surf, 'k', lw=1.5)    # lower boundary of the MLM state
        a.set_xlim(-90, 90)
        a.set_xticks(np.arange(-90, 91, 30))
        a.set_ylim(min(0., np.nanmin(h_surf)) - 1., np.nanmax(h))
        a.set_xlabel('latitude (degrees)')
        a.set_ylabel(f'pseudo-height -H log(p/p00) (km), H = {H/1e3:g} km')

    # Potential temperature: log-spaced colour levels (theta grows roughly exponentially with
    # height), with labelled contours at round values
    th = ds['potential_temperature_field'].values.T     # (pressure, latitude)
    th_levels = np.geomspace(np.nanmin(th), np.nanmax(th), 41)
    th_lines = np.array([220, 240, 260, 280, 300, 320, 340, 360, 380, 400, 450, 500, 600, 700,
                         800, 1000, 1200, 1500, 2000, 2500, 3000])
    th_lines = th_lines[(th_lines > np.nanmin(th)) & (th_lines < np.nanmax(th))]
    fig, a = plt.subplots(dpi=200, figsize=(7, 5), layout='tight')
    im = a.contourf(lat, h, th, levels=th_levels, cmap='viridis',
                    norm=matplotlib.colors.LogNorm(th_levels[0], th_levels[-1]))
    cb = colorbar(im, a)
    cb.set_label(f"potential temperature [{ds['potential_temperature_field'].attrs.get('units', 'K')}]")
    cb.set_ticks(th_lines[::2])
    cb.set_ticklabels([f'{v:g}' for v in th_lines[::2]])
    cs = a.contour(lat, h, th, levels=th_lines, colors='k', linewidths=0.5)
    a.clabel(cs, fontsize=6, fmt='%.0f')
    lat_height_axes(a)
    a.set_title('potential temperature (contours at labelled values, K)', fontsize=8)
    fig.savefig(os.path.join(fig_dir, f'global_mlm_theta_{dtime}.png'))

    # Zonal angular momentum, in units of Omega a^2
    Omega, a_earth = 7.292e-5, 6.371e6
    Z = ds['zonal_angular_momentum'].values.T / (Omega * a_earth**2)
    dZ = 0.1
    Z_levels = np.arange(dZ * np.floor(np.nanmin(Z) / dZ), np.nanmax(Z) + dZ, dZ)
    fig, a = plt.subplots(dpi=200, figsize=(7, 5), layout='tight')
    im = a.contourf(lat, h, Z, levels=Z_levels, cmap='viridis')
    cb = colorbar(im, a)
    cb.set_label(r'zonal angular momentum [$\Omega a^2$]')
    cs = a.contour(lat, h, Z, levels=Z_levels, colors='k', linewidths=0.5)
    a.clabel(cs, levels=Z_levels[::2], fontsize=6, fmt='%.1f')
    lat_height_axes(a)
    a.set_title(rf'zonal angular momentum (contours every {dZ:g} $\Omega a^2$, '
                rf'$\Omega a^2$ = {Omega*a_earth**2:.3g} m$^2$ s$^{{-1}}$)', fontsize=8)
    fig.savefig(os.path.join(fig_dir, f'global_mlm_zam_{dtime}.png'))

    # Surface pressure (left axis) and surface zonal wind (right axis)
    fig, a = plt.subplots(dpi=200, figsize=(7, 4), layout='tight')
    a.plot(lat, ds['surface_pressure'].values / 100., color='C0')
    a.set_ylabel('surface pressure [hPa]', color='C0')
    a.tick_params(axis='y', colors='C0')
    a2 = a.twinx()
    a2.plot(lat, ds['surface_zonal_wind'].values, color='C3')
    a2.axhline(0., color='C3', lw=0.5, ls=':')
    a2.set_ylabel(f"surface zonal wind [{ds['surface_zonal_wind'].attrs.get('units', 'm s-1')}]", color='C3')
    a2.tick_params(axis='y', colors='C3')
    a.set_xlim(-90, 90)
    a.set_xticks(np.arange(-90, 91, 30))
    a.set_xlabel('latitude (degrees)')
    a.set_title('surface pressure (left) and surface zonal wind (right)', fontsize=8)
    fig.savefig(os.path.join(fig_dir, f'global_mlm_ps_us_{dtime}.png'))

    # Surface potential temperature
    fig, a = plt.subplots(dpi=200, figsize=(7, 4), layout='tight')
    a.plot(lat, ds['surface_potential_temperature'].values, color='k')
    a.set_xlim(-90, 90)
    a.set_xticks(np.arange(-90, 91, 30))
    a.set_xlabel('latitude (degrees)')
    a.set_ylabel('surface potential temperature [K]')
    a.grid(lw=0.3)
    fig.savefig(os.path.join(fig_dir, f'global_mlm_ths_{dtime}.png'))
    print(f'Global field figures saved to {fig_dir}')



# 7. Top boundary: pzon from the input integrals against the top surface pressure implied by the
# solution, i.e. the bottom of the fictitious top Laguerre cells (the seeds representing the mass
# above the data, flagged in DataLoader.is_top). Each hemisphere's Laguerre diagram is rebuilt
# from its seeds and duals with the OT solver's own simulation parameters and in long double:
# the default parameters (as in data_io.reconstruct_laguerre_diagram) or double precision do not
# reproduce the solved cell areas.
plot_top = True

if plot_top:
    import _atmosphere_bgs
    from matplotlib.collections import PolyCollection

    def rebuild_laguerre_diagram(ds_hem, input_data, ot_tol=ot_tol):
        '''Laguerre diagram of one hemisphere's solution (ds_hem from save_bgs_to_netCDF).'''
        pp = input_data.pp
        slims, plims = ds_hem['ld_slims'].values, ds_hem['ld_plims'].values
        sp = _atmosphere_bgs.SimulationParameters(area_tolerance=.2*ot_tol, line_tolerance=1e-4,
                                                  min_line_resolution=3, boundary_res=10000,
                                                  max_refine_steps=1000, smin=slims[0], smax=slims[1],
                                                  pmin=plims[0], pmax=plims[1])
        y = np.vstack([ds_hem['ld_zonal_angular_momentum'].values,
                       ds_hem['ld_potential_temperature'].values]).T
        if not np.allclose(y, input_data.y):
            raise ValueError('Seeds of the solution and of the input data differ')
        return _atmosphere_bgs.LaguerreDiagram_float128(
            y, ds_hem['ld_duals'].values.astype(np.float128), pp, sp)

    def top_surface_pressure(polys, s_grid):
        '''Largest pressure of the union of the polygons at each s (NaN where none covers s).'''
        p_bottom = np.full(len(s_grid), np.nan)
        for P in polys:
            P = np.asarray(P, dtype=float)
            x0, y0 = P[:, 0], P[:, 1]
            x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
            for xa, ya, xb, yb in zip(x0, y0, x1, y1):
                lo, hi = min(xa, xb), max(xa, xb)
                sel = (s_grid >= lo) & (s_grid <= hi)
                if not sel.any():
                    continue
                if hi > lo:
                    pv = ya + (yb - ya)*(s_grid[sel] - xa)/(xb - xa)
                else:
                    pv = np.full(sel.sum(), max(ya, yb))
                p_bottom[sel] = np.fmax(p_bottom[sel], pv)
        return p_bottom

    s2lat = lambda s: np.rad2deg(np.arcsin(np.clip(s, -1, 1)))
    for i, mode in enumerate(chop_modes):
        # both hemispheres on continuous latitude axes from -90 to 90: all cells (top panel) and
        # the top of the domain (bottom panel)
        fig, ax = plt.subplots(2, 1, dpi=200, figsize=(12, 9), layout='tight')
        panels = ((1.1e5, 'all cells'), (60., 'top of the domain'))
        for j, (hem, sign) in enumerate((('southern', -1.), ('northern', 1.))):
            k = 2*i + (1 if sign < 0 else 0)            # dss / input_datas order: [NH, SH] per mode
            ds_hem, input_data = dss[k], input_datas[k]
            ld = rebuild_laguerre_diagram(ds_hem, input_data)
            is_top = input_data.is_top
            th_seed = input_data.y[:, 1]
            top_row = is_top & (th_seed == th_seed.max())     # the extra column above the top level
            polys = [np.asarray(ld.get_poly(n), dtype=float) for n in range(len(th_seed))]
            to_lat = lambda P: np.column_stack([sign*s2lat(P[:, 0]), P[:, 1]])

            # pzon from the input and the bottom of the top cells, on a fine grid in s
            lat_in = input_data.data_dict['latitude']
            s_grid = np.linspace(input_data.smin, input_data.smax, 2000)
            p_top_row = top_surface_pressure([polys[n] for n in np.where(top_row)[0]], s_grid)
            first = (j == 0)                                   # label each item once
            lab = lambda text: text if first else None

            for row, (pmax_plot, title) in enumerate(panels):
                a = ax[row]
                genuine = [to_lat(polys[n]) for n in np.where(~is_top)[0]]
                a.add_collection(PolyCollection(genuine, facecolors='none', edgecolors='0.75', linewidths=0.15))
                a.add_collection(PolyCollection([to_lat(polys[n]) for n in np.where(top_row)[0]],
                                                facecolors='C1', edgecolors='k', linewidths=0.3, alpha=0.6,
                                                label=lab('top cells above the top level')))
                other = is_top & ~top_row
                if other.any():
                    a.add_collection(PolyCollection([to_lat(polys[n]) for n in np.where(other)[0]],
                                                    facecolors='C2', edgecolors='k', linewidths=0.3, alpha=0.8,
                                                    label='top cells above a lower level'))
                a.plot(sign*lat_in, input_data.data_dict['pzon'], 'C3', lw=1.5, label=lab('pzon (input)'))
                a.plot(sign*s2lat(s_grid), p_top_row, 'k--', lw=1.0, label=lab('bottom of top cells (solution)'))
                if first:
                    a.axhline(input_data.pmin, color='k', lw=0.6, ls=':', label='pmin')
                    a.axvline(0., color='0.4', lw=0.6)
                    a.set_yscale('log')
                    a.set_ylim(pmax_plot, 0.8*input_data.pmin)
                    a.set_xlim(-90, 90)
                    a.set_xticks(np.arange(-90, 91, 30))
                    a.set_xlabel('latitude (degrees)')
                    a.set_ylabel('pressure (Pa)')
                    a.set_title(f'{mode} chop: {title} (southern hemisphere: q <= 0 solution, '
                                f'northern: q >= 0)', fontsize=9)
        ax[1].legend(fontsize=7, loc='lower left')
        fig.savefig(os.path.join(fig_dir, f'top_cells_pzon_{mode}_{dtime}.png'))
    print(f'Top-cell figures saved to {fig_dir}')
