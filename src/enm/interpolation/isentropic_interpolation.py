"""
Interpolate model-level fields onto target isentropic (theta) levels and derive isentropic
density (r), vorticity (zeta) and Ertel PV (q).
"""
import ctypes
import numpy as np
import xarray as xr
from .. import _native
from .. import physical_params as _physical_params

def apply_isentropic_interpolation(ds_int,ds_surf,
                                        exp_type=None,
                                        physical_params=None,
                                        a=None,Omega=None,g=None,kappa=None,rdgas=None,p00=None,
                                        zs=0.,
                                        nbound=1,mband=2,mumod=0.76,thref=380.,nlat_active=None,mode=None,
                                        lmovelb=False,method='sorted',polar_modification=False,
                                        surface_layer=True,thlev=None,vertical=None,n_sub=32):
    '''
    Interpolate model-level data onto isentropic levels and compute isentropic vorticity (zeta),
    isentropic density (r) and modified (Lait) PV (q). Translated directly from the IDL code
    backwa_pvinv_nbs.pro using Claude Sonnet 5.

    Parameters
    ----------
    ds_int : as apply_isentropic_interpolation, but must also carry 'pv' (Ertel PV, SI units -- the
             IDL reads it in PVU and divides by 1e6; legacy_tradv.read_tradv's own 'pv' is still in
             PVU, so the caller must do that conversion before passing it in here).
    ds_surf : must carry 'lnsp' (as produced by legacy_tradv.to_current_repo_format) -- unlike
              apply_isentropic_interpolation, this function actually uses it, for surface pressure.
    physical_params : dictionary of physical constants (a, Omega, g, rdgas, kappa, cp, p00, H; see
                      enm.physical_params). If None, the one stored in ds_int.attrs by the data
                      readers is used, or else the defaults (the IDL values: a = 6371299 m,
                      Omega = 7.292e-5 s^-1, g = 9.80665 m s^-2, rdgas = 287, kappa = 2/7,
                      cp = rdgas/kappa, p00 = 1e5 Pa). If given and ds_int also stores one, the two
                      must agree. p00 must be the reference pressure with which ds_int's theta was
                      computed. The dictionary is stored in ds_der.attrs and passed on from there
                      to the integrals and the OT background-state calculation.
    a, Omega, g, kappa, rdgas, p00 : individual overrides of physical_params (None: not overridden).
    zs : surface geopotential (IDL: zs; g*height, m^2 s^-2), broadcastable to (time,lat,lon). Defaults
         to 0 (flat/no orography) -- legacy_tradv test data has none; substitute real surface
         geopotential once available (e.g. from ERA5) for a faithful comparison. Has no effect on
         r/zeta/q unless lmovelb=True (a per-column constant offset in geopotential cancels in the
         density calculation), but is required for lmovelb.
    nbound : model level (counted from the ground) used as the lower boundary (IDL: nbound). The
             archived backwa_pvinv_nbs.pro uses 1; backwa_pvinv_ERAI.pro, which produced the legacy
             step2_integrals bs_diout files, uses 2.
    lmovelb : shift the lower boundary down to zero geopotential by extrapolating under the ground at
              constant buoyancy frequency (IDL: lmovelb=1, backwa_pvinv_nbs.pro lines 2047-2075; 0 in
              the archived code, 1 in backwa_pvinv_ERAI.pro). See _move_lower_boundary.
    method : how density and vorticity are computed.
             'sorted' (default) : finite volume, from the columns sorted by theta (see
                 _sorted_fields). The density of a level is the mass of all the air in its theta
                 bin (so positive, with exact column mass, however unstable the column) and the
                 wind is that air's mass-weighted mean; winds are then differenced on theta levels. Uses model-level data
                 only: requires nbound=1 and lmovelb=False. zs is not used.
             'montgomery' : the IDL's method (density from the Montgomery potential, winds
                 interpolated at the topmost crossing of each theta level); see
                 enm.legacy.apply_isentropic_interpolation_idl.
    polar_modification : apply the IDL's polar lower-troposphere modification (_modify_r_q) before
                         computing PV (legacy; default False). If False, q = zeta/(lait2pv*r) from
                         the unmodified fields.
    surface_layer : method='sorted' only (ignored by 'montgomery'). If True (default), the air between the
                    lowest model full level and the surface (p_s = exp(lnsp) from ds_surf) is included as a
                    well-mixed layer with the theta, u and v of the lowest model level: a level is added at
                    p_s carrying the lowest level's values, so that plb = p_s and the column mass is that of the
                    data. If False, the columns end at the lowest full level (plb = its pressure) and that layer
                    is left out (about 1.4% of the mass on the IGCM's 30 sigma levels, 0.1% for ERA5's 60).
    thlev : theta levels (K, increasing) to interpolate onto. None (default): the standard levels for
            exp_type (IGCM: 244-400 K every 2 K; ERA5: see _get_era5_theta_levels).
    vertical : method='sorted' only. How theta varies between model levels. None (default): 'pchip' for
               method='sorted'; 'montgomery' always works on the model levels.
               'linear' : theta, u and v linear in pressure. The isentropic density then steps wherever a
                   theta level crosses a model level (where d theta/dp is discontinuous), and so does PV.
               'pchip' : ln(theta) a monotone cubic (PCHIP) in ln(p), so that the density is continuous and exact for
                   layers of constant lapse rate; u and v linear in ln(p). Done by adding n_sub-1 levels in
                   every model layer (_refine_columns) before the columns are sorted. With linear theta,
                   coarse model levels (e.g. the IGCM's 30) put spurious PV maxima at the theta levels that
                   cross model levels, which the rearrangement turns into excess westerlies near 60N.
    n_sub : number of sublayers per model layer for vertical='pchip'.
    See apply_isentropic_interpolation for the remaining parameters.

    Output q, zeta, r and the boundary fields (thetalb, plb, ptop, mbot) are all full nlat in the
    latitude dimension, matching the IDL's array shapes exactly: q/zeta have NaN in the southernmost
    row, since the IDL's own vorticity loop never computes it either (see the note above dUdmu).

    Known limitation shared with the IDL: a column whose lower-boundary theta sits at or above the
    second-highest theta level (mbot >= nth-1) will index out of bounds in the bottom-density formula
    below -- the IDL has exactly the same unguarded assumption (mbot+1 implicitly assumed < nthlev).
    '''
    params = _physical_params.resolve(physical_params, ds_int.attrs, name='ds_int',
                                      a=a, Omega=Omega, g=g, kappa=kappa, rdgas=rdgas, p00=p00)
    a, Omega, g, kappa, rdgas, p00, cp = (params[k] for k in
                                          ('a','Omega','g','kappa','rdgas','p00','cp'))
    expo = (1.-kappa)/kappa
    gasfac = p00/(rdgas*g)

    if method not in ('montgomery','sorted'):
        raise ValueError(f"method must be 'montgomery' or 'sorted', not {method!r}")
    if method == 'sorted' and (nbound != 1 or lmovelb):
        raise ValueError("method='sorted' requires nbound=1 and lmovelb=False")

    if vertical is None:
        vertical = 'pchip' if method == 'sorted' else 'linear'
    if vertical not in ('linear','pchip'):
        raise ValueError(f"vertical must be 'linear' or 'pchip', not {vertical!r}")
    if vertical == 'pchip' and method != 'sorted':
        raise ValueError("vertical='pchip' requires method='sorted'")

    # get theta levels onto which to interpolate model-level data
    if thlev is None:
        thlev = _get_theta_levels(exp_type=exp_type,kappa=kappa)
    else:
        thlev = np.asarray(thlev,dtype=np.float64)
        if thlev.ndim != 1 or len(thlev) < 3 or np.any(np.diff(thlev) <= 0):
            raise ValueError('thlev must be a 1-D, strictly increasing array of at least 3 levels')
    nth = len(thlev)
    thlevh = _get_half_levels(thlev)
    lait2pv = _get_lait2pv(thlev,thref=thref,exp_type=exp_type)
    lats = ds_int.latitude.values

    # Lower boundary of the isentropic domain. Must use the unmodified model-level data.
    theta_ml = ds_int['theta'].values
    p_ml = ds_int['p'].values
    nlev = theta_ml.shape[1]

    # Top of the isentropic domain reliably covered by the data (IDL: topminth, nthlim).
    nthlim, topminth = _get_top_theta_limit(theta_ml,thlevh)

    if method == 'sorted':
        u_ml, v_ml = ds_int['u'].values, ds_int['v'].values
        if vertical == 'pchip': # before the surface layer is added: that layer is well mixed
            theta_ml, p_ml, u_ml, v_ml = _refine_columns(theta_ml,p_ml,u_ml,v_ml,n_sub)
        if surface_layer:
            theta_ml, p_ml, u_ml, v_ml = _add_surface_layer(theta_ml,p_ml,u_ml,v_ml,
                                                            np.exp(ds_surf['lnsp'].values[:,0]))
        S = _sorted_fields(theta_ml,p_ml,u_ml,v_ml,lats,
                           ds_int.longitude.values,thlev,thlevh,a=a,Omega=Omega,g=g)
        thetalb, plb, ptop, mbot, r, zeta, utermarr, vtermarr = (S[k] for k in
            ('thetalb','plb','ptop','mbot','r','zeta','utermarr','vtermarr'))
        medianths, mmed = _get_mmed(thetalb,lats,thlev,mumod=mumod)
    else:
        thetalb, plb = _get_lower_boundary(theta_ml,p_ml,nbound=nbound)

        ## Hydrostatic integration of geopotential from the surface upward (IDL: zarr), one model half-
        ## layer at a time, exactly as the IDL does it.
        ps = np.exp(ds_surf['lnsp'].values[:,0]) # (time,lat,lon)
        t_ml = theta_ml * (p_ml/p00)**kappa # temperature on model levels (IDL: tarr, first-loop usage)
        zs = np.broadcast_to(np.asarray(zs,dtype=np.float64),thetalb.shape)
        z_ml = np.empty_like(p_ml)
        z_ml[:,-1] = zs + rdgas*t_ml[:,-1]*np.log(ps/p_ml[:,-1])
        for l in range(nlev-2,-1,-1):
            z_ml[:,l] = z_ml[:,l+1] + rdgas*0.5*(t_ml[:,l+1]+t_ml[:,l])*np.log(p_ml[:,l+1]/p_ml[:,l])
        zlb = z_ml[:,-nbound] # geopotential at the lower-boundary model level (IDL: zlb, lbound=1 case)

        # Optionally move the lower boundary under the ground to zero geopotential (IDL: lmovelb=1).
        # Everything downstream (mbot, mmed, density, vorticity, integrals) uses the shifted boundary.
        if lmovelb:
            thetalb, plb, zlb, T_extrap, extrap, mupper = _move_lower_boundary(
                thetalb,plb,zlb,zs,thlev,g=g,rdgas=rdgas,kappa=kappa,p00=p00)

        mbot = _get_lowest_theta_index(thlev,thetalb)
        medianths, mmed = _get_mmed(thetalb,lats,thlev,mumod=mumod)

        # Compute isentropic vorticity -- identical to apply_isentropic_interpolation.
        ds_int['U'] = ds_int['u'] * np.cos(np.radians(ds_int.latitude)) / a
        target_vars = ['U', 'theta']
        # Midpoint between the last and first row (wrapping around a pole) is meaningless and must be
        # dropped; this is a wraparound exclusion by position, not a check for an exact +/-90 gridpoint
        # (a Gaussian grid, e.g. from legacy_tradv, never has one -- only a regular lat/lon grid does).
        lat_indices = np.arange(len(lats) - 1)
        U_th_lat_mids = ds_int[target_vars].map(
            lambda var: .5*(var.roll(latitude=-1, roll_coords=False) + var).isel(latitude=lat_indices)
        )
        ds_int['V'] = ds_int['v'] * np.cos(np.radians(ds_int.latitude)) / a
        target_vars = ['V', 'theta']
        V_th_lon_mids = ds_int[target_vars].map(
            lambda var: .5*(var.roll(longitude=-1, roll_coords=False) + var)
        )
        U_interp = _interpolate_stable(U_th_lat_mids['theta'].values, {'U':U_th_lat_mids['U'].values}, thlev, fill_value=np.nan)
        V_interp = _interpolate_stable(V_th_lon_mids['theta'].values, {'V':V_th_lon_mids['V'].values}, thlev, fill_value=np.nan)
        if lmovelb:
            U_interp['U'], V_interp['V'] = _extend_winds_below_boundary(U_interp['U'],V_interp['V'],extrap,mupper)

        ## compute isentropic vorticity by differencing winds.
        ## IDL stores u/v on a latitude half-grid with one extra row at each pole (muh(0)=1 at the north
        ## pole, muh(nlat)=-1/0 at the south -- see backwa_pvinv_nbs.pro), which never gets assigned a
        ## value, so those rows are implicitly U=V=0. That lets it difference across the row next to the
        ## north pole using this zero boundary, but its main loop only ever runs j=0..nlat-2
        ## (`for j=0,nlatend-1`, nlatend=nlat-1), so the southernmost row is simply never computed. This
        ## asymmetry (pole boundary condition in the north, row just dropped in the south) is reproduced
        ## here as-is for comparability -- it's a property of the legacy code, not of whether the real
        ## data reaches the poles. mu=1 (not lats[0]) is the fixed boundary value, matching IDL's
        ## convention regardless of where the first real data row actually is (e.g. ~89.46 deg on a
        ## Gaussian grid, vs exactly 90 on a regular lat/lon grid).
        mu_full = np.sin(np.deg2rad(lats))  # mu(j) = sin(lat(j)), all nlat rows
        mu_mids = 0.5*(mu_full[:-1] + mu_full[1:])  # muh(j) for j=1..nlat-1: nlat-1 midpoints
        mu_mids = np.concatenate([[1.], mu_mids])  # prepend muh(0)=1, the fixed north-pole boundary
        U_pole = np.zeros_like(U_interp['U'][:,:,:1,:])  # explicit U=0 boundary, for every theta level
        U_mids_padded = np.concatenate([U_pole, U_interp['U']], axis=2)  # (time,theta,nlat,lon)

        # IDL zero-fills u/v below ground (uth/vth default to 0) and only differences across a pair of
        # neighbouring half-grid rows/columns where BOTH are valid (utest/vtest: product != 0); where
        # either neighbour is below ground the shear term is left at 0 (never computed), so the point
        # still contributes pure planetary vorticity 2*Omega*mu. Python fills below-ground points with
        # NaN instead of 0, so a plain np.diff would propagate NaN one row/column further in than IDL's
        # zero-fill, dropping that boundary-adjacent point's vorticity (and hence circulation)
        # altogether. Replicate IDL's masking explicitly instead of just switching the fill value to 0
        # (which would instead difference a real wind against a phantom zero and fabricate shear).
        U_valid = ~np.isnan(U_mids_padded)  # pole row is real 0., not missing -> already valid
        U_filled = np.where(U_valid, U_mids_padded, 0.0)
        dUdmu_pair_valid = U_valid[:,:,:-1,:] & U_valid[:,:,1:,:]
        dUdmu = np.where(
            dUdmu_pair_valid,
            np.diff(U_filled,axis=2) / np.diff(mu_mids)[None,None,:,None],
            0.0,
        )  # (time,theta,nlat-1,lon)

        lons = np.deg2rad(ds_int.longitude.values)
        _, lon_period = _periodic_longitude_domain(ds_int.longitude.values)  # full circle or a periodic sector
        V_valid = ~np.isnan(V_interp['V'])
        V_filled = np.where(V_valid, V_interp['V'], 0.0)
        dVdl_pair_valid = V_valid & np.roll(V_valid, shift=1, axis=-1)  # wraps in longitude, like the prepend below
        dVdl = np.where(
            dVdl_pair_valid,
            np.diff(V_filled, axis=-1, prepend=V_filled[:,:,:,-1:]) / np.diff(lons, prepend=lons[-1:]-lon_period),
            0.0,
        )
        dVdl = dVdl[...,:-1,:] # match dUdmu's row range (0..nlat-2); the last row is never computed (see above)

        mu = np.sin(np.deg2rad(lats))[:-1][None,None,:,None] # sin(lat) at the computed rows, 0..nlat-2
        utermarr = - dUdmu
        vtermarr = (1/(1-mu**2))*dVdl
        zeta = 2*Omega*mu - dUdmu + (1/(1-mu**2))*dVdl # (time,theta,nlat-1,lon)
        nan_row = np.full_like(zeta[:,:,:1,:], np.nan)
        utermarr = np.concatenate([utermarr, nan_row], axis=2)
        vtermarr = np.concatenate([vtermarr, nan_row], axis=2)
        zeta = np.concatenate([zeta, nan_row], axis=2) # (time,theta,nlat,lon); last row never computed

        # Isentropic density via the Montgomery potential (IDL: zarr -> marr/mont -> denth). Geopotential
        # on model levels (z_ml) and the lower boundary (zlb) were computed above.

        ## Pressure (-> temperature) on full theta levels, and pressure+geopotential on the single top
        ## half-level boundary thtop=thlevh[-1] (IDL: tth/tarr and ptop/ztop respectively). The
        ## fallback-to-top-model-level behaviour for thtop mirrors apply_isentropic_interpolation's ptop.
        full_interp = _interpolate_stable(theta_ml, {'p':p_ml}, thlev, fill_value=np.nan)
        p_full = full_interp['p']
        p_full = np.where(np.isfinite(p_full),p_full,p_ml[:,0:1])
        T_full = thlev[None,:,None,None] * (p_full/p00)**kappa # IDL: tth / tarr (second-loop usage)
        if lmovelb:
            T_full = np.where(extrap,T_extrap,T_full) # temperature on levels under the old boundary

        half_interp = _interpolate_stable(theta_ml, {'p':p_ml,'z':z_ml}, thlevh, fill_value=np.nan)
        ptop = half_interp['p'][:,-1,:,:]
        ptop = np.where(np.isfinite(ptop),ptop,p_ml[:,0])
        ztop = half_interp['z'][:,-1,:,:]
        ztop = np.where(np.isfinite(ztop),ztop,z_ml[:,0])
        ttop = thlevh[-1] * (ptop/p00)**kappa # IDL: ttop

        ## Integrate M downward from the top (IDL: marr). Computed for every level/column uniformly;
        ## only levels at/above each column's own mbot are actually used below.
        mthtop = cp*T_full[:,-1] + ztop # IDL: mthtop
        dtharr = np.concatenate([np.diff(thlev), [thlevh[-1]-thlev[-1]]]) # full-level spacing (IDL: dtharr)
        dthothh = dtharr / thlevh[1:] # spacing normalised by the intervening half level (IDL: dthothh)
        M = np.empty_like(T_full)
        M[:,-1] = mthtop
        for m in range(nth-2,-1,-1):
            M[:,m] = M[:,m+1] - cp*0.5*(T_full[:,m+1]+T_full[:,m])*dthothh[m]

        ## Differentiate M to get density: a quadratic fit through (thlb,thlev[mbot],thlev[mbot+1]) at the
        ## lower boundary, a standard 3-point finite difference for interior levels, and a one-sided
        ## formula anchored on the top boundary -- the IDL's three separate regimes (lines 2132-2166).
        thm_i,tho_i,thp_i = (x[None,:,None,None] for x in (thlev[:-2],thlev[1:-1],thlev[2:]))
        Mm,Mo,Mp = M[:,:-2], M[:,1:-1], M[:,2:]
        dmdth_int = (Mp-Mm)/(thp_i-thm_i)
        d2mdth2_int = ((Mp-Mo)/(thp_i-tho_i) - (Mo-Mm)/(tho_i-thm_i)) * 2./(thp_i-thm_i)
        r_int = -gasfac*d2mdth2_int*(dmdth_int/cp)**expo # (time,nth-2,lat,lon), for full levels 1..nth-2

        backward_deriv = (M[:,-1]-M[:,-2])/(thlev[-1]-thlev[-2])
        dmdth_top = cp*T_full[:,-1]/thlev[-1]
        d2mdth2_top = (cp*ttop/thlevh[-1] - backward_deriv) / (thlevh[-1]-thlevh[-2])
        r_top = -gasfac*d2mdth2_top*(dmdth_top/cp)**expo # (time,lat,lon), top full level only

        thm_b,thp_b = thlev[mbot], thlev[mbot+1] # (time,lat,lon); see the docstring's known-limitation note
        mm_b = np.take_along_axis(M,mbot[:,None],axis=1)[:,0]
        mp_b = np.take_along_axis(M,(mbot+1)[:,None],axis=1)[:,0]
        dth_b = thp_b - thm_b
        under = dth_b*(thp_b*thm_b - thetalb*thetalb)
        dmdth_bot = (mp_b*(thm_b**2-thetalb**2) + mm_b*(thetalb**2+thp_b**2-2*thp_b*thm_b)
                     - zlb*dth_b**2) / under
        d2mdth2_bot = (mp_b*thm_b - mm_b*thp_b + zlb*dth_b)*2./under
        r_bot = -gasfac*d2mdth2_bot*(dmdth_bot/cp)**expo # (time,lat,lon), mbot level only

        r = np.full(T_full.shape,np.nan)
        r[:,1:-1] = r_int
        r[:,-1] = r_top
        np.put_along_axis(r,mbot[:,None],r_bot[:,None],axis=1) # overwrite the per-column mbot level
        # r keeps the full nlat -- no latitude-differencing dependency, so (unlike zeta) there's no row
        # it can't compute; matches denth's full-row range, and thetalb/plb/ptop/mbot below are already
        # full nlat too (no latitude-differencing dependency, computed directly per-column).

        # Distribute mass uniformly on the lowest band of theta levels, mbot..mbot+mband, so that the mass of
        # each column between the lower boundary pressure and ptop is respected exactly (IDL: lbound=1).
        all_cols = np.ones(mbot.shape,dtype=bool)
        r = _set_bottom_density(r,mbot,mbot+mband,thlevh,thetalb,plb,ptop,all_cols,g=g)

    # Levels below the lower boundary are not part of the domain
    below = np.arange(nth)[None,:,None,None] < mbot[:,None]
    r = np.where(below,np.nan,r).astype(r.dtype,copy=False)
    zeta = np.where(below,np.nan,zeta)
    zeta_unmod = zeta.copy()

    # Cap relative vorticity and flatten density up to the first PV minimum in the polar lower
    # troposphere, then compute modified (Lait) PV
    if polar_modification:
        zeta, r, q, modified = _modify_r_q(zeta,r,lait2pv,thlevh,thetalb,plb,ptop,mbot,mmed,
                                           lats,Omega=Omega,g=g,mband=mband,nlat_active=nlat_active)
    else:
        modified = np.zeros(mbot.shape,dtype=bool)
        with np.errstate(divide='ignore',invalid='ignore'):
            q = zeta/(lait2pv[None,:,None,None]*r)

    # Mass checks. Grid-box areas from cos(latitude), normalised so that they sum to 4 pi a^2 (an
    # approximation on a Gaussian grid). Below ptop the mass is the isentropic density integrated
    # over theta: each level spans its half levels, except the lowest (mbot), which starts at the
    # lower boundary thetalb (consistent with _set_bottom_density). Above ptop it is ptop/g.
    sphere_area = 4*np.pi*a**2
    box_area = np.broadcast_to(np.cos(np.deg2rad(lats))[:,None], r.shape[2:]).astype(np.float64)
    box_area = box_area * sphere_area / box_area.sum()                  # (lat, lon), m^2
    dth_lev = np.broadcast_to(np.diff(thlevh)[None,:,None,None], r.shape).copy()
    dth_bot = np.take_along_axis(thlevh[None,:,None,None]*np.ones_like(thetalb)[:,None],
                                 (mbot+1)[:,None], axis=1)[:,0] - thetalb # (time, lat, lon)
    np.put_along_axis(dth_lev, mbot[:,None], dth_bot[:,None], axis=1)
    col_mass_below = np.nansum(r*dth_lev, axis=1)                     # (time, lat, lon), kg m^-2
    mass_below = (col_mass_below*box_area).sum(axis=(-2,-1))          # (time,), kg
    mass_above = ((ptop/g)*box_area).sum(axis=(-2,-1))                # (time,), kg
    mass_total = mass_below + mass_above
    ps_true = np.exp(ds_surf['lnsp'].values[:,0])
    for t_i in range(mass_total.shape[0]):
        print(f'Mass check (time {t_i}):')
        print(f'  1. total mass of the atmosphere (incl. above ptop): {mass_total[t_i]:.6e} kg')
        print(f'  2. mean surface pressure, g x total mass / (4 pi a^2): '
              f'{g*mass_total[t_i]/sphere_area:.2f} Pa')
        print(f'     for comparison, area-mean surface pressure from the data: '
              f'{(ps_true[t_i]*box_area).sum()/sphere_area:.2f} Pa; area-mean lower-boundary '
              f'pressure plb: {(plb[t_i]*box_area).sum()/sphere_area:.2f} Pa')
        print(f'  3. mass above ptop: {mass_above[t_i]:.6e} kg '
              f'({mass_above[t_i]/mass_total[t_i]:.3%} of total)')
        print(f'  4. mass below ptop: {mass_below[t_i]:.6e} kg '
              f'({mass_below[t_i]/mass_total[t_i]:.3%} of total)')

    # Define output
    if method == 'sorted':
        method_vars = {'u' : S['u'], 'v' : S['v']} # mass-weighted mean winds in the theta bins
    else:
        method_vars = {'U_lat_mids' : U_interp['U'], 'V_lon_mids' : V_interp['V'], 'p' : p_full, # interpolated variables
                       'mont' : M, 'zlb' : zlb, 'ztop' : ztop} # new vs. apply_isentropic_interpolation
    vars_dict = {**method_vars,
                 'utermarr' : utermarr, 'vtermarr' : vtermarr, 'zeta_unmod' : zeta_unmod, # contributions to vorticity
                 'q' : q, 'zeta' : zeta, 'r' : r, # derived variables
                 'thetalb' : thetalb, 'plb' : plb, 'ptop' : ptop, 'mbot' : mbot, # boundary diagnostics
                 'medianths' : medianths, 'mmed' : mmed, 'lait2pv' : lait2pv, 'thlev' : thlev, 'thlevh' : thlevh, # levels
                 'polar_modified' : modified, 'nthlim' : nthlim, 'topminth' : topminth}

    # netCDF-ready dataset of the derived fields, for direct ds_der.to_netcdf(...). time has no real
    # meaning yet (one input timestep in, indexed 0..ntime-1); latitude/longitude are ds_int's own
    # coordinates, unchanged (r/zeta/q are already on that same full grid -- see the note above).
    ds_der = xr.Dataset(
        data_vars={
            'r' : (('time','thlev','latitude','longitude'), r),
            'zeta' : (('time','thlev','latitude','longitude'), zeta),
            'q' : (('time','thlev','latitude','longitude'), q),
            'ptop' : (('time','latitude','longitude'), ptop),
            'lait2pv' : (('thlev',), lait2pv),
            'thetalb' : (('time','latitude','longitude'),thetalb),
            'mmed' : (('time'),mmed),
            'polar_modified' : (('time','latitude','longitude'),modified), # columns where the
                # polar lower-troposphere density-redistribution (_modify_r_q) was applied
        },
        coords={
            'time' : np.arange(r.shape[0]),
            'thlev' : thlev,
            'latitude' : ds_int.latitude.values,
            'longitude' : ds_int.longitude.values,
        },
        attrs=_physical_params.to_attrs(params), # physical constants, passed on to the integrals
    )

    if method == 'sorted':
        ds_der.attrs.update(vertical_interpolation=vertical)
        if vertical == 'pchip':
            ds_der.attrs.update(n_sub=int(n_sub))

    if mode == 'testing':
        return vars_dict, ds_der
    else:
        return ds_der

##############################################################
# Funtions for getting theta levels onto which to interpolate

def _get_theta_levels(exp_type=None,kappa=2./7.):
    if exp_type == 'IGCM':
        thlev = _get_igcm_theta_levels()    
    elif exp_type == 'ERA5':
        thlev = _get_era5_theta_levels(kappa=kappa)
    else:
        thlev = _get_era5_theta_levels(kappa=kappa)
    return thlev

def _get_igcm_theta_levels(th0=244.,thtop=400.,dth=2.):
    '''Defines evenly spaced theta levels from th0 to thtop spaced by dth'''
    thlev = np.arange(th0,thtop+dth,dth)
    return thlev


def _get_era5_theta_levels(th0=218.,thlow=320.,dthunder=1.5,
                          thmid=450.,thref=380,expansion_fact=0.982,
                          dz=1.,hden=6.5,kappa=2/7,nthlev_strat=43):
    '''
    Defines theta levels for ERA5 experiments
    
    - Overworld levels: evenly spaced in pseudo-height, then converted to
      theta via theta = thref * exp(z / zscal).
    - Underworld levels: start uniform (spacing dthunder), then the spacing
      is smoothly expanded ("bexpand") as theta approaches thmid, so it
      blends into the first Overworld gap without a jump.
    
    Input:
        th0 - minimum theta level
        thlow - theta level upto which levels are evenly spaced
        dthunder - constant spacing for 'underworld' levels
        thmid - determines where to start exponentially-spaced levels
        thref - reference theta determines splicing between underworld and overworld
        expansion_fact - defines expansion of theta levels up to thmid
        hden - density scale height in km (RT/g for T=222K)
        kappa - ratio R/c_p
        nthlev_strat - number of (exponentially spaced) theta levels in the stratosphere
    Output:
        thlev - array of theta levels
    '''
 
    # --- Overworld: evenly spaced in pseudo-height, converted to theta ---
    nthlev = int(nthlev_strat)
    zscal = hden / kappa        # exponential height scale for theta
    z0 = zscal * np.log(thmid / thref)
    zarr = np.arange(nthlev) * dz + dz + z0
    thlev = thref * np.exp(zarr / zscal)
 
    # --- Underworld: uniform, then expanding spacing up to thmid ---
    nunder = round((thlow - th0) / dthunder)
    thunder = list(th0 + np.arange(nunder) * dthunder)
 
    dthmid = thlev[1] - thlev[0]
    bexpand =  expansion_fact * (dthmid - dthunder) / (thmid - thlow)
 
    th = thlow
    while th < thmid:
        thunder.append(th)
        dtcur = dthunder + bexpand * (th - thlow)
        th = th + dtcur
    thunder = np.array(thunder)
 
    # --- Concatenate underworld and overworld ---
    thlev = np.concatenate([thunder, thlev])
    
    return thlev

def _get_half_levels(thlev):
    '''Theta half-levels (IDL thlevh): midpoints between levels, extended by half a spacing at each end.
    Length is len(thlev)+1; thlevh[-1] is the top boundary thtop.'''
    dth = np.diff(thlev)
    thlevh = np.empty(len(thlev) + 1, dtype=float)
    thlevh[0] = thlev[0] - 0.5 * dth[0]
    thlevh[1:-1] = thlev[:-1] + 0.5 * dth
    thlevh[-1] = thlev[-1] + 0.5 * dth[-1]
    return thlevh

def _get_lait2pv(thlev,thref=380.,exp_type=None):
    '''Factor converting Ertel PV to modified (Lait) PV: (theta/thref)^4.5 for theta >= thref, else 1.

    IDL only ever overwrites lait2pv's initial all-1 value (backwa_pvinv_nbs.pro lines 1051-1052)
    inside the expstem='di', ldiscret=2 branch (lines 1098-1114). IGCM runs (expstem='lc1') fall
    into the "else" branch instead, whose ldiscret cases never touch lait2pv -- it stays 1
    everywhere, i.e. no Lait modification (plain Ertel PV) for IGCM.'''
    lait2pv = np.ones(len(thlev))
    if exp_type == 'IGCM':
        return lait2pv
    above = thlev >= thref
    lait2pv[above] = (thlev[above] / thref) ** 4.5
    return lait2pv

########################################################################
# Function for the top of the isentropic domain covered by the data

def _get_top_theta_limit(theta,thlevh):
    '''Index of the highest theta level reliably covered by the data at the top of the model domain
    (IDL: nthlim, topminth).

    topminth is the minimum potential temperature on the top model level over the whole horizontal
    domain: the highest theta guaranteed to be covered by every column at the top of the data. nthlim
    is the index of the last theta half-level at or below topminth, i.e. the count of theta levels fully
    covered by the data (IDL finds the first half-level above topminth and subtracts one, falling back
    to the top theta level, nthlev, if none are above -- both cases reduce to the same formula here,
    since topminth is always well above thlevh[0] in practice). This is a diagnostic boundary consumed
    by later wave-activity stages (which loop over levels 0:nthlim-1); it does not affect q/zeta/r here.

    theta : (time, model_level, lat, lon), level 0 = top. thlevh : (ntheta+1,) half levels.
    Returns nthlim : (time,) int, topminth : (time,)
    '''
    topminth = theta[:,0].min(axis=(-2,-1))
    nthlim = np.searchsorted(thlevh,topminth,side='right') - 1
    return nthlim, topminth

########################################################################
# Functions for the lower boundary of the isentropic domain

def _get_lower_boundary(theta,p,nbound=1):
    '''Theta and pressure of the lower boundary of the isentropic domain (IDL, lbound=1).
    The boundary is model level nlev-nbound. If the lowest model level is warmer than that level
    (statically unstable layer between them), the boundary theta is raised to the lowest-level value,
    i.e. the unstable layer is moved below the boundary. With nbound=1 this never changes anything.
    
    theta, p : (time, model_level, lat, lon), level 0 = top, last level = lowest.
    Returns thetalb, plb : (time, lat, lon)
    '''
    th_surf = theta[:,-1]
    th_lb = theta[:,-nbound]
    thetalb = np.where(th_surf > th_lb, th_surf, th_lb)
    plb = p[:,-nbound]
    return thetalb, plb

def _move_lower_boundary(thetalb,plb,zlb,zs,thlev,g=9.80665,rdgas=287.,kappa=2./7.,p00=1.e5,
                         brunt=1.25e-2,th00=300.):
    '''Shift the lower boundary down to zero geopotential (IDL: lmovelb=1, backwa_pvinv_nbs.pro
    lines 2047-2075; zsav is zeroed there, so the target is geopotential 0, as in
    backwa_pvinv_ERAI.pro).

    The atmosphere is extrapolated under the ground assuming constant buoyancy frequency `brunt`
    (dtheta/dPhi = dthdz), so the new boundary theta is thsref = thetalb - dthdz*zs. Columns are only
    shifted where at least one theta level lies strictly between thsref and thetalb (IDL: thgr). On
    those levels, pressure is integrated hydrostatically downward from the old boundary, giving the
    extrapolated temperature. The new boundary pressure follows the same way, with the boundary
    geopotential reduced by zs.

    thetalb, plb (Pa), zlb, zs (geopotential) : (time, lat, lon) ; thlev : (theta,)
    Returns thetalb, plb, zlb shifted ; T_extrap : (time, theta, lat, lon), the temperature on the
    extrapolated levels (NaN elsewhere) ; extrap : bool, same shape, the extrapolated levels ;
    mupper : (time, lat, lon), index of the lowest theta level at or above the original boundary
    (winds there are copied to the extrapolated levels, see _extend_winds_below_boundary).
    '''
    dthdz = (th00/g)*brunt*brunt/g
    thsref = thetalb - dthdz*zs
    th = thlev[None,:,None,None]
    extrap = (th > thsref[:,None]) & (th < thetalb[:,None])
    shift = extrap.any(axis=1)
    mupper = _get_lowest_theta_index(thlev,thetalb)
    zextrap = (th - thsref[:,None])/dthdz

    # Integrate downward level by level (IDL pressures are normalised by p00)
    pupper = plb.astype(np.float64)/p00
    zupper = zlb.astype(np.float64)
    T_extrap = np.full(extrap.shape,np.nan)
    for m in range(len(thlev)-1,-1,-1):
        sel = extrap[:,m]
        if not sel.any():
            continue
        dz = zextrap[:,m] - zupper
        pnew = pupper - (dz/(rdgas*thlev[m]))*pupper**(1.-kappa)
        pupper = np.where(sel,pnew,pupper)
        T_extrap[:,m] = np.where(sel,thlev[m]*pupper**kappa,np.nan)
        zupper = np.where(sel,zextrap[:,m],zupper)

    zlb_new = np.where(shift,zlb - zs,zlb)
    dz = zlb_new - zupper
    plb_new = np.where(shift,(pupper - (dz/(rdgas*thsref))*pupper**(1.-kappa))*p00,plb)
    thetalb_new = np.where(shift,thsref,thetalb)
    return thetalb_new, plb_new, zlb_new, T_extrap, extrap, mupper

def _extend_winds_below_boundary(U,V,extrap,mupper):
    '''Copy the half-grid winds on the lowest theta level above the original lower boundary onto the
    extrapolated levels below it (IDL: uth(i,j,m)=uth(i,j,mupper), vth(i,j,m)=vth(i,j,mupper) in the
    lmovelb block).

    The IDL modifies, in column (i,j), the latitude midpoint between rows j-1 and j (U[:,:,j-1] here)
    and the longitude midpoint between columns i-1 and i (V[...,i-1] here). The midpoint between the
    last and first longitude is never modified: the IDL's lmovelb change to it (column 0) is
    overwritten afterwards by the periodic boundary condition vth(0)=vth(nlon).

    U : (time, theta, nlat-1, lon) ; V : (time, theta, lat, lon) ; extrap : (time, theta, lat, lon) bool ;
    mupper : (time, lat, lon). Returns U, V.
    '''
    nth = U.shape[1]
    mup = np.clip(mupper,0,nth-1)

    mask_u = extrap[:,:,1:,:]
    U_up = np.take_along_axis(U,mup[:,None,1:,:],axis=1)
    U = np.where(mask_u,U_up,U)

    mask_v = np.zeros_like(extrap)
    mask_v[...,:-1] = extrap[...,1:]
    mup_v = np.concatenate([mup[...,1:],mup[...,:1]],axis=-1) # last entry unused (mask is False)
    V_up = np.take_along_axis(V,mup_v[:,None],axis=1)
    V = np.where(mask_v,V_up,V)
    return U, V

def _get_lowest_theta_index(thlev,thetalb):
    '''Index of the lowest theta level at or above the lower-boundary theta (IDL: mbot=where(thlev ge thsurf)(0)).
    Equals len(thlev) where the boundary theta exceeds all theta levels.'''
    return np.searchsorted(thlev,thetalb,side='left')

def _get_mmed(thetalb,lats,thlev,mumod=0.76):
    '''Define the theta range of the polar lower troposphere (IDL: medianths, mmed).
    medianths : zonal-mean lower-boundary theta on the first latitude row (from the north) with
                sin(lat) < mumod.
    mmed : index of the first theta level above medianths. 
    thetalb : (time, lat, lon) on the full latitude grid; lats : full latitude vector (north to south).
    '''
    mu = np.sin(np.deg2rad(lats))
    below = np.where(mu < mumod)[0]
    ntime = thetalb.shape[0]
    if below.size == 0:
        return np.full(ntime,np.nan), np.zeros(ntime,dtype=int)
    medianths = thetalb[:,below[0],:].mean(axis=-1)
    mmed = np.searchsorted(thlev,medianths,side='right')
    return medianths, mmed

def _set_bottom_density(r,mbot,minband,thlevh,thetalb,plb,ptop,cols,g=9.80665):
    '''Overwrite isentropic density on levels mbot..minband (inclusive) with a constant such that the mass
    of the column between plb and ptop is respected exactly.
    IDL: massbot=(plb-ptop)*p00/ga-denint ; denth(mbot:minband)=massbot/(thlevh(minband+1)-thlb)
    where denint integrates density over levels above minband up to the top boundary.
    
    r : (time, theta, lat, lon); mbot, minband, thetalb, plb, ptop : (time, lat, lon) 
    cols : (time, lat, lon) bool, columns to modify.
    Non-finite density above the band (levels above the data) is treated as zero mass.
    '''
    nth = r.shape[1]
    dthh = np.diff(thlevh)[None,:,None,None]
    k = np.arange(nth)[None,:,None,None]
    ok = cols & (minband <= nth-2)
    above = k > minband[:,None]
    term = np.where(above & np.isfinite(r), r*dthh, 0.0)
    denint = term.sum(axis=1,dtype=np.float64)
    massbot = (plb.astype(np.float64) - ptop.astype(np.float64))/g - denint
    top_edge = thlevh[np.clip(minband+1,0,nth)]
    rbot = massbot/(top_edge - thetalb)
    band = ok[:,None] & (k >= mbot[:,None]) & (k <= minband[:,None])
    return np.where(band,rbot[:,None],r).astype(r.dtype,copy=False)

########################################################################
# Functions for method='sorted': finite-volume density and winds from columns sorted by theta

def _add_surface_layer(theta,p,u,v,ps):
    '''
    Add a level at the surface pressure ps (time, lat, lon) at the bottom of the columns (time, model_level,
    lat, lon; either level order in p), with the theta, u and v of the lowest model level, so that the air
    between that level and the surface is a well-mixed layer. Where ps is below the lowest level's pressure
    the new level is put at that pressure (a layer of zero thickness).
    '''
    bottom_last = np.nanmean(p[:,-1]) > np.nanmean(p[:,0])
    ib = -1 if bottom_last else 0
    p_s = np.maximum(np.asarray(ps,dtype=p.dtype),p[:,ib])[:,None]
    add = lambda x,new: np.concatenate([x,new],axis=1) if bottom_last else np.concatenate([new,x],axis=1)
    return add(theta,theta[:,[ib]]), add(p,p_s), add(u,u[:,[ib]]), add(v,v[:,[ib]])

def _pchip_slopes(x,y):
    '''
    Derivatives dy/dx at the nodes of the monotone cubic (PCHIP; Fritsch & Butland 1984, the formulas of
    scipy.interpolate.PchipInterpolator) along axis 1, for nodes x that differ from column to column.
    '''
    h = np.diff(x,axis=1)
    m = np.diff(y,axis=1)/h
    d = np.zeros_like(y)
    w1, w2 = 2*h[:,1:]+h[:,:-1], h[:,1:]+2*h[:,:-1]
    with np.errstate(divide='ignore',invalid='ignore'):
        inner = (w1+w2)/(w1/m[:,:-1]+w2/m[:,1:])
    d[:,1:-1] = np.where(m[:,:-1]*m[:,1:] > 0.,inner,0.)
    def end(h0,h1,m0,m1): # one-sided three-point estimate, limited to preserve the shape
        e = ((2*h0+h1)*m0-h0*m1)/(h0+h1)
        e = np.where(np.sign(e) != np.sign(m0),0.,e)
        return np.where((np.sign(m0) != np.sign(m1)) & (np.abs(e) > 3*np.abs(m0)),3*m0,e)
    d[:,0] = end(h[:,0],h[:,1],m[:,0],m[:,1])
    d[:,-1] = end(h[:,-1],h[:,-2],m[:,-1],m[:,-2])
    return d

def _refine_columns(theta,p,u,v,n_sub):
    '''
    Add n_sub-1 levels inside every model layer, equally spaced in ln(p): ln(theta) from the monotone cubic in ln(p)
    through the model levels, u and v linear in ln(p). The model levels themselves are kept unchanged.
    theta, p, u, v : (time, model_level, lat, lon), pressure monotonic in either level order (which is kept).
    '''
    n_sub = int(n_sub)
    if n_sub < 1:
        raise ValueError('n_sub must be at least 1')
    theta, p, u, v = (np.asarray(x,dtype=np.float64) for x in (theta,p,u,v))
    x, y = np.log(p), np.log(theta)
    h = np.diff(x,axis=1)
    if not ((h > 0).all() or (h < 0).all()):
        raise ValueError("vertical='pchip' needs pressure strictly monotonic with model level")
    d = _pchip_slopes(x,y)
    nlay = p.shape[1]-1
    out = [np.empty((p.shape[0],nlay*n_sub+1)+p.shape[2:]) for _ in range(4)]
    for o,f in zip(out,(theta,p,u,v)):
        o[:,::n_sub] = f
    for k in range(1,n_sub):
        t = k/n_sub
        y_k = ((1+2*t)*(1-t)**2*y[:,:-1] + t*(1-t)**2*h*d[:,:-1]
               + t**2*(3-2*t)*y[:,1:] - t**2*(1-t)*h*d[:,1:])
        out[0][:,k::n_sub] = np.exp(y_k)
        out[1][:,k::n_sub] = np.exp(x[:,:-1]+t*h)
        for o,f in zip(out[2:],(u,v)):
            o[:,k::n_sub] = (1-t)*f[:,:-1]+t*f[:,1:]
    return out

def _sorted_fields(theta,p,u,v,lats,lons,thlev,thlevh,a,Omega,g=9.80665):
    '''
    Isentropic density, winds and vorticity from the model columns sorted by theta.

    With theta, u and v linear in pressure between model levels, level m holds all the air of the
    column with theta between its half levels, at whatever height (elsewhere in an unstable column
    the same theta may occur several times):
        r_m = (pressure thickness of that air) / (g * thickness of the bin in theta)
        u_m, v_m = its mass-weighted mean wind
    so that r > 0 wherever there is air and the column's mass and momentum are conserved exactly.
    The winds are computed in each grid column and differenced on theta levels (_vorticity_on_theta).

    Lower boundary: the coldest theta in the column, thetalb, and the highest pressure of the column,
    plb (the surface pressure if a surface level was added with _add_surface_layer, else the lowest
    model level). As elsewhere the lowest level mbot is the first with thlev >= thetalb, and its
    bin runs from thetalb to thlevh[mbot+1]; it therefore includes the air below thlevh[mbot] when
    thetalb lies in the upper half of the bin below. The mass of air above thlevh[-1] is ptop/g.
    Levels with no air (below mbot, or above the top of the data) are NaN.

    Where the data end inside a bin (column maximum theta below thlevh[-1]), the density of that bin
    is that of the part covered by the data, taken to hold to the top of the bin; the mass this adds
    comes from the air above the model top, i.e. ptop is reduced so that the column mass is exact.

    theta, p, u, v : (time, model_level, lat, lon), either level order in p.
    '''
    ntime, nlev, nlat, nlon = theta.shape
    nth = len(thlev)
    thetalb = theta.min(axis=1).astype(np.float64)
    plb = p.max(axis=1).astype(np.float64)
    mbot = _get_lowest_theta_index(thlev,thetalb)
    if (mbot >= nth).any():
        raise ValueError('a column is warmer than all theta levels')
    dp, winds = _sorted_theta_bins(theta,p,{'u':u,'v':v},thlevh)

    # row b of the bins is level b-1 (row 0: below thlevh[0]). Move the air under level mbot into it.
    ptop = p.min(axis=1).astype(np.float64) + dp[:,-1]
    row = np.arange(nth+2)[None,:,None,None]
    under = row < mbot[:,None] + 1
    def to_levels(x):
        low = np.where(under,x,0.).sum(axis=1)
        x = np.where(under,0.,x)
        np.put_along_axis(x,mbot[:,None]+1,np.take_along_axis(x,mbot[:,None]+1,axis=1)+low[:,None],axis=1)
        return x[:,1:-1]
    dp = to_levels(dp)
    dth = np.broadcast_to(np.diff(thlevh)[None,:,None,None],dp.shape).copy()
    np.put_along_axis(dth,mbot[:,None],(thlevh[mbot+1]-thetalb)[:,None],axis=1)
    air = dp > 0.
    thmax = theta.max(axis=1).astype(np.float64)
    covered = np.where((thmax[:,None] > thlevh[None,:-1,None,None]) & (thmax[:,None] < thlevh[None,1:,None,None])
                       & air & (np.arange(nth)[None,:,None,None] > mbot[:,None]),
                       thmax[:,None]-thlevh[None,:-1,None,None],dth)
    with np.errstate(divide='ignore',invalid='ignore'):
        r = np.where(air,dp/(g*covered),np.nan)
        u_th = np.where(air,to_levels(winds['u'])/dp,np.nan)
        v_th = np.where(air,to_levels(winds['v'])/dp,np.nan)
    ptop = ptop - np.nansum(g*r*dth,axis=1) + dp.sum(axis=1)
    if (ptop <= 0).any():
        raise ValueError('not enough mass above the data to fill the top theta bin')
    zeta, uterm, vterm = _vorticity_on_theta(u_th,v_th,lats,lons,a=a,Omega=Omega)
    return {'thetalb':thetalb, 'plb':plb, 'ptop':ptop, 'mbot':mbot, 'r':r, 'u':u_th, 'v':v_th,
            'zeta':zeta, 'utermarr':uterm, 'vtermarr':vterm}

def _periodic_longitude_domain(lons):
    '''
    Spacing dlambda and period P = nlon*dlambda (radians) of equally spaced, periodic longitudes (degrees).

    P is the full circle (2*pi) for global data. A smaller P is allowed when the data are one sector of a
    flow that repeats around the circle, i.e. when 2*pi/P is an integer: derivatives in longitude then
    use the true spacing and wrap round the sector. (Area weights are unaffected: they are fractions of
    the full circle per column, so a periodic sector is weighted as if repeated round the circle.)
    The longitudes themselves must be correct -- dataset-specific readers are responsible for that.
    '''
    lons = np.deg2rad(np.asarray(lons,dtype=np.float64))
    dlon = np.diff(lons)
    if not np.allclose(dlon,dlon[0]):
        raise ValueError('longitudes must be equally spaced')
    dlon = abs(dlon[0])
    period = dlon*len(lons)
    nrep = 2*np.pi/period
    if not np.isclose(nrep,round(nrep)) or round(nrep) < 1:
        raise ValueError(f'longitudes span {np.rad2deg(period):g} degrees, which does not divide the circle')
    if round(nrep) == 1:
        period = 2*np.pi
    return dlon, period

def _vorticity_on_theta(u,v,lats,lons,a,Omega):
    '''
    Absolute vorticity on theta levels from winds on the (lat, lon) grid, NaN where there is no air:
    zeta = 2*Omega*mu - dU/dmu + (1/(1-mu^2)) dV/dlambda, with U,V = (u,v)*cos(lat)/a.

    Each derivative is, where both neighbours have air, the difference of the face values (averages
    of the two cells) across the cell; where only one neighbour does, the one-sided difference
    of the two cell values; where neither does, 0. At the poles U = 0. No wind is used where
    there is no air, and with the integrals' area weights (cell width in mu between the mid-points)
    interior faces cancel in area sums. All rows are computed.

    lats must run north to south and cover the sphere; lons must be equally spaced and the data
    periodic over nlon*dlambda, which may be the full circle or a sector of a zonally periodic flow
    (see _periodic_longitude_domain). dV/dlambda uses the true spacing of the coordinates.
    '''
    lats = np.asarray(lats,dtype=np.float64)
    if np.any(np.diff(lats) >= 0) or lats[-1] >= 0:
        raise ValueError('latitudes must run north to south and cover both hemispheres')
    dlon, _ = _periodic_longitude_domain(lons)
    coslat = np.cos(np.deg2rad(lats))
    mu = np.sin(np.deg2rad(lats))
    air = np.isfinite(u)
    U = np.where(air,u,0.)*(coslat/a)[None,None,:,None]
    V = np.where(air,v,0.)*(coslat/a)[None,None,:,None]

    # d/dmu. Add a row with U = 0 at each pole (always available); cell faces: mid-points in mu, poles.
    pad = lambda x,val: np.pad(x,((0,0),(0,0),(1,1),(0,0)),constant_values=val)
    Up, ap = pad(U,0.), pad(air,True)
    mup = np.concatenate([[1.],mu,[-1.]])
    face = np.concatenate([[1.],0.5*(mu[:-1]+mu[1:]),[-1.]])
    c = lambda x: x[None,None,:,None]
    Uf = 0.5*(Up[:,:,:-1]+Up[:,:,1:])           # faces 0..nlat
    Uf[:,:,0] = 0.; Uf[:,:,-1] = 0.
    with np.errstate(divide='ignore',invalid='ignore'):
        cen = np.diff(Uf,axis=2)/c(np.diff(face))
        north = (U-Up[:,:,:-2])/c(mu-mup[:-2])  # from the row to the north
        south = (Up[:,:,2:]-U)/c(mup[2:]-mu)
    an, as_ = ap[:,:,:-2], ap[:,:,2:]
    dUdmu = np.where(an & as_,cen,np.where(an,north,np.where(as_,south,0.)))

    # d/dlambda, periodic
    Vw, Ve = np.roll(V,1,axis=-1), np.roll(V,-1,axis=-1)
    aw, ae = np.roll(air,1,axis=-1), np.roll(air,-1,axis=-1)
    dVdl = np.where(aw & ae,(Ve-Vw)/(2*dlon),np.where(aw,(V-Vw)/dlon,np.where(ae,(Ve-V)/dlon,0.)))
    with np.errstate(divide='ignore',invalid='ignore'):
        vterm = np.where(c(coslat)>1e-8,dVdl/c(1-mu**2),0.)  # a row at a pole has no dV/dlambda

    nan = lambda x: np.where(air,x,np.nan)
    return nan(2*Omega*c(mu)-dUdmu+vterm), nan(-dUdmu), nan(vterm)

def _sorted_theta_bins(theta,p,variables,edges):
    """
    Pressure thickness of the air in each theta bin of each column, and the integral over it (dp) of
    each field, via the native kernel (isentropic_sorted.cpp).

    theta, p and each field : (time, model_level, lat, lon); edges : (nbin+1,) increasing.
    Returns dp : (time, nbin+2, lat, lon), {name: same shape}; row 0 is the air colder than edges[0],
    row b the bin edges[b-1]..edges[b], and the last row the air warmer than edges[-1].
    """
    lib = _native.load()
    if lib is None or not hasattr(lib,'enm_sorted_theta_bins'):
        raise RuntimeError("enm._native's enm_sorted_theta_bins is not built; rebuild via setup.py.")
    d64 = lambda x: np.ascontiguousarray(x,dtype=np.float64)
    f64p = ctypes.POINTER(ctypes.c_double)
    ptr = lambda x: x.ctypes.data_as(f64p)
    ntime, nlev, nlat, nlon = theta.shape
    ncols, nrow, nv = nlat*nlon, len(edges)+1, len(variables)
    edges = d64(edges)
    dp = np.empty((ntime,nrow,nlat,nlon))
    out = {name: np.empty_like(dp) for name in variables}
    for t in range(ntime):
        th_t, p_t = d64(theta[t]), d64(p[t])
        f_t = d64(np.stack([variables[name][t] for name in variables]))
        dp_t, f_out = np.empty((nrow,ncols)), np.empty((nv,nrow,ncols))
        lib.enm_sorted_theta_bins(ptr(th_t),ptr(p_t),ptr(f_t),nlev,ncols,nv,ptr(edges),
                                  len(edges)-1,ptr(dp_t),ptr(f_out))
        dp[t] = dp_t.reshape(nrow,nlat,nlon)
        for i,name in enumerate(variables):
            out[name][t] = f_out[i].reshape(nrow,nlat,nlon)
    return dp, out

########################################################################
# Functions for interpolation onto theta levels
#
# Requires the compiled native backend (``enm._native``) -- a single
# OpenMP-parallel merge-based pass per column, shared across all variables.
# There is no NumPy fallback; see isentropic_interp.cpp for the kernel.
#

def _interpolate_stable(th, variables, thlev, fill_value=np.nan):
    """
    Interpolate to theta levels in columns that may be statically unstable (theta not monotonic
    with height), e.g. an inversion of any depth near the surface.

    The native kernel (enm._native) brackets each target theta level by scanning from the surface
    upward and taking the LAST level with theta below the target -- equivalent to the IDL's
    `where(theta lt thm)` taking the first hit scanning down from the top -- so it does not require
    the column to be monotonic (see isentropic_interp.cpp). No pre-processing of theta is needed here;
    this wrapper only adds the lower-boundary masking below, which the interpolation kernel itself
    doesn't know about (theta below the column's own lowest-level value is a valid bracket, but theta
    below the *lower-boundary* value, th_bot, is outside the isentropic domain -- see mbot in
    apply_isentropic_interpolation).

    th : (time, model_level, lat, lon), level 0 = top, last level = lowest.
    """
    th_bot = th[:,-1]
    out = _interpolate_to_theta_levels(th,variables,thlev,fill_value=fill_value)
    below = np.asarray(thlev)[None,:,None,None] < th_bot[:,None]
    for name in out:
        out[name][np.broadcast_to(below,out[name].shape)] = fill_value
    return out

def _interpolate_to_theta_levels(th, variables, thlev, fill_value=np.nan):
    """
    Linearly interpolate variables from model levels onto target theta
    levels, via the native kernel (enm._native.enm_interp_theta_levels).

    Parameters
    ----------
    th : ndarray, shape (ntime, nlev, nlat, nlon)
        Potential temperature on model levels. Columns need not be
        monotonic -- see isentropic_interp.cpp.
    variables : dict[str, ndarray]
        Other fields to interpolate, each with the same shape as `th`.
        `th` itself is included in the output automatically.
    thlev : ndarray, shape (ntarget,)
        Target theta levels (K), monotonically increasing.
    fill_value : float, default NaN
        Value used where a target level falls outside a column's theta
        range (i.e. would require extrapolation).

    Returns
    -------
    dict[str, ndarray]
        Each field (plus 'th') interpolated onto shape
        (ntime, ntarget, nlat, nlon), float32.
    """
    ntime, nlev, nlat, nlon = th.shape
    ncols = nlat * nlon
    ntarget = thlev.shape[0]

    thlev = np.ascontiguousarray(thlev, dtype=np.float32)
    names = ["th"] + list(variables.keys())
    all_fields = [th] + [variables[name] for name in variables]

    out = {name: np.empty((ntime, ntarget, nlat, nlon), dtype=np.float32)
           for name in names}

    native_lib = _native.load()
    if native_lib is None:
        raise RuntimeError(
            "enm._native extension (libenm_native.so) is not built; the isentropic interpolation "
            "requires it (no NumPy fallback). Rebuild via setup.py (needs g++/OpenMP)."
        )

    for t in range(ntime):
        th_t = np.ascontiguousarray(th[t].reshape(nlev, ncols), dtype=np.float32)

        # Level-index direction is a global modeling convention (e.g. model
        # level 0 = top of atmosphere vs. = surface), so one check per
        # timestep is enough -- no need to check column by column.
        increasing = th_t[0].mean() < th_t[-1].mean()
        order = slice(None) if increasing else slice(None, None, -1)
        th_sorted = np.ascontiguousarray(th_t[order])

        fields_sorted = np.ascontiguousarray(
            np.stack([np.ascontiguousarray(f[t].reshape(nlev, ncols))[order]
                      for f in all_fields])
        )  # (nvars, nlev, ncols)

        result = _interp_native(
            native_lib, th_sorted, fields_sorted, thlev, fill_value
        )

        for i, name in enumerate(names):
            out[name][t] = result[i].reshape(ntarget, nlat, nlon)

    return out

def _interp_native(lib, th_sorted, fields_sorted, thlev, fill_value):
    """
    Linearly interpolate using the native kernel.

    ctypes hands the C++ side a raw pointer with no dtype attached -- if
    the arrays weren't already contiguous float32 (float64 is numpy's
    default dtype!), the C++ side would silently reinterpret those bytes
    as float32 and produce garbage, with no error at all. So this
    defensively (re)converts every array here, rather than trusting the
    caller to have done it.
    """
    th_sorted = np.ascontiguousarray(th_sorted, dtype=np.float32)
    fields_sorted = np.ascontiguousarray(fields_sorted, dtype=np.float32)
    thlev = np.ascontiguousarray(thlev, dtype=np.float32)

    nlev, ncols = th_sorted.shape
    nvars = fields_sorted.shape[0]
    ntarget = thlev.shape[0]

    out = np.empty((nvars, ntarget, ncols), dtype=np.float32)
    f32p = ctypes.POINTER(ctypes.c_float)

    lib.enm_interp_theta_levels(
        th_sorted.ctypes.data_as(f32p),
        fields_sorted.ctypes.data_as(f32p),
        ctypes.c_long(nlev),
        ctypes.c_long(ncols),
        ctypes.c_long(nvars),
        thlev.ctypes.data_as(f32p),
        ctypes.c_long(ntarget),
        out.ctypes.data_as(f32p),
        ctypes.c_float(fill_value),
    )
    return out

########################################################################
# Functions for modifying derived variables (isentropic vorticity, PV and density)
#
# IDL logic (applied per column, global data only, where mbot+1 < mmed):
#   1. for theta levels mbot..mmed cap |zeta - f| at 2*Omega 
#   2. search upward from mbot for the first local minimum of (Lait) PV, level minel
#   3. if minel > mbot (PV decreasing away from the boundary), overwrite density on mbot..minel+mband with 
#      a constant that conserves column mass, and recompute PV = zeta/(lait2pv*r)

def _cap_relative_vorticity(zeta,mbot,mmed,fcor,fthres):
    '''Cap relative vorticity |zeta - fcor| at fthres on theta levels mbot..mmed (inclusive).
    zeta : (time, theta, lat, lon);  mbot, mmed : broadcastable to (time, lat, lon);
    fcor : Coriolis parameter 2*Omega*sin(lat), broadcastable to zeta; fthres : cap (IDL: 2*Omega).
    Only pass columns that are in the modification region (see _get_polar_columns).'''
    nth = zeta.shape[1]
    k = np.arange(nth)[None,:,None,None]
    region = (k >= mbot[:,None]) & (k <= mmed[:,None])
    rel = zeta - fcor
    with np.errstate(invalid='ignore'):
        cap = region & (np.abs(rel) > fthres)
    return np.where(cap,fcor + fthres*np.sign(rel),zeta).astype(zeta.dtype,copy=False)

def _first_minimum_index(q,mbot):
    '''Index of the first local minimum of q searching upward (increasing theta index) from mbot.
    IDL: minel=m-1 where m is the first level >= mbot+1 with q(m) > q(m-1) (a NaN also stops the search).
    If q never rises, the top level is returned. Equals mbot when q(mbot+1) > q(mbot).'''
    nth = q.shape[1]
    with np.errstate(invalid='ignore'):
        rise = ~(q[:,1:] <= q[:,:-1])          # rise[:, i] refers to level m = i+1
    m = np.arange(1,nth)[None,:,None,None]
    rise &= m >= (mbot[:,None] + 1)
    has_rise = rise.any(axis=1)
    first = np.argmax(rise,axis=1) + 1
    return np.where(has_rise,first - 1,nth - 1)

def _get_polar_columns(mbot,mmed,lats,nlat_active=None,global_data=None):
    '''Columns in which the IDL applies the polar lower-troposphere modification: global data only, and 
    mbot+1 < mmed. lats must be the latitudes of the rows of mbot. nlat_active restricts to the first rows.'''
    if global_data is None:
        global_data = bool(np.min(lats) < 0)
    cols = (mbot + 1 < mmed[:,None,None]) & global_data
    if nlat_active is not None:
        cols &= (np.arange(len(lats)) < nlat_active)[None,:,None]
    return cols

def _modify_r_q(zeta,r,lait2pv,thlevh,thetalb,plb,ptop,mbot,mmed,lats,
                Omega=7.292e-5,g=9.80665,mband=2,nlat_active=None,global_data=None):
    """
    Modify vorticity and isentropic density in the polar lower troposphere, and compute PV.
    
    In columns where the IDL modifies the state (see above), vorticity is capped and density is made
    constant (mass-conserving) from the lower boundary up to mband levels above the first PV minimum.
    Everywhere, q = zeta/(lait2pv*r) (modified/Lait PV, SI units).
    
    Parameters
    ----------
    zeta, r : (time, theta, lat, lon); NaN below the lower boundary. 
    lait2pv : (theta,) ; thlevh : (theta+1,) ; 
    thetalb, plb, ptop, mbot : (time, lat, lon) ; mmed : (time,) ; lats : (lat,) latitudes of the rows
    
    Returns
    -------
    zeta, r, q : modified fields, and `modified` : (time, lat, lon) bool, columns where density was changed.
    """
    zeta = np.array(zeta,copy=True)
    r = np.array(r,copy=True)
    lait = np.asarray(lait2pv)[None,:,None,None]
    fthres = 2.0*Omega
    active = _get_polar_columns(mbot,mmed,lats,nlat_active=nlat_active,global_data=global_data)
    modified = np.zeros(active.shape,dtype=bool)
    
    t_i, j_i, i_i = np.nonzero(active)
    if t_i.size > 0:
        # Gather the active columns into pseudo-4D arrays (1, theta, ncol, 1) and reuse the 4-D routines
        z = zeta[t_i,:,j_i,i_i].T[None,:,:,None]
        rr = r[t_i,:,j_i,i_i].T[None,:,:,None]
        col = lambda x: x[t_i,j_i,i_i][None,:,None]
        mb = col(mbot)
        fcor = (2.0*Omega*np.sin(np.deg2rad(lats)))[j_i][None,None,:,None]
        z = _cap_relative_vorticity(z,mb,mmed[t_i][None,:,None],fcor,fthres)
        with np.errstate(divide='ignore',invalid='ignore'):
            qc = z/(lait*rr)
        minel = _first_minimum_index(qc,mb)
        mod = minel > mb
        rr = _set_bottom_density(rr,mb,minel+mband,thlevh,col(thetalb),col(plb),col(ptop),mod,g=g)
        zeta[t_i,:,j_i,i_i] = z[0,:,:,0].T
        r[t_i,:,j_i,i_i] = rr[0,:,:,0].T
        modified[t_i,j_i,i_i] = mod[0,:,0]
    
    with np.errstate(divide='ignore',invalid='ignore'):
        q = zeta/(lait*r)
    return zeta, r, q, modified