# isentropic_integrals_idl.py

'''
Mass and circulation integrals within PV contours on isentropic levels, translated from
backwa_pvinv_nbs.pro lines 2409-3083 (the "bs_" output file section). This is the direct input
to the background-state (PV inverter) calculation.

Only translates what's needed to reproduce: the coordinate grids (latitude, PV levels, isentropic
levels), the boundary fields (pzon, pvmaxth) and bsmass/bscirc -- not the full diagnostic dump IDL
also writes there (bsarea, psarea/psmass/pscirc, wave-activity/energetics arrays, vortex moments,
etc.), though psarea/psmass/pscirc and the total mass/circulation checks are kept as intermediate
values since bsmass/bscirc depend on them.

Simplification vs the IDL: `pzon` here is always the plain zonal mean of ptop (IDL's "else" branch,
lines 2655-2662). The IDL's alternative -- re-centering the zonal average on a displaced winter
stratospheric polar vortex by rotating coordinates (lines 2479-2654) -- is not implemented.

lnhonly (NH-only restriction, IDL: backwa_pvinv_nbs.pro line 711) is hardcoded to 1 throughout the
legacy pipeline -- every reference file this is validated against was produced that way -- so it
defaults to True here too (see get_bgs_input's `lnhonly` parameter). This controls nlatwa/nlatend
(IDL lines 1239-1258: nlatwa=nlatnh, nlatend=nlatnh+20, "omitting SH extratropics" for speed) and
gates the circulation-exceeds-hemispheric-value correction (IDL lines 2787-2823: whenever the wider
nlatend domain's low-PV contours end up holding more circulation/mass than the single-hemisphere
total pscirc/psmass they're later compared against, clamp them down to the value just outside the
inflated region). Only the "surface does not intersect ground" branch of that correction (lines
2792-2823) is translated -- the other branch (lines 2824-2842) is dead code in the IDL itself (every
statement in it is commented out), and the "zero relative vorticity" sub-branch (lines 2809-2823) is
unreachable because thm never exceeds thtop by construction. The near-pole PV-spike correction
(lines 2857-2923), which is NOT lnhonly-gated, is translated in full regardless of lnhonly, with
one deliberate fix: the circulation the chopped spike retains is computed from Ertel PV
(pvlev*lait2pv) rather than Lait PV, so outputs differ from the legacy IDL files above thref.
'''

import numpy as np
import xarray as xr

from ..interpolation.isentropic_interpolation import _get_half_levels
from .. import physical_params as _physical_params

from ..integrals._constants import (P00, PVU, RADEA, OMEGA, EMUCUT, AREACUT, AREACHOP,
                                    EMUCHOP, PVTROP, _get_box_area)


def get_bgs_input(ds_der, thref=380., nlat_wa=None, exp_type=None, lnhonly=True, qsmall_fill='max',
                  physical_params=None):
    '''
    Build the background-state input dataset from apply_isentropic_interpolation's output
    (ds_der), matching the "bs_" file IDL writes (backwa_pvinv_nbs.pro lines 3010-3054).

    Parameters
    ----------
    ds_der : Dataset with r, zeta, q (time,thlev,latitude,longitude), ptop, thetalb
             (time,latitude,longitude), lait2pv (thlev), mmed (time) -- apply_isentropic_
             interpolation's own output.
    thref : reference theta for the Lait PV scaling (must match what produced ds_der's lait2pv).
    nlat_wa : number of latitude rows (from the north) to include in the polar-cap-shell integrals
              (IDL: nlatwa). None = IDL's own default for `lnhonly` (nlat//2 if lnhonly else all
              rows).
    lnhonly : NH-only restriction (IDL: lnhonly, backwa_pvinv_nbs.pro line 711). Hardcoded to 1
              there -- True is what actually produced every legacy reference file this is
              validated against. See the module docstring for what this changes.
    qsmall_fill : how the integrals for PV levels <= the minimum PV on a theta level are filled.
                  'max' (archived backwa_pvinv_nbs.pro): the larger of the whole-shell integral and
                  the integral just above qmin. 'shell' (backwa_pvinv_ERAI.pro, which produced the
                  legacy step2_integrals bs_diout files): always the whole-shell integral.
    physical_params : dictionary of physical constants (see enm.physical_params). If None, the one
                      stored in ds_der.attrs by apply_isentropic_interpolation is used, or else the
                      defaults; if given, it must agree with ds_der's. Uses a (totmassst) and Omega
                      (spike chop); stored in the output's attrs for atmosphere_bgs.DataLoader.

    Returns
    -------
    xr.Dataset with:
        bsmass, bscirc : (time, pvlev, thlev) -- mass/circulation enclosed by each PV contour,
            on each isentropic level.
        pvmaxth : (time, thlev) -- maximum PV on each isentropic level (IDL: qmaxth).
        pzon : (time, latitude) -- zonally-averaged pressure on the top isentropic boundary.
        lait2pv : (thlev,) -- Ertel-to-Lait PV scaling factor.
    thlev/pvlev/latitude are coordinates; thlev runs top -> bottom (IDL reverses it before
    writing, "for compatibility with the PV inverter" -- lines 2997-3009).
    '''
    params = _physical_params.resolve(physical_params, ds_der.attrs, name='ds_der')

    lats = ds_der.latitude.values
    lons = ds_der.longitude.values
    thlev = ds_der.thlev.values
    thlevh = _get_half_levels(thlev)
    nlat = len(lats)
    nth = len(thlev)
    ntime = ds_der.sizes['time']

    # IDL lines 1239-1264: the nlatwa/nlatend restriction under lnhonly only applies to global
    # data (mu(nlat-1)<0, i.e. the grid's southernmost row is in the southern hemisphere) -- for
    # hemispheric-only data (e.g. an idealized NH-only life-cycle grid, all latitudes >= 0) IDL's
    # "else" branch (lines 1259-1264) leaves nlatwa=nlat, nlatend=nlat-1 regardless of lnhonly.
    is_global = np.sin(np.deg2rad(lats[-1])) < 0.
    
    if lnhonly and is_global:
        nlatnh = nlat // 2
        nlatwa = nlatnh if nlat_wa is None else nlat_wa
        # "Fix to speed up calculation by omitting SH extratropics" (IDL line 1255).
        nlatend = nlatwa + 20
    else:
        nlatwa = nlat if nlat_wa is None else nlat_wa
        # The row the PV-contour loop (but not the polar-cap-shell integrals, which use nlatwa)
        # is restricted to. This is also exactly the row apply_isentropic_interpolation never
        # computes zeta/q for (NaN there), so excluding it here is consistent with that
        # convention, not an extra restriction.
        nlatend = nlat - 1

    pvlev = _get_PV_levels(thlev=thlev,exp_type=exp_type)
    pvlev = pvlev / PVU  # SI units, matching q (IDL: trlevst=trlevst/pvu)
    npv = len(pvlev)

    r_all = ds_der['r'].values
    zeta_all = ds_der['zeta'].values
    q_all = ds_der['q'].values
    ptop_all = ds_der['ptop'].values
    thetalb_all = ds_der['thetalb'].values
    lait2pv = ds_der['lait2pv'].values
    mmed_all = ds_der['mmed'].values

    # Zonal average pressure on the top boundary (IDL: pzon, "else" branch, lines 2594/2661-2662
    # -- see the module docstring for the vortex-recentering simplification this skips).
    pzon = np.nanmean(ptop_all[:, :nlatwa, :], axis=-1)  # (time, nlatwa)

    bsmass_t = np.zeros((ntime, npv, nth))
    bscirc_t = np.zeros((ntime, npv, nth))
    qmaxth_t = np.zeros((ntime, nth))
    totmassst = np.zeros(ntime)
    tottracst = np.zeros(ntime)

    for t in range(ntime):
        (bsmass_t[t], bscirc_t[t], qmaxth_t[t],
         totmassst[t], tottracst[t]) = _integrals_single_time(
            r_all[t], zeta_all[t], q_all[t], thetalb_all[t], thlev, thlevh,
            lats, int(mmed_all[t]), pvlev, lait2pv, nlatwa, nlatend, thref, lnhonly,
            qsmall_fill=qsmall_fill, a=params['a'], Omega=params['Omega'],
        )

    # Reverse theta ordering (top -> bottom), matching the IDL's own output convention
    # (backwa_pvinv_nbs.pro lines 3000-3009: qmaxth, lait2pv, bsmass, bscirc all reversed).
    ds_bgs_input = xr.Dataset(
        data_vars={
            'bsmass' : (('time', 'pvlev', 'thlev'), bsmass_t[:, :, ::-1]),
            'bscirc' : (('time', 'pvlev', 'thlev'), bscirc_t[:, :, ::-1]),
            'pvmaxth' : (('time', 'thlev'), qmaxth_t[:, ::-1]),
            'pzon' : (('time', 'latitude'), pzon),
            'lait2pv' : (('thlev',), lait2pv[::-1]),
            'totmassst' : (('time',), totmassst),  # bonus: total atmospheric mass (sanity check)
            'tottracst' : (('time',), tottracst),  # bonus: total circulation (sanity check)
        },
        coords={
            'time' : ds_der.time.values,
            'thlev' : thlev[::-1],
            'pvlev' : pvlev,
            'latitude' : lats[:nlatwa],
        },
        attrs=_physical_params.to_attrs(params),
    )
    return ds_bgs_input


def _integrals_single_time(r, zeta, q, thetalb, thlev, thlevh, lats, mmed, pvlev, lait2pv,
                            nlatwa, nlatend, thref, lnhonly, qsmall_fill='max',
                            a=RADEA, Omega=OMEGA):
    '''
    Translate backwa_pvinv_nbs.pro lines 2696-2954 for a single timestep.

    r, zeta, q : (thlev, lat, lon); thetalb : (lat, lon). zeta, q are the *modified* fields
    (IDL: zetamod, qmod -- i.e. apply_isentropic_interpolation's own 'zeta'/'q', not 'zeta_unmod').
    thlev, thlevh : theta full/half levels, top -> surface (level 0 = top). lats : latitude rows,
    north -> south, degrees. mmed : index of the first theta level above the midlatitude reference
    theta (see _get_mmed in isentropic_interpolation.py). pvlev : PV contour levels, SI units.
    lait2pv : (thlev,) Ertel-to-Lait PV scaling factor, same ordering as thlev (q = zeta/(lait2pv*r),
    so pvlev and q are Lait PV, while bscirc is a plain integral of zeta).
    nlatwa, nlatend : row counts from the north for the polar-cap-shell integrals and the
    PV-contour integrals respectively (IDL keeps these as two different restrictions).
    lnhonly : gates the circulation-exceeds-hemispheric-value correction (IDL lines 2787-2823).
    qsmall_fill : 'max' or 'shell', see get_bgs_input.

    Returns bsmass, bscirc : (npv, nth); qmaxth : (nth,); totmassst, tottracst : scalars.
    '''
    nth = len(thlev)
    nlat, nlon = thetalb.shape
    npv = len(pvlev)

    box = _get_box_area(lats, nlon)  # (nlat,), normalised so sum over the whole sphere = 1
    lbox = np.broadcast_to(box[:, None], (nlat, nlon))

    thtop = thlevh[-1]

    # --- polar-cap-shell integrals (IDL lines 2696-2750) ---
    # The "edge" (fractional-layer) branch is dead in the IDL as written: thmmh and thmph are
    # both set equal to thm there (lines 2705-2706, overriding the commented-out thlevh(m)/
    # thlevh(m+1) that would have made them distinct), so the edge condition
    # thetalb>=thmmh and thetalb<thmph can never hold. Only the "interior" branch is reproduced.
    psarea = np.zeros(nth)
    psmass = np.zeros(nth)
    pscirc = np.zeros(nth)
    thb_wa = thetalb[:nlatwa, :]
    lb_wa = lbox[:nlatwa, :]
    thsmax = np.nanmax(thb_wa)
    thsmin = np.nanmin(thb_wa)
    for m in range(nth):
        interior = thb_wa < thlev[m]
        psarea[m] = lb_wa[interior].sum()
        psmass[m] = np.nansum((r[m, :nlatwa, :] * lb_wa)[interior])
        pscirc[m] = np.nansum((zeta[m, :nlatwa, :] * lb_wa)[interior])
        if psarea[m] < AREACUT * 0.1:
            psarea[m] = psmass[m] = pscirc[m] = 0.0
            thsmin = thlev[m] + 0.1

    # chopths: zonal-mean thetalb on the first row (from the north) with mu < emuchop (IDL:
    # jpick, lines ~2285-2289, using emuchop rather than mumod).
    mu_rows = np.sin(np.deg2rad(lats))
    chop_rows = np.where(mu_rows < EMUCHOP)[0]
    chopths = np.nanmean(thetalb[chop_rows[0], :]) if chop_rows.size > 0 else np.inf

    # --- PV-contour integrals (IDL lines 2757-2954), looping top to bottom ---
    qmaxth = np.zeros(nth)
    bsarea = np.zeros((npv, nth))
    bsmass = np.zeros((npv, nth))
    bscirc = np.zeros((npv, nth))

    lmass_all = r[:, :nlatend, :]
    lcirc_all = zeta[:, :nlatend, :]
    q_all = q[:, :nlatend, :]
    lb_end = lbox[:nlatend, :]

    totmassst = 0.0
    tottracst = 0.0

    for m in range(nth - 1, -1, -1):
        thm = thlev[m]
        dth = thlevh[m + 1] - thlevh[m]
        if thm >= thsmin:
            qreg = q[m, :nlatwa, :]
            qmaxth[m] = np.nanmax(qreg)
            qmin = np.nanmin(qreg)

            qsmall_idx = np.where(pvlev <= qmin)[0]
            # IDL quirk, reproduced exactly: where() finding nothing returns a scalar -1, and
            # n_elements(-1)=1 -- so nsmall is 1 (not 0) when no PV level is <= qmin, even though
            # qsmall itself gets reset to the scalar index 0 right after (lines 2764-2768).
            nsmall = qsmall_idx.size if qsmall_idx.size > 0 else 1
            nsmall = min(nsmall, npv - 1)  # guard against the (unlikely) qmin >= all pvlev case

            klast = 0
            for k in range(nsmall, npv):
                mpv = pvlev[k]
                highq = q_all[m] > mpv
                if highq.any():
                    bsarea[k, m] = lb_end[highq].sum()
                    bsmass[k, m] = np.nansum((lmass_all[m] * lb_end)[highq])
                    bscirc[k, m] = np.nansum((lcirc_all[m] * lb_end)[highq])
                    klast = k

            # Circulation-exceeds-hemispheric-value correction (IDL lines 2787-2823). Triggers
            # when nlatend > nlatwa (lnhonly=1): the wider nlatend domain used for bscirc can
            # pick up more circulation at low PV thresholds (which include ~all of that domain)
            # than the single-hemisphere pscirc(m) it's compared against below. When that
            # happens, clamp the offending entries down to the value just outside the inflated
            # region (IDL's "zero PV and absolute vorticity modification", lines 2805-2808 --
            # the only reachable branch; see the module docstring for why the others are dead).
            if lnhonly:
                circmax = bscirc[:, m].max()
                if circmax > pscirc[m]:
                    highc = np.where(bscirc[:, m] > pscirc[m])[0]
                    topc = highc[-1] + 1
                    if thm >= thsmax:
                        bsarea[highc, m] = bsarea[topc, m]
                        bsmass[highc, m] = bsmass[topc, m]
                        bscirc[highc, m] = bscirc[topc, m]

            # Fill the smallest-PV-value entries with the whole-shell integral, or the integral
            # just above qmin if that's larger (IDL lines 2851-2853).
            # backwa_pvinv_ERAI.pro uses the whole-shell integral unconditionally ('shell').
            qsmall_sel = qsmall_idx if qsmall_idx.size > 0 else np.array([0])
            if qsmall_fill == 'shell':
                bsarea[qsmall_sel, m] = psarea[m]
                bsmass[qsmall_sel, m] = psmass[m]
                bscirc[qsmall_sel, m] = pscirc[m]
            else:
                bsarea[qsmall_sel, m] = max(psarea[m], bsarea[nsmall, m])
                bsmass[qsmall_sel, m] = max(psmass[m], bsmass[nsmall, m])
                bscirc[qsmall_sel, m] = max(pscirc[m], bscirc[nsmall, m])

            # Chop off a PV spike too close to the pole (IDL lines 2857-2923).
            if klast > 1:
                acut = AREACUT
                bsran = bsarea[:klast + 1, m]
                if m <= mmed:
                    if thm <= chopths:
                        acut = psarea[m] * 0.5
                    ktest = np.where((bsran > 0.) &
                                     ((bsran < acut) | (pvlev[:klast + 1] >= PVTROP)))[0]
                else:
                    if thm > thref + 20:
                        acut = 0.3 * AREACUT
                    ktest = np.where((bsran > 0.) & (bsran < acut))[0]

                if ktest.size > 1:
                    kover = ktest[1:]
                    kcut = kover[0]
                    qmaxth[m] = 0.9 * pvlev[kcut] + 0.1 * pvlev[kcut - 1]
                    # Circulation of the spike if its PV were pvlev[kcut]. pvlev is Lait PV but
                    # bscirc integrates zeta, so convert to Ertel PV with lait2pv. Deliberate
                    # deviation from the IDL (circcut = trlevst(kcut)*bsmass(kcut,m)), which omits
                    # this factor: above thref that removes almost all of the spike's circulation
                    # while keeping its mass, so the innermost remaining bin has mean PV below its
                    # own bounding contour.
                    circcut = pvlev[kcut] * lait2pv[m] * bsmass[kcut, m]
                    chcirc = bscirc[kcut, m] - circcut
                    bscirc[:kcut, m] -= chcirc
                    mue = 1.0 - 2.0 * bsarea[kcut, m]
                    with np.errstate(invalid='ignore'):
                        muehat = np.sqrt(chcirc * 2.0 / Omega + mue * mue)
                    if not np.isfinite(muehat) or muehat > 1.0:
                        muehat = 1.0
                    darea = -0.5 * (muehat - mue)
                    bsarea[:kcut, m] += darea
                    bsarea[0, m] = psarea[m]
                    bscirc[0, m] = pscirc[m]
                    bsarea[kover, m] = 0.0
                    bsmass[kover, m] = 0.0
                    bscirc[kover, m] = 0.0

            # IDL's "if thm lt -1" zonal-wind-at-ground-intersection adjustment (lines 2930-2947)
            # is explicitly dead code there ("this modification is not being used!") -- skipped.

        # Total mass/circulation in isentropic layers (IDL lines 2950-2954) -- accumulated
        # unconditionally each pass, same as the IDL (psmass/pscirc are 0 where thm < thsmin).
        totmassst += psmass[m] * 4.0 * np.pi * a * a * dth
        tottracst += pscirc[m] * 4.0 * np.pi * a * a * dth

    return bsmass, bscirc, qmaxth, totmassst, tottracst


def _get_PV_levels(thlev=None,exp_type=None):
    '''Routine for getting PV levels relevant to the specified experiment. Mass and circulation
        integrals will be computed within each corresponding PV contour'''
    if exp_type == 'IGCM':
        pvlev = _get_igcm_PV_levels()    
    elif exp_type == 'ERA5':
        pvlev = _get_era5_PV_levels(thlev)
    else:
        pvlev = _get_era5_PV_levels(thlev)
    return pvlev

def _get_era5_PV_levels(thlev,thref=380.,nlev_st = 56,nlev_tpp = 13,nlev_trop = 5):

    # Define evenly spaced PV levels in the stratosphere
    pvlev_st = 5.0 + 1.0 * np.arange(nlev_st, dtype=float)

    # Define logarithmically spaces PV levels in the tropopause
    lnqmin = -1.0
    lnqmax = np.log(pvlev_st[0])
    dlnq = (lnqmax - lnqmin) / float(nlev_tpp)
    lnq = lnqmin + dlnq * np.arange(nlev_tpp, dtype=float)
    pvlev_tpp = np.exp(lnq)

    # Define evely spaced PV levels in the troposphere
    pvlev_trop = (pvlev_tpp[0] / float(nlev_trop)) * np.arange(nlev_trop, dtype=float)

    # Concatenate PV-level arrays
    pvlev = np.concatenate([pvlev_trop, pvlev_tpp, pvlev_st])

    # Define lait-to-pv scaling
    lait2pv = np.ones(len(thlev))
    i_overwrite = np.where(thlev >= thref)
    lait2pv[i_overwrite] = (thlev[i_overwrite] / thref) ** 4.5

    return pvlev

def _get_igcm_PV_levels(nlev_strat=32, nlev_tpp=25, nlev_trop=10):
    '''
    PV levels for IGCM runs (IDL: backwa_pvinv_nbs.pro lines 1155-1166, the ldiscret=2
    case of the "else" branch -- the branch active for IGCM since expstem isn't 'th' or
    'di' there, and ldiscret=2 is what's set globally at line 712).
    '''
    # Evenly spaced PV levels through the stratosphere.
    pvlev_strat = 4.5 + 0.5 * np.arange(nlev_strat, dtype=float)

    # Log-spaced PV levels bridging the tropopause, from just above zero up to the
    # stratosphere's lowest level. (IDL's findgen(nlev_tpp-1) makes this one shorter
    # than nlev_tpp, despite the name -- kept as-is here.)
    lnq_min = -1.0
    lnq_max = np.log(pvlev_strat[0])
    dlnq = (lnq_max - lnq_min) / float(nlev_tpp - 1)
    pvlev_tpp = np.exp(lnq_min + dlnq * np.arange(nlev_tpp - 1, dtype=float))

    # Evenly spaced PV levels through the troposphere, from 0 up to (not including)
    # the tropopause's lowest level.
    pvlev_trop = (pvlev_tpp[0] / float(nlev_trop)) * np.arange(nlev_trop, dtype=float)

    return np.concatenate([pvlev_trop, pvlev_tpp, pvlev_strat])


