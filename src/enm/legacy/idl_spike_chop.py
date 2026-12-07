# idl_spike_chop.py

'''
Legacy full-sphere integrals: fixed PV levels and the IDL's near-pole PV-spike chop.

This is the full-sphere version of isentropic_integrals_idl (the translation of
backwa_pvinv_nbs.pro's "bs_" section), used as the "old implementation" baseline. It shares the
integrator and output code of the default integrals (enm.integrals.isentropic_integrals), but:

  * The PV levels are the IDL's (_get_PV_levels), mirrored to negative values (0 appears once):
    the same levels on every isentropic level.
  * Instead of the cut at q_c(theta), the IDL's spike chop (IDL lines 2857-2923,
    _chop_polar_spike) is applied to the positive-PV contours around the north pole and, mirrored,
    to the negative-PV contours around the south pole. On levels up to the polar lower
    troposphere (mmed, from mumod) every contour of at least PVTROP = 0.75 PVU is part of the
    spike; elsewhere contours whose area is below a theta-dependent threshold are. The cut is one
    PV level beyond the first spike contour.

Unlike isentropic_integrals_idl, every integral covers the whole sphere: there is no NH-only
restriction, no clamping against a hemispheric total and no thsmin cut-off, and the lowest PV
entry is the whole finite-PV layer.
'''

import numpy as np

from ..interpolation.isentropic_interpolation import _get_mmed
from ..integrals._constants import PVU, OMEGA, AREACUT, EMUCHOP, PVTROP, _get_box_area_any_order
from ..integrals.isentropic_integrals import (
    OUTPUT_ATTRS, _read_inputs, _empty_output, _store_and_check, _to_dataset,
    _integrals_single_time, _set_bottom_entry_whole_layer, _mirror_south, _cut_at_contour)
from .isentropic_integrals_idl import _get_PV_levels


LEGACY_OUTPUT_ATTRS = dict(OUTPUT_ATTRS)
LEGACY_OUTPUT_ATTRS.update({
    'pvmaxth' : {'units': OUTPUT_ATTRS['pvmaxth']['units'],
                 'long_name': 'maximum Lait-modified PV on the isentropic level (PV at the cut '
                              'where a north-pole spike was chopped)'},
    'pvminth' : {'units': OUTPUT_ATTRS['pvminth']['units'],
                 'long_name': 'minimum Lait-modified PV on the isentropic level (PV at the cut '
                              'where a south-pole spike was chopped)'},
    'mmed_nh' : {'units': '1', 'long_name': 'index of the first theta level above medianths_nh'},
    'mmed_sh' : {'units': '1', 'long_name': 'index of the first theta level above medianths_sh'},
    'medianths_nh' : {'units': 'K',
                      'long_name': 'top of the NH polar lower troposphere (zonal-mean lower-'
                                   'boundary theta on the first row with sin(lat) < mumod)'},
    'medianths_sh' : {'units': 'K',
                      'long_name': 'top of the SH polar lower troposphere (zonal-mean lower-'
                                   'boundary theta on the first row with -sin(lat) < mumod)'},
})
for _hem, _pole in (('nh', 'north'), ('sh', 'south')):
    LEGACY_OUTPUT_ATTRS[f'spike_chopped_{_hem}'] = {
        'long_name': f'whether the {_pole}-pole PV spike was chopped on this level'}


def get_symmetric_PV_levels(thlev=None, exp_type=None):
    '''PV levels (PVU) symmetric about zero, ascending: -max, ..., 0, ..., +max.'''
    pos = _get_PV_levels(thlev=thlev, exp_type=exp_type)
    return np.concatenate([-pos[:0:-1], pos])


def get_bgs_input_full_sphere_idl(ds_der, exp_type=None, thref=380., mumod=0.76,
                                  physical_params=None):
    '''
    Full-sphere background-state input with fixed PV levels and the IDL spike chop, from
    apply_isentropic_interpolation's output (ds_der; for the old implementation, from
    enm.legacy.apply_isentropic_interpolation_idl).

    Parameters
    ----------
    ds_der : as for enm.integrals.get_bgs_input.
    exp_type : selects the positive PV levels that are mirrored ('ERA5' or 'IGCM').
    thref : reference theta for the Lait PV scaling (the chop's area threshold changes above
            thref+20).
    mumod : |sin(lat)| defining each hemisphere's polar lower troposphere for the chop (as in
            apply_isentropic_interpolation's mmed).
    physical_params : as for enm.integrals.get_bgs_input.

    Returns
    -------
    xr.Dataset with the variables of enm.integrals.get_bgs_input except pvlev_th, pvcap_*, n_bins_*,
    q_area_* and f_cov_* (pvlev is the PV of the contours, SI), plus mmed_nh, mmed_sh (time,), each
    hemisphere's polar lower-troposphere theta index, and medianths_nh, medianths_sh (time,), the
    corresponding theta. pvmaxth/pvminth are the PV at the chop where a spike was chopped.
    '''
    inp = _read_inputs(ds_der, physical_params)
    thlev, thlevh, lats = inp['thlev'], inp['thlevh'], inp['lats']
    pvlev = get_symmetric_PV_levels(thlev=thlev, exp_type=exp_type) / PVU  # SI, matching q

    # Rows ordered from each pole towards the other, for the per-hemisphere polar parameters.
    thetalb_all = inp['thetalb']
    from_north = np.argsort(lats)[::-1]
    from_south = from_north[::-1]
    medianths_nh, mmed_nh = _get_mmed(thetalb_all[:, from_north], lats[from_north], thlev,
                                      mumod=mumod)
    medianths_sh, mmed_sh = _get_mmed(thetalb_all[:, from_south], -lats[from_south], thlev,
                                      mumod=mumod)

    names3 = ('bsarea', 'bsmass', 'bscirc')
    names2 = ('psarea', 'psmass', 'pscirc', 'qmaxth', 'qminth',
              'spike_chopped_nh', 'spike_chopped_sh')
    out = _empty_output(inp, names3, names2, len(pvlev))

    for t in range(inp['ntime']):
        res = _integrals_single_time(inp['r'][t], inp['zeta'][t], inp['q'][t], thetalb_all[t],
                                     thlev, thlevh, lats, pvlev, a=inp['a'])
        _chop_both_hemispheres(res, thetalb_all[t], thlev, lats, pvlev, inp['lait2pv'],
                               int(mmed_nh[t]), int(mmed_sh[t]), thref, Omega=inp['Omega'])
        _set_bottom_entry_whole_layer(res)
        _store_and_check(out, res, inp, t)

    return _to_dataset(inp, out, names3, names2, pvlev,
                       data_vars={'mmed_nh': (('time',), mmed_nh),
                                  'mmed_sh': (('time',), mmed_sh),
                                  'medianths_nh': (('time',), medianths_nh),
                                  'medianths_sh': (('time',), medianths_sh)},
                       attrs={'pv_levels': 'fixed', 'chop_spikes': 'idl', 'mumod': mumod,
                              'thref': thref},
                       output_attrs=LEGACY_OUTPUT_ATTRS)


########################################################################
# Near-pole PV-spike chop, applied to each hemisphere


def _chop_both_hemispheres(res, thetalb, thlev, lats, pvlev, lait2pv, mmed_nh, mmed_sh, thref,
                           Omega=OMEGA):
    '''
    Apply the spike chop (_chop_polar_spike) to the north-pole (positive-PV) and south-pole (negative-PV) contours of
    every isentropic level, modifying res in place.

    North: the contours q > c for c >= 0 are exactly the IDL's (index 0 = PV 0).
    South: the caps q <= c for c <= 0 are mirrored into the same form -- PV magnitude |c|
    ascending, circulation of -zeta -- so the identical routine applies (see _mirror_south),
    then mapped back to q > c.

    The per-hemisphere inputs mirror the IDL's NH ones: the hemisphere's shell area (psarea --
    rows on the equator count half to each), its polar lower-troposphere theta index (mmed,
    from mumod) and chopths (zonal-mean thetalb on the first row from the pole with
    |sin(lat)| < EMUCHOP). On a level where the hemisphere's shell area is below 0.1*AREACUT
    (which the IDL skips entirely, thm < thsmin) only the PVTROP cap is applied, and only at or
    below mmed; such levels above mmed are left unchopped.
    '''
    nlat, nlon = thetalb.shape
    lbox = np.broadcast_to(_get_box_area_any_order(lats, nlon)[:, None], (nlat, nlon))
    mu = np.sin(np.deg2rad(lats))
    nth = len(thlev)

    i0 = int(np.searchsorted(pvlev, 0.0))  # index of PV = 0
    pvmag = pvlev[i0:]                     # 0, +pv1, +pv2, ... (= |c| for the south too)

    # Raw maximum, before the chop overwrites it (NaN: no finite PV on the level).
    qmax_raw = res['qmaxth'].copy()

    for hem, sgn, mmed in (('nh', 1., mmed_nh), ('sh', -1., mmed_sh)):
        hrows = np.where(sgn * mu > 0, 1.0, np.where(mu == 0, 0.5, 0.0))
        hbox = lbox * hrows[:, None]
        pole_order = np.argsort(sgn * lats)[::-1]
        chop_rows = pole_order[np.abs(mu[pole_order]) < EMUCHOP]
        chopths = np.nanmean(thetalb[chop_rows[0], :]) if chop_rows.size > 0 else np.inf

        for m in range(nth):
            if not np.isfinite(qmax_raw[m]):
                continue
            psarea_h = hbox[thetalb < thlev[m]].sum()

            if hem == 'nh':
                area = res['bsarea'][i0:, m].copy()
                mass = res['bsmass'][i0:, m].copy()
                circ = res['bscirc'][i0:, m].copy()
            else:
                area, mass, circ = _mirror_south(res, m, i0)

            # Nearly-underground level (IDL: below thsmin, skipped entirely there). The area
            # tests are meaningless when the whole layer is smaller than AREACUT, so in the
            # polar lower troposphere apply only the PVTROP cap, consistent with the levels
            # above; elsewhere leave the level unchopped.
            pvtrop_only = psarea_h < AREACUT * 0.1
            if pvtrop_only and m > mmed:
                continue
            qcut = _chop_polar_spike(area, mass, circ, pvmag, lait2pv[m], psarea_h,
                                     thlev[m], m, mmed, chopths, thref,
                                     pvtrop_only=pvtrop_only, Omega=Omega)
            if qcut is None:
                continue

            if hem == 'nh':
                res['bsarea'][i0:, m] = area
                res['bsmass'][i0:, m] = mass
                res['bscirc'][i0:, m] = circ
                res['qmaxth'][m] = qcut
                # PV above the cap is treated as qcut, so the minimum can't exceed it either.
                res['qminth'][m] = min(res['qminth'][m], qcut)
            else:
                # Back from caps q <= c (c = -pvmag) to q > c: bs = qtot - cap.
                sl = slice(i0, None, -1)  # pvlev indices i0, i0-1, ..., 0 (c = 0, -pv1, ...)
                res['bsarea'][sl, m] = res['qtot_area'][m] - area
                res['bsmass'][sl, m] = res['qtot_mass'][m] - mass
                res['bscirc'][sl, m] = res['qtot_circ'][m] + circ  # circ is of -zeta
                res['qminth'][m] = -qcut
                # Mirror: PV below the southern cap is treated as -qcut.
                res['qmaxth'][m] = max(res['qmaxth'][m], -qcut)
            res['spike_chopped_' + hem][m] = 1.


def _chop_polar_spike(bsarea, bsmass, bscirc, pvlev, lait2pv_m, psarea, thm, m, mmed,
                      chopths, thref, pvtrop_only=False, Omega=OMEGA):
    '''
    Chop off a PV spike too close to the pole (IDL lines 2857-2923), for one hemisphere on one
    isentropic level. Modifies bsarea/bsmass/bscirc in place and returns the PV at the chop
    (IDL: the new qmaxth), or None if nothing was chopped.

    Arguments are in the IDL's NH form: pvlev ascending from 0 (index 0 = the PV-0 contour), each
    entry the contour around this hemisphere's pole; psarea is this hemisphere's shell area; m,
    mmed index thlev from the lowest theta. The PV-0 entry is never changed (IDL resets it to the
    shell values); the circulation the chop removes ends up between the PV-0 contour and the
    lowest positive one, as it does in the IDL.

    A spike is a run of contours with very small area (< acut), or -- in the polar lower
    troposphere (m <= mmed) -- any contour of at least PVTROP. Every such contour beyond the first
    is emptied; the circulation the spike has beyond what it would hold at uniform PV pvlev[kcut]
    is removed from the remaining contours, whose areas shrink by the planetary-vorticity strip
    holding that circulation. The circulation retained by the spike is computed from Ertel PV
    (pvlev*lait2pv) -- a deliberate deviation from the IDL, see isentropic_integrals_idl.

    pvtrop_only : for nearly-underground levels (shell area < 0.1*AREACUT, which the IDL skips
    entirely), drop the area test and treat only contours of at least PVTROP as the spike.
    '''
    occupied = np.where(bsarea[1:] > 0.)[0]
    if occupied.size == 0:
        return None
    klast = occupied[-1] + 1
    if klast <= 1:
        return None

    pvtrop = PVTROP if m <= mmed else np.inf
    acut = AREACUT
    bsran = bsarea[:klast + 1]
    over = pvlev[:klast + 1] >= pvtrop
    if pvtrop_only:
        ktest = np.where((bsran > 0.) & over)[0]
    else:
        if m <= mmed:
            if thm <= chopths:
                acut = psarea * 0.5
        elif thm > thref + 20:
            acut = 0.3 * AREACUT
        ktest = np.where((bsran > 0.) & ((bsran < acut) | over))[0]

    if ktest.size <= 1:
        return None

    kover = ktest[1:]
    kcut = kover[0]
    qcut = 0.9 * pvlev[kcut] + 0.1 * pvlev[kcut - 1]
    _cut_at_contour(bsarea, bsmass, bscirc, pvlev, kcut, kover, lait2pv_m, Omega=Omega)
    return qcut
