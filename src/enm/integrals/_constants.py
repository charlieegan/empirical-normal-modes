# _constants.py

'''
Constants and grid weights shared by the default integrals (isentropic_integrals) and the
IDL-matching ones (enm.legacy). The values are the IDL's (backwa_pvinv_nbs.pro); RADEA and OMEGA
are defaults only -- the values used come from physical_params (enm.physical_params).
'''

import numpy as np

P00 = 1.0e5            # Pa, reference pressure
PVU = 1.0e6            # SI -> PVU
# Defaults only (the IDL values); the values used come from physical_params (enm.physical_params)
RADEA = 6371299.0      # m
OMEGA = 7.292e-5       # rad/s

# Polar-cap/PV-spike thresholds (IDL: emucut, areacut, areachop, emuchop, pvtrop -- see
# backwa_pvinv_nbs.pro ~lines 848-866). pvtrop is divided by PVU there to put it in the same
# (SI) units as q, exactly as trlevst is.
EMUCUT = 0.985
AREACUT = 0.5 * (1.0 - EMUCUT)
AREACHOP = 2.0 * AREACUT
EMUCHOP = 1.0 - 2.0 * AREACHOP
PVTROP = 0.75 / PVU


def _get_box_area(lats, nlon):
    '''
    Normalised grid-box area weight (IDL: lbox/boxarea, built from dmu and the longitude
    spacing), constant across longitude for a regular/Gaussian grid -- returned as (nlat,) rather
    than (nlat,nlon). Sums to 1 for global data (bsarea/psarea are therefore *fractional* areas,
    as used e.g. in emu=1-2*bsarea for the equivalent-latitude calculation); for hemispheric data
    it sums to the fraction of the sphere the grid actually covers.

    IDL lines 1241-1264: the southernmost row's half-level boundary is the south pole (mu=-1) for
    global data (last row's mu<0), but the equator (mu=0) for hemispheric-only data (e.g. an
    idealized NH-only life-cycle grid, all latitudes >= 0) -- using -1 there would credit that row
    with the area of the whole (non-existent) southern hemisphere instead of a thin strip down to
    the equator.

    The longitude weight is 2*pi/nlon whatever longitudes the data span: each column is weighted as
    its share of the full circle. For data holding one sector of a zonally periodic flow (e.g. the
    IGCM life cycles, enm.io.igcm_lifecycles) this is the sector integral scaled up to the whole
    circle -- as the IDL does ("do not divide by moct for global weighting").

    lats : (nlat,) degrees, north to south.
    '''
    mu = np.sin(np.deg2rad(lats))
    nlat = len(lats)
    muh = np.empty(nlat + 1)
    muh[0] = 1.0
    muh[1:-1] = 0.5 * (mu[:-1] + mu[1:])
    muh[-1] = -1.0 if mu[-1] < 0. else 0.
    print('Minimum mu half level is ',muh[-1])
    dmu = muh[:-1] - muh[1:]  # IDL: dmu(j) = muh(j) - muh(j+1)
    dlon = 2.0 * np.pi / nlon
    return dmu * dlon / (4.0 * np.pi)


def _get_box_area_any_order(lats, nlon):
    '''_get_box_area for latitudes in either order (it assumes north -> south).'''
    order = np.argsort(lats)[::-1]
    box = np.empty(len(lats))
    box[order] = _get_box_area(lats[order], nlon)
    return box
