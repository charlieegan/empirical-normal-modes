# isentropic_integrals.py

'''
Mass and circulation integrals within PV contours on isentropic levels: the input to the
background-state (optimal-transport) calculation of atmosphere_bgs.

The default method, applied to the output of apply_isentropic_interpolation (whose default is
method='sorted', with no polar modification), on every isentropic level and for each pole:

  1. PV contours. n_bins contours between PV 0 and the cut q_c, chosen so that the bins hold
     equal mass (to within one grid cell; _equal_mass_contours). By default n_bins is the number of
     latitudes of the data in one hemisphere. Where little of the level's
     positive-PV air lies below q_c, fewer bins are used -- about 1/n_bins of that mass each, at
     least one -- and the contours beyond are empty. The pvlev coordinate is then a signed contour
     index (-n_bins .. n_bins); the contour PVs are returned as pvlev_th.
  2. The cut q_c(theta) (get_smooth_pvcut): a log-space blend of qc_bottom (1 PVU) and q_area, the
     PV whose contour encloses AREACUT of the sphere (the polar cap poleward of 80.1 degrees),
     smoothed in theta. The blend weight is 3f^2 - 2f^3, f being the fraction of the pole's
     hemisphere where the isentrope is above the ground (_ground_coverage), so q_c is qc_bottom on
     isentropes that are underground at the pole's side and q_area on those that are not.
  3. The air beyond q_c keeps its mass and is given the circulation of uniform PV q_c; the excess
     circulation goes to the region between PV 0 and the first contour (_cut_at_contour). Mass and
     circulation are conserved on every level.

By default (low_pv='hemisphere') the contours next to PV 0 are then changed as in the IDL code
(_low_pv_hemisphere), so that the PV-0 contour is the equator rather than the edge of the
positive-PV air and no contour encloses more circulation than its hemisphere. With low_pv='contours'
they are the integrals over q > c, like the others.

Every integral covers the whole sphere: for each contour c the integrals are taken over the points
with q > c, the lowest entry being the whole finite-PV layer, and the south-pole contours (q <= -c)
are handled by mirroring them into the north-pole form (_mirror_south). Points where q is not
finite (below the lower boundary) are in no contour.

The integrals that reproduce the IDL code (backwa_pvinv_nbs.pro) -- fixed PV levels, with the IDL's
near-pole PV-spike chop -- are in enm.legacy.
'''

import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter1d

from ..interpolation.isentropic_interpolation import _get_half_levels
from .. import physical_params as _physical_params
from ._constants import PVU, RADEA, OMEGA, AREACUT, _get_box_area_any_order

QC_BOTTOM = 1.0 / PVU  # q_c on isentropes underground across the hemisphere (1 PVU, SI)


# Units and descriptions of the output (CF-style attributes). Areas are fractions of the sphere's
# surface; mass and circulation are integrals over the region divided by the sphere's area
# 4*pi*a^2, per unit theta for mass (multiply by 4*pi*a^2 to get the integral).
PV_UNITS = 'K m2 kg-1 s-1'  # SI PV; 1 PVU = 1e-6 K m2 kg-1 s-1
_REGION = 'region with q > pvlev on the isentropic level'
OUTPUT_ATTRS = {
    'time' : {'long_name': 'time index'},
    'thlev' : {'units': 'K', 'long_name': 'potential temperature of isentropic level'},
    'pvlev' : {'units': PV_UNITS,
               'long_name': 'Lait-modified PV contour level (lowest entry: whole layer)'},
    'latitude' : {'units': 'degrees_north', 'long_name': 'latitude'},
    'bsarea' : {'units': '1', 'long_name': f'area of {_REGION}, as a fraction of the sphere'},
    'bsmass' : {'units': 'kg m-2 K-1',
                'long_name': f'mass per unit potential temperature of {_REGION}, divided by '
                             'the area of the sphere'},
    'bscirc' : {'units': 's-1',
                'long_name': f'circulation (integral of absolute vorticity) of {_REGION}, '
                             'divided by the area of the sphere'},
    'psarea' : {'units': '1',
                'long_name': 'area of the isentropic layer above the lower boundary, as a '
                             'fraction of the sphere'},
    'psmass' : {'units': 'kg m-2 K-1',
                'long_name': 'mass per unit potential temperature of the isentropic layer above '
                             'the lower boundary, divided by the area of the sphere'},
    'pscirc' : {'units': 's-1',
                'long_name': 'circulation of the isentropic layer above the lower boundary, '
                             'divided by the area of the sphere'},
    'pvmaxth' : {'units': PV_UNITS,
                 'long_name': 'maximum Lait-modified PV on the isentropic level (the PV cut where '
                              'the north-pole contours were cut)'},
    'pvminth' : {'units': PV_UNITS,
                 'long_name': 'minimum Lait-modified PV on the isentropic level (minus the PV cut '
                              'where the south-pole contours were cut)'},
    'pzon' : {'units': 'Pa', 'long_name': 'zonal-mean pressure on the top isentropic boundary'},
    'lait2pv' : {'units': '1', 'long_name': 'factor converting Lait-modified PV to Ertel PV'},
    'totmassst' : {'units': 'kg', 'long_name': 'total mass in isentropic layers'},
    'tottracst' : {'units': 'K m2 s-1',
                   'long_name': 'total circulation in isentropic layers, integrated over '
                                'potential temperature'},
    'pvlev_th' : {'units': PV_UNITS,
                  'long_name': 'Lait-modified PV of each contour on each isentropic level (the '
                               'pvlev coordinate is then a signed contour index)'},
}
PVLEV_INDEX_ATTRS = {'units': '1',
                     'long_name': 'signed PV contour index (0: PV 0; positive: north-pole contours, '
                                  'negative: south-pole contours); the contour PVs are in pvlev_th'}
for _hem, _pole in (('nh', 'north'), ('sh', 'south')):
    OUTPUT_ATTRS[f'n_bins_{_hem}'] = {
        'units': '1', 'long_name': f'number of PV bins used ({_pole} pole; the contours beyond '
                                   'are empty and their pvlev_th is NaN)'}
    OUTPUT_ATTRS[f'q_area_{_hem}'] = {
        'units': PV_UNITS, 'long_name': f'PV magnitude whose contour ({_pole} pole) encloses '
                                        'AREACUT of the sphere'}
    OUTPUT_ATTRS[f'f_cov_{_hem}'] = {
        'units': '1', 'long_name': f'fraction of the {_pole}ern hemisphere where the isentrope is '
                                  'above the ground'}
    OUTPUT_ATTRS[f'spike_chopped_{_hem}'] = {
        'long_name': f'whether the {_pole}-pole contours were cut on this level'}
    OUTPUT_ATTRS[f'pvcap_{_hem}'] = {
        'units': PV_UNITS, 'long_name': f'PV cut q_c ({_pole} pole), as PV magnitude'}


def get_bgs_input(ds_der, physical_params=None, n_bins=None, qc_bottom=QC_BOTTOM, qc_smooth=3., cut=True,
                  pvlevs=None, low_pv='hemisphere'):
    '''
    Background-state input (full sphere) from apply_isentropic_interpolation's output (ds_der),
    by the method in the module docstring.

    Parameters
    ----------
    ds_der : Dataset with r, zeta, q (time,thlev,latitude,longitude), ptop, thetalb
             (time,latitude,longitude), lait2pv (thlev). Latitudes may be in either order; the
             grid must cover the whole sphere.
    physical_params : dictionary of physical constants (see enm.physical_params). If None, the one
                      stored in ds_der.attrs by apply_isentropic_interpolation is used, or else the
                      defaults; if given, it must agree with ds_der's. Uses a, Omega and g; stored
                      in the output's attrs for atmosphere_bgs.DataLoader.
    n_bins : number of equal-mass PV bins for each pole on each level (at least 2). Default (None):
             the number of latitudes of the data in one hemisphere, without the equator (the larger
             of the two hemispheres' numbers, if they differ).
    qc_bottom : the PV cut (SI) on isentropes that are underground across the hemisphere.
    qc_smooth : width, in levels, of the Gaussian smoothing of log q_area in the cut.
    cut : apply the PV cut (default). If False, q_c is infinite: the n_bins equal-mass contours
          span each level's whole PV range and no air is cut (pvcap_* are then inf).
    pvlevs : optional fixed PV contours (SI, Lait-modified, ascending from 0), used on every level
             and, with the sign changed, for the south pole, in place of the equal-mass ones (n_bins
             is then len(pvlevs) - 1). Needs cut=False. Contours at or beyond a level's PV extreme
             are empty: their pvlev_th is NaN and n_bins_* counts the others.
    low_pv : the contours next to PV 0. 'hemisphere' (default): as in the IDL code, on every level that is above the ground
             everywhere, the PV-0 contour gets the area, mass and circulation of the whole northern
             hemisphere (so the circulation gives the zonal-mean wind at the equator), and the
             contours of either pole that enclose more circulation than the pole's hemisphere are
             given the values of the first one that does not (_low_pv_hemisphere). The PV values
             of the contours (pvlev_th) are unchanged. Without it, air with PV of the other sign
             in the tropical upper stratosphere (ERA5) removes the equatorial easterlies from the
             background state. 'contours': the integrals over q > c, as for all the others.

    Returns
    -------
    xr.Dataset with:
        bsarea, bsmass, bscirc : (time, pvlev, thlev) -- fractional area, mass (per unit theta,
            per unit sphere area) and circulation of the region with q > pvlev_th, over the whole
            sphere, after the cut. The pvlev[0] entry is the whole finite-PV layer.
        pvlev_th : (time, pvlev, thlev) -- the contour PVs (NaN for the unused contours beyond the
            cut); pvlev is the signed contour index.
        psarea, psmass, pscirc : (time, thlev) -- the same over the whole isentropic layer above
            the lower boundary (no PV condition), for checking.
        pvmaxth, pvminth : (time, thlev) -- maximum/minimum PV on each level; where a pole's
            contours were cut, +/- q_c instead, with the other extreme clamped so that
            pvminth <= pvmaxth.
        pvcap_nh, pvcap_sh : (time, thlev) -- the cut q_c of each pole.
        spike_chopped_nh, spike_chopped_sh : (time, thlev) bool -- where q_c was below the pole's
            PV extreme, so that the cut was applied.
        n_bins_nh, n_bins_sh : (time, thlev) -- bins used per pole.
        q_area_nh, q_area_sh : (time, thlev) -- PV magnitude whose contour encloses AREACUT (NaN
            where the polar region never shrinks below AREACUT).
        f_cov_nh, f_cov_sh : (time, thlev) -- fraction of the hemisphere where the isentrope is
            above the ground.
        pzon : (time, latitude) -- zonal-mean pressure on the top isentropic boundary.
        lait2pv : (thlev,) -- Ertel-to-Lait PV scaling factor.
        totmassst, tottracst : (time,) -- total mass and circulation in isentropic layers.
    thlev runs top -> bottom, as in the IDL output.
    '''
    inp = _read_inputs(ds_der, physical_params)
    thlev, thlevh, lats = inp['thlev'], inp['thlevh'], inp['lats']
    nth = len(thlev)
    if pvlevs is not None:
        pvlevs = np.asarray(pvlevs, dtype=np.float64)
        if cut:
            raise ValueError('fixed PV contours (pvlevs) need cut=False')
        if pvlevs.ndim != 1 or pvlevs[0] != 0. or np.any(np.diff(pvlevs) <= 0.):
            raise ValueError('pvlevs must be a vector ascending strictly from 0')
        n_bins = len(pvlevs) - 1
    elif n_bins is None:
        n_bins = max(np.sum(lats > 0.), np.sum(lats < 0.))
    if low_pv not in ('contours', 'hemisphere'):
        raise ValueError(f"low_pv must be 'contours' or 'hemisphere', not {low_pv!r}")
    n_bins = int(n_bins)
    if n_bins < 2:
        raise ValueError('n_bins must be at least 2')
    pvlev = np.arange(-n_bins, n_bins + 1, dtype=np.float64)  # contour index

    names3 = ('bsarea', 'bsmass', 'bscirc', 'pvlev_th')
    names2 = ('psarea', 'psmass', 'pscirc', 'qmaxth', 'qminth', 'spike_chopped_nh',
              'spike_chopped_sh', 'pvcap_nh', 'pvcap_sh', 'q_area_nh', 'q_area_sh', 'f_cov_nh',
              'f_cov_sh', 'n_bins_nh', 'n_bins_sh')
    out = _empty_output(inp, names3, names2, len(pvlev))

    for t in range(inp['ntime']):
        r, zeta, q, thetalb = (inp[v][t] for v in ('r', 'zeta', 'q', 'thetalb'))
        q_area = _q_area_single_time(r, q, thetalb, thlev, thlevh, lats)
        f_cov = _ground_coverage(thetalb, thlev, lats)
        if cut:
            qc = {hem: get_smooth_pvcut(q_area[hem], f_cov[hem], qc_bottom=qc_bottom,
                                        qc_smooth=qc_smooth) for hem in ('nh', 'sh')}
        else:
            qc = {hem: np.full(nth, np.inf) for hem in ('nh', 'sh')}
        if pvlevs is None:
            pvlev2d, nb = _equal_mass_levels(r, q, thetalb, thlev, thlevh, lats, qc['nh'],
                                             qc['sh'], n_bins)
        else:
            pvlev2d, nb = _fixed_levels(q, pvlevs)
        res = _integrals_single_time(r, zeta, q, thetalb, thlev, thlevh, lats, pvlev2d,
                                     a=inp['a'])
        _cut_both_hemispheres(res, pvlev2d, inp['lait2pv'], qc['nh'], qc['sh'], nb['nh'],
                              nb['sh'], Omega=inp['Omega'])
        if low_pv == 'hemisphere':
            _low_pv_hemisphere(res, r, zeta, q, thetalb, thlev, thlevh, lats)
        _set_bottom_entry_whole_layer(res)
        for hem in ('nh', 'sh'):
            res['q_area_' + hem] = q_area[hem]
            res['f_cov_' + hem] = f_cov[hem]
            res['n_bins_' + hem] = nb[hem].astype(float)
        # the unused contours (beyond the cut, duplicates of it for the integrals) have no PV
        pv_out = pvlev2d.copy()
        for m in range(nth):
            pv_out[n_bins + nb['nh'][m] + 1:, m] = np.nan
            pv_out[:n_bins - nb['sh'][m], m] = np.nan
        res['pvlev_th'] = pv_out
        _store_and_check(out, res, inp, t)

    ds_out = _to_dataset(inp, out, names3, names2, pvlev,
                         attrs={'n_bins': n_bins, 'qc_bottom': qc_bottom, 'qc_smooth': qc_smooth,
                                'cut': int(bool(cut)), 'low_pv': low_pv,
                                **({} if pvlevs is None else {'pv_contours': 'fixed'})})
    ds_out['pvlev'].attrs = dict(PVLEV_INDEX_ATTRS)
    return ds_out


########################################################################
# Input, output and checks shared with the legacy (IDL-chop) integrals

def _read_inputs(ds_der, physical_params):
    '''The fields of ds_der as numpy arrays (thlev from the lowest theta), with the rows that have
    no vorticity filled (_fill_missing_rows), plus the grid, pzon and the physical constants.'''
    params = _physical_params.resolve(physical_params, ds_der.attrs, name='ds_der')
    lats = ds_der.latitude.values
    if not (lats.min() < 0. < lats.max()):
        raise ValueError('the integrals need a grid covering both hemispheres.')
    thlev = ds_der.thlev.values
    inp = {'params': params, 'a': params['a'], 'Omega': params['Omega'], 'g': params['g'],
           'lats': lats, 'thlev': thlev, 'thlevh': _get_half_levels(thlev),
           'ntime': ds_der.sizes['time'], 'nlon': len(ds_der.longitude),
           'time': ds_der.time.values,
           'r': ds_der['r'].values, 'thetalb': ds_der['thetalb'].values,
           'lait2pv': ds_der['lait2pv'].values,
           'pzon': np.nanmean(ds_der['ptop'].values, axis=-1)}  # (time, nlat)
    # Rows with no vorticity (the last row of apply_isentropic_interpolation's grid) would
    # otherwise drop out of the PV integrals together with their mass.
    inp['zeta'], inp['q'] = _fill_missing_rows(ds_der['zeta'].values, ds_der['q'].values,
                                               inp['r'], inp['lait2pv'])
    return inp


def _empty_output(inp, names3, names2, npv):
    ntime, nth = inp['ntime'], len(inp['thlev'])
    out = {name: np.zeros((ntime, npv, nth)) for name in names3}
    out.update({name: np.full((ntime, nth), np.nan) for name in names2})
    out['totmassst'] = np.zeros(ntime)
    out['tottracst'] = np.zeros(ntime)
    return out


def _store_and_check(out, res, inp, t):
    '''Copy time t's results into out and print the mass checks.'''
    for name in out:
        if name in res:
            out[name][t] = res[name]

    # Mass checks. bsmass is normalised by the area of the sphere (kg m-2 K-1); its bottom
    # PV entry is the whole layer, so integrating it over theta (half-level spacing) gives the
    # mass below the top boundary that the integrals carry. Above the top boundary the mass is
    # the zonal-mean pressure there, pzon, divided by g.
    a, g = inp['a'], inp['g']
    sphere_area = 4.0 * np.pi * a * a
    dth_lev = np.diff(inp['thlevh'])
    lat_area = _get_box_area_any_order(inp['lats'], inp['nlon']) * inp['nlon']
    mass_below = np.sum(res['bsmass'][0] * dth_lev) * sphere_area
    mass_above = np.sum(inp['pzon'][t] / g * lat_area) * sphere_area
    mass_total = mass_below + mass_above
    print(f'Integral mass check (time {t}):')
    print(f'  1. total mass of the atmosphere (incl. above ptop): {mass_total:.6e} kg')
    print(f'  2. mean surface pressure, g x total mass / (4 pi a^2): '
          f'{g * mass_total / sphere_area:.2f} Pa')
    print(f'  3. mass above ptop: {mass_above:.6e} kg ({mass_above / mass_total:.3%} of total)')
    print(f'  4. mass below ptop: {mass_below:.6e} kg ({mass_below / mass_total:.3%} of total); '
          f'totmassst (whole layers, no PV condition): {res["totmassst"]:.6e} kg')


def _to_dataset(inp, out, names3, names2, pvlev, data_vars=None, attrs=None, output_attrs=None):
    '''The output Dataset, theta reversed (top -> bottom, as in the IDL output). data_vars: extra
    variables, already in output order; output_attrs: variable attributes (default OUTPUT_ATTRS;
    every output variable must have an entry).'''
    dims3 = ('time', 'pvlev', 'thlev')
    dims2 = ('time', 'thlev')
    rename = {'qmaxth': 'pvmaxth', 'qminth': 'pvminth'}
    dv = {name: (dims3, out[name][:, :, ::-1]) for name in names3}
    dv.update({rename.get(name, name): (dims2, out[name][:, ::-1]) for name in names2})
    for name in ('spike_chopped_nh', 'spike_chopped_sh'):
        dv[name] = (dims2, dv[name][1] == 1.)
    dv.update({
        'pzon' : (('time', 'latitude'), inp['pzon']),
        'lait2pv' : (('thlev',), inp['lait2pv'][::-1]),
        'totmassst' : (('time',), out['totmassst']),
        'tottracst' : (('time',), out['tottracst']),
    })
    dv.update(data_vars or {})
    ds_out = xr.Dataset(
        data_vars=dv,
        coords={'time': inp['time'], 'thlev': inp['thlev'][::-1], 'pvlev': pvlev,
                'latitude': inp['lats']},
        attrs={**(attrs or {}), **_physical_params.to_attrs(inp['params'])},
    )
    output_attrs = OUTPUT_ATTRS if output_attrs is None else output_attrs
    for name in ds_out.variables:
        ds_out[name].attrs.update(output_attrs[name])  # KeyError flags any undocumented output
    return ds_out


def _integrals_single_time(r, zeta, q, thetalb, thlev, thlevh, lats, pvlev, a=RADEA):
    '''
    Full-sphere integrals for a single timestep, before any cut.

    r, zeta, q : (thlev, lat, lon), level 0 = lowest theta; thetalb : (lat, lon);
    lats : (lat,) degrees, either order; pvlev : (npv,) ascending, SI units, or (npv, thlev) with
    each column ascending -- contours chosen per isentropic level.

    For each isentropic level the finite-q points are sorted by q once, and the integral over
    q > c for every PV level c is read off a cumulative sum -- identical to summing over the
    mask q > c directly, without one pass per PV level.

    Also returns 'qtot_area', 'qtot_mass', 'qtot_circ' : (nth,), the integrals over all
    finite-q points, so that southern caps (q <= c) are qtot - bs(c) exactly.
    '''
    nth = len(thlev)
    nlat, nlon = thetalb.shape
    npv = len(pvlev)

    lbox = np.broadcast_to(_get_box_area_any_order(lats, nlon)[:, None], (nlat, nlon))

    res = {name: np.zeros((npv, nth)) for name in ('bsarea', 'bsmass', 'bscirc')}
    res.update({name: np.zeros(nth) for name in
                ('psarea', 'psmass', 'pscirc', 'qtot_area', 'qtot_mass', 'qtot_circ',
                 'spike_chopped_nh', 'spike_chopped_sh')})
    res['qmaxth'] = np.full(nth, np.nan)
    res['qminth'] = np.full(nth, np.nan)
    totmassst = 0.0
    tottracst = 0.0

    # Lowest theta level of each column. Its layer runs from the lower boundary thetalb (not from
    # the half level below) up to the next half level -- apply_isentropic_interpolation sets the
    # bottom density so that the column mass is exact with that thickness (_set_bottom_density).
    # The density there is rescaled to mass per unit theta over the level's full half-level
    # spacing, so that bsmass/psmass x (thlevh[m+1] - thlevh[m]) is the mass of the layer.
    mbot = np.searchsorted(thlev, thetalb, side='left')
    dthh = np.diff(thlevh)

    for m in range(nth):
        # Whole isentropic layer above the lower boundary, no PV condition.
        interior = mbot <= m
        bottom_fac = np.where(mbot == m, (thlevh[m + 1] - thetalb) / dthh[m], 1.0)
        rm = r[m] * bottom_fac
        res['psarea'][m] = lbox[interior].sum()
        res['psmass'][m] = np.nansum((rm * lbox)[interior])
        res['pscirc'][m] = np.nansum((zeta[m] * lbox)[interior])

        dth = thlevh[m + 1] - thlevh[m]
        totmassst += res['psmass'][m] * 4.0 * np.pi * a * a * dth
        tottracst += res['pscirc'][m] * 4.0 * np.pi * a * a * dth

        # PV-contour integrals: region q > c, for every c in pvlev.
        valid = np.isfinite(q[m])
        if not valid.any():
            continue
        qv = q[m][valid].astype(np.float64)
        res['qmaxth'][m] = qv.max()
        res['qminth'][m] = qv.min()

        srt = np.argsort(qv)
        qs = qv[srt]
        weights = {
            'area' : lbox[valid],
            'mass' : np.nan_to_num(rm[valid] * lbox[valid]),
            'circ' : np.nan_to_num(zeta[m][valid] * lbox[valid]),
        }
        # Number of sorted points with q <= c; everything after that index has q > c.
        nle = np.searchsorted(qs, pvlev if pvlev.ndim == 1 else pvlev[:, m], side='right')
        for name, w in weights.items():
            cum = np.concatenate([[0.0], np.cumsum(w[srt], dtype=np.float64)])
            res['bs' + name][:, m] = cum[-1] - cum[nle]
            res['qtot_' + name][m] = cum[-1]

    res['totmassst'] = totmassst
    res['tottracst'] = tottracst
    return res


def _fill_missing_rows(zeta, q, r, lait2pv):
    '''Give latitude rows with no vorticity anywhere (apply_isentropic_interpolation never computes
    the last row: its vorticity needs the row beyond it) the vorticity of the nearest computed
    row, and q = zeta/(lait2pv r) from their own density, so that their mass enters the PV-contour
    integrals. Levels below the lower boundary (r NaN) stay NaN.

    zeta, q, r : (time, thlev, lat, lon); lait2pv : (thlev,). Returns new zeta, q.
    '''
    missing = ~np.isfinite(zeta).any(axis=(0, 1, 3))
    if not missing.any():
        return zeta, q
    zeta, q = zeta.copy(), q.copy()
    computed = np.where(~missing)[0]
    for j in np.where(missing)[0]:
        jn = computed[np.argmin(np.abs(computed - j))]
        zeta[:, :, j] = np.where(np.isfinite(r[:, :, j]), zeta[:, :, jn], np.nan)
        with np.errstate(divide='ignore', invalid='ignore'):
            q[:, :, j] = zeta[:, :, j] / (lait2pv[None, :, None] * r[:, :, j])
    return zeta, q


def _set_bottom_entry_whole_layer(res):
    '''
    Make the lowest PV entry (pvlev[0]) the whole finite-PV layer, i.e. the contour q > c for any
    c below the level's minimum PV (pvminth), so no region -- in particular no mass -- with PV
    below the lowest PV level is left out of every contour. Equivalent to putting the lowest level
    just below pvminth, but keeps pvlev a fixed coordinate.

    Applied after the cut, so the southern cut still sees the genuine q <= pvlev[0] cap. That
    leaves nothing to undo: if the southern cut emptied that cap, the entry is already the whole
    layer; otherwise the cut did not touch it.
    '''
    for v in ('area', 'mass', 'circ'):
        res['bs' + v][0] = res['qtot_' + v]


def _low_pv_hemisphere(res, r, zeta, q, thetalb, thlev, thlevh, lats):
    '''
    The IDL's treatment of the contours next to PV 0 (enm.legacy.isentropic_integrals_idl,
    "circulation-exceeds-hemispheric-value correction"), for both poles, in place, after the cut.

    Air with q < 0 north of the equator (and q > 0 south of it) makes the circulation of the region
    q > c exceed that of the northern hemisphere, C_NH, for small |c|. On every level above the
    ground everywhere:
      - the contours c > 0 with circulation >= C_NH get the area, mass and circulation of the first
        contour (ascending c) below it;
      - likewise the contours c < 0: there the south-pole region q <= c, the complement of q > c,
        holds more (negative) circulation than the southern hemisphere;
      - the contour c = 0 gets the integrals over the northern hemisphere (a row on the equator
        counts half), so that its complement is the southern hemisphere.
    Unlike in the IDL, a contour must also enclose no more area and mass than the hemisphere (else the
    area and mass could decrease from one contour to the next one out, i.e. a bin of negative mass).
    Levels that reach the ground, where a hemisphere is only partly covered, are left as they are.
    '''
    i0 = (len(res['bsmass']) - 1) // 2
    nlon = thetalb.shape[1]
    box = _get_box_area_any_order(lats, nlon) * np.where(lats > 0., 1., np.where(lats == 0., .5, 0.))
    mbot = np.searchsorted(thlev, thetalb, side='left')
    dthh = np.diff(thlevh)
    for m in np.flatnonzero(thlev > np.nanmax(thetalb)):
        valid = np.isfinite(q[m])
        if not valid.any():
            continue
        w = np.where(valid, box[:, None], 0.)
        bottom_fac = np.where(mbot == m, (thlevh[m + 1] - thetalb) / dthh[m], 1.0)
        hem = {'area': w.sum(), 'mass': np.nansum(r[m] * bottom_fac * w), 'circ': np.nansum(zeta[m] * w)}
        circ, area, mass = (res['bs' + v][:, m] for v in ('circ', 'area', 'mass'))
        over_n = (circ >= hem['circ']) | (area > hem['area']) | (mass > hem['mass'])
        over_s = (circ >= hem['circ']) | (area < hem['area']) | (mass < hem['mass'])
        north = i0 + 1 + int(np.argmin(over_n[i0 + 1:]))     # first contour within the limits, each way
        south = i0 - 1 - int(np.argmin(over_s[:i0][::-1]))
        for v, whole in hem.items():
            bs = res['bs' + v][:, m]
            bs[i0 + 1:north] = bs[north]
            bs[south + 1:i0] = bs[south]
            bs[i0] = whole


def _mirror_south(res, m, i0):
    '''
    South-pole caps on level m in the form _cut_at_contour expects: index k is the cap
    q <= -pvmag[k] (k = 0 is the cap q <= 0), with circulation of -zeta, so that a strong
    negative-PV spike at the south pole looks exactly like a positive one at the north pole.
    (The cap boundary q <= c is the complement of q > c, so its inequality is non-strict; this
    only matters for points with q exactly on a PV level.)
    '''
    sl = slice(i0, None, -1)
    area = res['qtot_area'][m] - res['bsarea'][sl, m]
    mass = res['qtot_mass'][m] - res['bsmass'][sl, m]
    circ = -(res['qtot_circ'][m] - res['bscirc'][sl, m])
    return area, mass, circ


def _cut_at_contour(bsarea, bsmass, bscirc, pvlev, kcut, kover, lait2pv_m, Omega=OMEGA):
    '''
    The cut at contour kcut (IDL lines 2903-2923, the cut of the spike chop), in place, for one
    pole: pvlev ascending from 0, each entry the contour around this pole, index 0 the PV-0 contour
    (south-pole contours are mirrored into this form by _mirror_south). the region inside contour kcut is
    taken to hold the circulation it would have at uniform PV pvlev[kcut]; the excess, chcirc, is
    removed from contours 1..kcut-1, whose areas shrink by the planetary-vorticity strip holding
    it (so it ends up between the PV-0 contour and the first one); the contours kover (kcut and
    any beyond it) are emptied, so their mass joins the bin below kcut.
    '''
    circcut = pvlev[kcut] * lait2pv_m * bsmass[kcut]
    chcirc = bscirc[kcut] - circcut
    mue = 1.0 - 2.0 * bsarea[kcut]
    with np.errstate(invalid='ignore'):
        muehat = np.sqrt(chcirc * 2.0 / Omega + mue * mue)
    if not np.isfinite(muehat) or muehat > 1.0:
        muehat = 1.0
    darea = -0.5 * (muehat - mue)
    bscirc[1:kcut] -= chcirc
    bsarea[1:kcut] += darea
    bsarea[kover] = 0.0
    bsmass[kover] = 0.0
    bscirc[kover] = 0.0


########################################################################
# Equal-mass PV contours on each isentropic level and the cut at q_c(theta)

def _sorted_level(r, q, thetalb, thlev, thlevh, lbox, m):
    '''Finite-q points of level m sorted by q, with their area and mass weights, exactly as in
    _integrals_single_time (bottom layer rescaled to the full half-level spacing).'''
    mbot = np.searchsorted(thlev, thetalb, side='left')
    dthh = np.diff(thlevh)
    bottom_fac = np.where(mbot == m, (thlevh[m + 1] - thetalb) / dthh[m], 1.0)
    rm = r[m] * bottom_fac
    valid = np.isfinite(q[m])
    qv = q[m][valid].astype(np.float64)
    srt = np.argsort(qv)
    return (qv[srt], lbox[valid][srt],
            np.nan_to_num(rm[valid] * lbox[valid]).astype(np.float64)[srt])


def _q_area_pole(qs, area):
    '''PV magnitude c > 0 at which the area of the region q > c (qs ascending, PV of this pole
    taken positive) first falls below AREACUT; NaN if the region q > 0 is already smaller.'''
    pos = qs > 0.
    if area[pos].sum() < AREACUT:
        return np.nan
    tail = np.sum(area) - np.cumsum(area)          # area of q > qs[j] (ties aside)
    j = int(np.argmax(pos & (tail < AREACUT)))
    return qs[j]


def _q_area_single_time(r, q, thetalb, thlev, thlevh, lats):
    '''q_area (dict by pole) for the north pole (q > c) and the south pole (q < -c) on every
    level: the PV magnitude whose contour encloses AREACUT (_q_area_pole).'''
    nlat, nlon = thetalb.shape
    lbox = np.broadcast_to(_get_box_area_any_order(lats, nlon)[:, None], (nlat, nlon))
    out = {'nh': np.full(len(thlev), np.nan), 'sh': np.full(len(thlev), np.nan)}
    for m in range(len(thlev)):
        if not np.isfinite(q[m]).any():
            continue
        qs, area, _ = _sorted_level(r, q, thetalb, thlev, thlevh, lbox, m)
        out['nh'][m] = _q_area_pole(qs, area)
        out['sh'][m] = _q_area_pole(-qs[::-1], area[::-1])
    return out


def _ground_coverage(thetalb, thlev, lats):
    '''f(theta) for each pole: the fraction of the hemisphere's area (lat >= 0 for 'nh', lat < 0
    for 'sh') where the lower-boundary theta is below the level theta, i.e. where the isentrope
    is above the ground. thetalb : (lat, lon).'''
    nlat, nlon = thetalb.shape
    lbox = np.broadcast_to(_get_box_area_any_order(lats, nlon)[:, None], (nlat, nlon))
    out = {}
    for hem, sel in (('nh', lats >= 0.), ('sh', lats < 0.)):
        t = thetalb[sel].ravel(); a = lbox[sel].ravel()
        o = np.argsort(t)
        cum = np.concatenate([[0.], np.cumsum(a[o])]) / a.sum()
        out[hem] = cum[np.searchsorted(t[o], thlev, side='left')]
    return out


def get_smooth_pvcut(q_area, coverage, qc_bottom=QC_BOTTOM, qc_smooth=3.):
    '''
    The PV cut q_c(theta) (magnitude, SI) for one pole, on levels ordered from the lowest theta:

      log q_c = (1 - w) log qc_bottom + w log q_area_s,   w = 3 f^2 - 2 f^3,

    with f = coverage, the fraction of the pole's hemisphere where the isentrope is above the
    ground (_ground_coverage), and q_area_s the PV whose contour encloses AREACUT (q_area),
    interpolated in log across the levels where it is undefined (constant beyond the ends) and
    smoothed in log with a Gaussian of width qc_smooth levels. q_c is qc_bottom where the isentrope
    is underground over the whole hemisphere and q_area_s where it is above the ground everywhere,
    and leaves both with zero slope in f.
    '''
    x = np.log(np.asarray(q_area, dtype=np.float64))  # NaN where q_area is undefined
    ok = np.isfinite(x)
    if not ok.any():
        return np.full(len(x), qc_bottom)
    k = np.arange(len(x))
    x = np.interp(k, k[ok], x[ok])
    if qc_smooth > 0:
        x = gaussian_filter1d(x, qc_smooth, mode='nearest')
    xi = np.clip(np.asarray(coverage, dtype=np.float64), 0., 1.)
    w = 3. * xi**2 - 2 * xi**3
    return np.exp((1. - w) * np.log(qc_bottom) + w * x)


def _equal_mass_contours(qs, wm, qcut, n_bins):
    '''
    Contours 0 = c_0 < c_1 < ... < c_nb for one pole (qs ascending, this pole's PV taken positive,
    wm the mass weights), and nb, the number of bins used: c_nb is the cut, or the largest PV if
    the cut is not below it, and c_1..c_(nb-1) split the mass with 0 < q <= c_nb into nb equal parts
    (to within one grid cell: each contour is the PV of a grid point). Contours are nudged apart
    where several fall on the same point, so they are strictly increasing.

    Without a cut nb = n_bins. With a cut, the air beyond it joins the last bin (_cut_at_contour),
    and nb = max(1, round(f n_bins)), f being the fraction of the positive-PV mass at or below the
    cut: the bins below the cut hold about 1/n_bins of that mass each, as without a cut, rather
    than (nearly) nothing where most of the air is beyond the cut. With nb = 1 the level is one
    bin, PV 0 to the cut, holding all the positive-PV air and its circulation.
    Returns c of length n_bins + 1, with c[nb:] = c_nb (contours past nb duplicate the cut, so
    their integrals are those beyond it, which the cut empties), and nb.
    '''
    pos = qs > 0.
    qp, mp = qs[pos], wm[pos]
    c = np.zeros(n_bins + 1)
    if qp.size == 0:
        top = qcut if np.isfinite(qcut) else 1e-12
        return np.linspace(0., top, n_bins + 1), n_bins
    cut = qcut < qp[-1]
    top = qcut if cut else qp[-1]
    sel = qp <= top
    qq, cm = qp[sel], np.cumsum(mp[sel])
    nb = n_bins
    if cut:
        mtot = np.sum(mp)
        frac = cm[-1] / mtot if (cm.size > 0 and mtot > 0.) else 0.
        nb = int(min(n_bins, max(1, np.round(frac * n_bins))))
    c[nb:] = top
    if cm.size > 0 and cm[-1] > 0.:
        k = np.searchsorted(cm, cm[-1] * np.arange(1, nb) / nb, side='left')
        c[1:nb] = qq[np.minimum(k, cm.size - 1)]
    else:
        c[1:nb] = np.linspace(0., top, nb + 1)[1:nb]
    for j in range(1, nb):
        c[j] = max(c[j], np.nextafter(c[j - 1], np.inf))
    for j in range(nb - 1, 0, -1):
        c[j] = min(c[j], np.nextafter(c[j + 1], -np.inf))
    return c, nb


def _equal_mass_levels(r, q, thetalb, thlev, thlevh, lats, qc_nh, qc_sh, n_bins):
    '''(2 n_bins + 1, thlev) contour PVs, each column ascending: -c^S_n .. -c^S_1, 0, c^N_1 .. c^N_n,
    with c^N, c^S the equal-mass contours of the north and south poles (_equal_mass_contours), and
    {'nh': nb^N, 'sh': nb^S}, the number of bins used on each level.'''
    nlat, nlon = thetalb.shape
    lbox = np.broadcast_to(_get_box_area_any_order(lats, nlon)[:, None], (nlat, nlon))
    pv2d = np.empty((2 * n_bins + 1, len(thlev)))
    nb = {hem: np.full(len(thlev), n_bins, dtype=int) for hem in ('nh', 'sh')}
    for m in range(len(thlev)):
        if np.isfinite(q[m]).any():
            qs, _, wm = _sorted_level(r, q, thetalb, thlev, thlevh, lbox, m)
            cn, nb['nh'][m] = _equal_mass_contours(qs, wm, qc_nh[m], n_bins)
            cs, nb['sh'][m] = _equal_mass_contours(-qs[::-1], wm[::-1], qc_sh[m], n_bins)
        else:
            cn = np.linspace(0., 1e-12, n_bins + 1)
            cs = cn
        pv2d[:, m] = np.concatenate([-cs[:0:-1], cn])
    return pv2d, nb


def _fixed_levels(q, pvlevs):
    '''As _equal_mass_levels, for the same contours pvlevs (ascending from 0) on every level; the
    counts are the contours above 0 that are below the level's PV extreme (the non-empty ones).'''
    pv2d = np.tile(np.concatenate([-pvlevs[:0:-1], pvlevs])[:, None], (1, len(q)))
    nb = {hem: np.zeros(len(q), dtype=int) for hem in ('nh', 'sh')}
    for m in range(len(q)):
        qv = q[m][np.isfinite(q[m])]
        if qv.size:
            nb['nh'][m] = np.sum(pvlevs[1:] < qv.max())
            nb['sh'][m] = np.sum(pvlevs[1:] < -qv.min())
    return pv2d, nb


def _cut_both_hemispheres(res, pvlev2d, lait2pv, qc_nh, qc_sh, nb_nh, nb_sh, Omega=OMEGA):
    '''
    The cut at q_c on every level, for both poles, in place: contour nb of each pole (nb_nh/nb_sh,
    the bins used) is q_c wherever q_c is below that pole's PV extreme, and the cut is applied
    there (_cut_at_contour), emptying it and the unused contours beyond -- the air beyond q_c joins
    the last bin with the circulation of uniform PV q_c, and the excess circulation goes to the
    region between PV 0 and the first contour.
    '''
    cut = lambda area, mass, circ, pv, k, lp: _cut_at_contour(
        area, mass, circ, pv, k, np.arange(k, len(area)), lp, Omega=Omega)
    npv, nth = pvlev2d.shape
    i0 = (npv - 1) // 2
    qmax_raw = res['qmaxth'].copy()
    qmin_raw = res['qminth'].copy()
    for hem in ('nh', 'sh'):
        res['pvcap_' + hem] = np.full(nth, np.nan)
    for m in range(nth):
        if not np.isfinite(qmax_raw[m]):
            continue
        res['pvcap_nh'][m], res['pvcap_sh'][m] = qc_nh[m], qc_sh[m]
        if qc_nh[m] < qmax_raw[m]:
            area = res['bsarea'][i0:, m].copy()
            mass = res['bsmass'][i0:, m].copy()
            circ = res['bscirc'][i0:, m].copy()
            cut(area, mass, circ, pvlev2d[i0:, m], int(nb_nh[m]), lait2pv[m])
            res['bsarea'][i0:, m] = area
            res['bsmass'][i0:, m] = mass
            res['bscirc'][i0:, m] = circ
            res['qmaxth'][m] = qc_nh[m]
            res['qminth'][m] = min(res['qminth'][m], qc_nh[m])
            res['spike_chopped_nh'][m] = 1.
        if qc_sh[m] < -qmin_raw[m]:
            area, mass, circ = _mirror_south(res, m, i0)
            pvmag = -pvlev2d[i0::-1, m]
            cut(area, mass, circ, pvmag, int(nb_sh[m]), lait2pv[m])
            sl = slice(i0, None, -1)
            res['bsarea'][sl, m] = res['qtot_area'][m] - area
            res['bsmass'][sl, m] = res['qtot_mass'][m] - mass
            res['bscirc'][sl, m] = res['qtot_circ'][m] + circ
            res['qminth'][m] = -qc_sh[m]
            res['qmaxth'][m] = max(res['qmaxth'][m], -qc_sh[m])
            res['spike_chopped_sh'][m] = 1.
