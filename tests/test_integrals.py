'''enm.integrals.get_bgs_input on the default interpolation of LC2 and ERA (the `integrals`
fixture of conftest): the equal-mass PV contours, the PV cut and the low-PV (hemisphere)
treatment, with cut=False and low_pv='contours' as the alternatives in use.'''
import numpy as np
import pytest

from enm.integrals import get_bgs_input
from enm.integrals import isentropic_integrals as ii
from enm.integrals._constants import _get_box_area_any_order
from conftest import above_ground, i0, quiet

SETTINGS = ('default', 'contours', 'nocut', 'nocut_contours')


def test_output(integrals):
    '''Default settings, dimensions, ordering and the attributes DataLoader reads.'''
    ds, der = integrals['default'], integrals['der']
    nlat = der.sizes['latitude']
    assert ds.attrs['n_bins'] == max(np.sum(der.latitude.values > 0), np.sum(der.latitude.values < 0))
    assert ds.attrs['low_pv'] == 'hemisphere' and ds.attrs['cut'] == 1
    assert ds.sizes['pvlev'] == 2 * ds.attrs['n_bins'] + 1 and ds.sizes['latitude'] == nlat
    assert np.all(np.diff(ds.thlev) < 0)                           # top -> bottom
    for k, v in der.attrs.items():
        if k.startswith('physical_params_'):
            assert ds.attrs[k] == v
    for name in ds.variables:
        assert 'long_name' in ds[name].attrs


@pytest.mark.parametrize('setting', SETTINGS)
def test_contours_nested(integrals, setting):
    '''Area and mass of q > c never grow outward (pvlev up), are never negative, and the lowest
    entry holds the mass of the whole layer above the ground.'''
    ds = integrals[setting]
    m, a = ds.bsmass.values[0], ds.bsarea.values[0]
    assert np.all(np.diff(m, axis=0) <= 1e-12 * m[0]) and m.min() >= 0
    assert np.all(np.diff(a, axis=0) <= 1e-15) and a.min() >= 0
    ok = ds.psmass.values[0] > 0
    assert np.allclose(m[0, ok], ds.psmass.values[0, ok], rtol=1e-12)


def test_cut_conserves(integrals):
    '''The cut and the low-PV treatment move circulation between contours but keep each level's
    mass and circulation (the whole-layer entry).'''
    ref = integrals['nocut_contours']
    for setting in ('default', 'contours', 'nocut'):
        for v in ('bsmass', 'bscirc', 'bsarea'):
            assert np.array_equal(integrals[setting][v].values[0, 0], ref[v].values[0, 0])


def test_no_cut(integrals):
    '''cut=False: no q_c, nothing cut, and every bin used.'''
    ds = integrals['nocut']
    assert ds.attrs['cut'] == 0
    air = ds.psmass.values[0] > 0                      # levels with no air have no q_c (NaN)
    for hem in ('nh', 'sh'):
        assert np.isinf(ds[f'pvcap_{hem}'].values[0, air]).all()
        assert not ds[f'spike_chopped_{hem}'].any()
        assert (ds[f'n_bins_{hem}'] == ds.attrs['n_bins']).all()


def test_cut(integrals):
    '''cut=True: q_c is finite and positive, the contour PVs do not exceed it, and the unused
    contours beyond it are empty.'''
    ds = integrals['default']
    n, nb = i0(ds), ds.n_bins_nh.values[0].astype(int)
    pv, m = ds.pvlev_th.values[0], ds.bsmass.values[0]
    assert ds.spike_chopped_nh.any() and ds.spike_chopped_sh.any()
    air = ds.psmass.values[0] > 0
    for hem, sl, sign in (('nh', slice(n, None), 1.), ('sh', slice(None, n), -1.)):
        cap = ds[f'pvcap_{hem}'].values[0, air]
        assert np.all(np.isfinite(cap)) and np.all(cap > 0)
        assert np.nanmax(sign * pv[sl][:, air] - cap[None]) <= 0.
    for k in range(ds.sizes['thlev']):
        assert np.isnan(pv[n + nb[k] + 1:, k]).all() and np.all(m[n + nb[k] + 1:, k] == 0.)
        assert np.isfinite(pv[n:n + nb[k] + 1, k]).all()


def test_equal_mass_bins(integrals):
    '''Without the cut, the north-pole bins between PV 0 and the largest PV hold equal mass, to
    within the mass of one grid cell at each of the two contours.'''
    ds, der = integrals['nocut_contours'], integrals['der']
    n = i0(ds)
    m = ds.bsmass.values[0]
    r, tlb = der.r.values[0], der.thetalb.values[0]
    th = der.thlev.values
    q, _ = ii._fill_missing_rows(der.zeta.values, der.q.values, der.r.values, der.lait2pv.values)
    q = q[0]
    lbox = np.broadcast_to(_get_box_area_any_order(der.latitude.values, der.sizes['longitude'])[:, None],
                           tlb.shape)
    thh = ii._get_half_levels(th)
    for k in range(len(th)):
        kd = len(th) - 1 - k                                   # the integrals run top -> bottom
        if not np.isfinite(q[kd]).any():
            continue
        qs, _, wm = ii._sorted_level(r, q, tlb, th, thh, lbox, kd)
        bins = m[n:2 * n, k] - m[n + 1:, k]
        cell = wm[qs > 0].max()
        assert np.abs(bins - bins.sum() / n).max() <= 2 * cell * (1 + 1e-9)


def test_low_pv_hemisphere(integrals):
    '''Default low_pv='hemisphere', on the levels above the ground everywhere: the PV-0 contour is
    the northern hemisphere, no other contour encloses more circulation, and the north-pole
    (south-pole) contours enclose no more (no less) area than the hemisphere.'''
    ds, der = integrals['default'], integrals['der']
    n, up = i0(ds), above_ground(integrals['default'], der)
    assert up.sum() > 10
    a, c = ds.bsarea.values[0][:, up], ds.bscirc.values[0][:, up]
    assert np.allclose(a[n], 0.5, rtol=0, atol=1e-12)          # no row on the equator
    hem_circ = c[n]
    assert np.all(np.delete(c, n, axis=0) <= hem_circ + 1e-12 * np.abs(hem_circ))
    assert np.all(a[n + 1:] <= 0.5 + 1e-12) and np.all(a[:n] >= 0.5 - 1e-12)


def test_low_pv_contours_differ_only_near_pv0(integrals):
    '''low_pv='contours' and 'hemisphere' agree on the levels that reach the ground and, above
    the ground, everywhere but on one block of contours around PV 0.'''
    a, b, der = integrals['default'], integrals['contours'], integrals['der']
    n, up = i0(a), above_ground(a, der)
    differ = np.zeros(a.bscirc.shape[1:], bool)
    for v in ('bsarea', 'bsmass', 'bscirc'):
        differ |= a[v].values[0] != b[v].values[0]
    assert not differ[:, ~up].any()
    for k in np.flatnonzero(up):
        idx = np.flatnonzero(differ[:, k])
        if idx.size:
            assert idx.min() <= n <= idx.max() and idx.size == idx.max() - idx.min() + 1


@pytest.mark.parametrize('kw', [dict(pvlevs=[0., 1e-6, 2e-6]),               # needs cut=False
                                dict(cut=False, pvlevs=[1e-6, 2e-6]),         # must start at 0
                                dict(low_pv='foo'), dict(n_bins=1)])
def test_bad_arguments(lc_der, kw):
    with pytest.raises(ValueError):
        quiet(get_bgs_input, lc_der, **kw)


def test_needs_both_hemispheres(lc_der):
    with pytest.raises(ValueError):
        get_bgs_input(lc_der.sel(latitude=slice(90, 0)))
