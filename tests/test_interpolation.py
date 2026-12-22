'''enm.interpolation.apply_isentropic_interpolation with its defaults (columns sorted by theta,
PCHIP in the vertical, no polar modification) and with vertical='linear'.'''
import numpy as np
import pytest

from enm.interpolation import apply_isentropic_interpolation
from enm.interpolation.isentropic_interpolation import _get_half_levels
from conftest import N_SUB, quiet


def column_mass(der, g):
    '''Mass per unit area of each column (time 0): the isentropic layers (the lowest one from the
    lower boundary thetalb to its upper half level, as in the integrals) plus the air above the
    top boundary, ptop/g.'''
    th = der.thlev.values
    thh = _get_half_levels(th)
    r, tlb = der.r.values[0], der.thetalb.values[0]
    mbot = np.searchsorted(th, tlb, side='left')
    lev = np.arange(len(th))[:, None, None]
    dth = np.where(lev > mbot, np.diff(thh)[:, None, None], 0.)
    dth = np.where(lev == mbot, (thh[1:][mbot] - tlb)[None], dth)
    return np.nansum(r * dth, axis=0) + der.ptop.values[0] / g


def level_mass(der):
    return np.nansum(der.r.values[0], axis=(1, 2))


def test_defaults(lc_der):
    '''The default vertical interpolation is PCHIP; the output records it and the constants.'''
    assert lc_der.attrs['vertical_interpolation'] == 'pchip'
    assert lc_der.attrs['n_sub'] == N_SUB
    assert 'physical_params_g' in lc_der.attrs
    assert not lc_der.polar_modified.any()
    for name in ('r', 'zeta', 'q'):
        assert lc_der[name].dims == ('time', 'thlev', 'latitude', 'longitude')
    assert np.all(np.diff(lc_der.thlev) > 0)


@pytest.mark.parametrize('name', ['lc_der', 'lc_der_linear', 'era_der'])
def test_column_mass(name, request, pp):
    '''Each column's mass is the model's, (p_s - 0)/g, to rounding, for PCHIP and linear.'''
    der = request.getfixturevalue(name)
    src = request.getfixturevalue('era_input' if name.startswith('era') else 'lc_input')
    ps = np.exp(src[1].lnsp.values[0, 0])
    err = column_mass(der, pp['g']) / (ps / pp['g']) - 1.
    assert np.abs(err).max() < 1e-12


@pytest.mark.parametrize('name', ['lc_der', 'lc_der_linear', 'era_der'])
def test_density_below_and_above_ground(name, request):
    '''r is NaN on the levels below each column's lower boundary and positive, with finite q, from
    the first level above it (the top level aside: a column whose top is below it has no air there).'''
    der = request.getfixturevalue(name)
    th, r, q = der.thlev.values, der.r.values[0], der.q.values[0]
    mbot = np.searchsorted(th, der.thetalb.values[0], side='left')
    lev = np.arange(len(th))[:, None, None]
    assert np.isnan(r[lev < mbot]).all()
    above = np.broadcast_to((lev >= mbot) & (lev < len(th) - 1), r.shape)
    assert np.all(r[above] > 0)
    assert np.isfinite(q[above]).all()
    assert not np.any(r[-1] <= 0)


def test_pchip_vs_linear(lc_der, lc_der_linear):
    '''PCHIP moves mass between isentropic levels, not between columns: the lower boundary is the
    same and the level masses differ only by the redistribution within model layers.'''
    assert np.array_equal(lc_der.thetalb.values, lc_der_linear.thetalb.values)
    rel = level_mass(lc_der) / level_mass(lc_der_linear) - 1.
    rel = rel[np.isfinite(rel)]
    assert 1e-4 < np.abs(rel).max() < 0.2


def test_pchip_converges_in_n_sub(lc_input, lc_der, pp):
    '''The PCHIP level masses with N_SUB sublayers are close to those with the default 32.'''
    der32 = quiet(apply_isentropic_interpolation, *lc_input, exp_type='IGCM', physical_params=pp)
    assert der32.attrs['n_sub'] == 32
    rel = level_mass(lc_der) / level_mass(der32) - 1.
    assert np.nanmax(np.abs(rel)) < 0.01


@pytest.mark.parametrize('kw', [dict(vertical='foo'), dict(method='montgomery', vertical='pchip')])
def test_bad_arguments(lc_input, pp, kw):
    with pytest.raises(ValueError):
        apply_isentropic_interpolation(*lc_input, exp_type='IGCM', physical_params=pp, **kw)
