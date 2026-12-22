'''Readers of the legacy TRADV files (enm.io.legacy_tradv, enm.io.igcm_lifecycles).'''
import numpy as np
import pytest

import enm
from enm.io import read_lc_tradv, tile_sector
from enm.io.legacy_tradv import read_tradv, to_current_repo_format

DIMS3 = ('time', 'model_level', 'latitude', 'longitude')


def _check_tradv(ds, pp):
    '''Fields, units and consistency common to every read_tradv Dataset.'''
    for name in ('theta', 't', 'u', 'v', 'p'):
        assert ds[name].dims == DIMS3
    assert ds.ps.dims == ('time', 'latitude', 'longitude')
    assert np.allclose(np.exp(ds.lnsp), ds.ps)
    # model levels run from the top down: pressure increases, and stays below the surface pressure
    assert (ds.p.diff('model_level') > 0).all()
    assert (ds.p.isel(model_level=-1) < ds.ps).all()
    p00 = ds.attrs['p00_Pa']
    t = ds.theta * (ds.p / p00) ** pp['kappa']
    assert np.allclose(ds.t, t, rtol=1e-5)
    assert 150. < float(ds.theta.min()) and float(ds.theta.max()) < 1e4
    assert ds.attrs['physical_params_a'] == pp['a']


def test_read_lc_tradv(lc_raw, pp):
    '''LC data: one 60-degree sector of the northern hemisphere, with its true longitudes.'''
    _check_tradv(lc_raw, pp)
    lon, lat = lc_raw.longitude.values, lc_raw.latitude.values
    assert lon[0] == 0. and lon[-1] < 60. and np.all(np.diff(lon) > 0)
    assert np.allclose(np.diff(lon), 60. / len(lon))
    assert np.all(lat > 0) and np.all(np.diff(lat) < 0)   # north -> south
    assert lc_raw.attrs['zonal_sector_deg'] == 60. and lc_raw.attrs['zonal_repeats'] == 6


def test_read_lc_tradv_unknown_experiment():
    with pytest.raises(ValueError):
        read_lc_tradv('lc3', 2001010000)


def test_read_tradv_era(era_raw, pp):
    '''TRADV ERA data: 60 model levels on the N128 Gaussian grid, whole sphere.'''
    _check_tradv(era_raw, pp)
    assert dict(era_raw.sizes)['model_level'] == 60
    assert era_raw.sizes['latitude'] == 256 and era_raw.sizes['longitude'] == 512
    lat = era_raw.latitude.values
    assert np.allclose(lat, -lat[::-1])


def test_read_tradv_needs_p00(era_raw):
    '''The stored theta is relative to 1e5 Pa: another p00 is refused.'''
    from conftest import TRADV_DIR, ERA_DATE
    pp = enm.get_physical_params({'p00': 1.01325e5})
    with pytest.raises(ValueError):
        read_tradv(f'{TRADV_DIR}/dihead{ERA_DATE}', f'{TRADV_DIR}/diout{ERA_DATE}', physical_params=pp)


def test_to_current_repo_format(era_raw):
    ds_int, ds_surf = to_current_repo_format(era_raw)
    assert set(ds_int.data_vars) == {'theta', 't', 'u', 'v', 'p'}
    assert ds_surf.lnsp.sizes['model_level'] == 1
    assert ds_int.attrs == era_raw.attrs


def test_tile_sector(lc_raw):
    '''Tiling the sector six times gives the whole circle, each copy identical.'''
    u = lc_raw.u.isel(model_level=10)
    full = tile_sector(lc_raw)
    nlon = lc_raw.sizes['longitude']
    assert full.sizes['longitude'] == 6 * nlon
    lon = full.longitude.values
    assert np.allclose(np.diff(lon), 60. / nlon) and lon[-1] < 360.
    for k in range(6):
        assert np.array_equal(full.u.isel(model_level=10, longitude=slice(k*nlon, (k+1)*nlon)).values, u.values)
    assert full.attrs == lc_raw.attrs
