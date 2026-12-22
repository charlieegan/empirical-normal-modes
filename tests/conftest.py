'''
Shared fixtures: one IGCM life-cycle time (LC2, mirrored to the sphere) and one TRADV ERA time,
read from the raw data on /storage and taken through the default pipeline

    enm.io (read) -> enm.interpolation.apply_isentropic_interpolation -> enm.integrals.get_bgs_input

Tests that need the data are skipped where it is not available. The directories can be set with
the environment variables LC_DIR (as in enm.io.igcm_lifecycles) and TRADV_DIR.
'''
import contextlib
import io
import os

import numpy as np
import pytest
import xarray as xr

import enm
from enm.io import read_lc_tradv
from enm.io.igcm_lifecycles import LC_DIR
from enm.io.legacy_tradv import read_tradv, to_current_repo_format
from enm.interpolation import apply_isentropic_interpolation
from enm.integrals import get_bgs_input

TRADV_DIR = os.environ.get('TRADV_DIR', '/storage/research/diamet/swrmethn/inv3/tradv/diag_2009')
LC_EXP, LC_DATE = 'lc2', 2001010000
ERA_DATE = 2010012218
N_SUB = 8   # PCHIP sublayers: fewer than the default 32, for speed


def quiet(f, *args, **kwargs):
    '''f(*args, **kwargs) without its printed mass checks.'''
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*args, **kwargs)


def mirror_to_sphere(ds):
    '''Full sphere from northern-hemisphere data, assuming hemispheric symmetry: the south is the
    north with latitude, v and PV changed in sign (as in figures_scripts/lifecycles).'''
    south = ds.isel(latitude=slice(None, None, -1))
    south = south.assign_coords(latitude=-south.latitude.values)
    for name in ('v', 'pv'):
        if name in south:
            south[name] = -south[name]
    return xr.concat([ds, south], dim='latitude', data_vars='minimal', coords='minimal',
                     compat='override')


def _need(*paths):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        pytest.skip(f'data not available: {missing[0]}')


@pytest.fixture(scope='session')
def pp():
    return enm.get_physical_params()


@pytest.fixture(scope='session')
def lc_raw(pp):
    '''read_lc_tradv output (northern hemisphere, one 60-degree sector).'''
    _need(f'{LC_DIR}/{LC_EXP}head{LC_DATE}', f'{LC_DIR}/{LC_EXP}out{LC_DATE}')
    return read_lc_tradv(LC_EXP, LC_DATE, physical_params=pp)


@pytest.fixture(scope='session')
def lc_input(lc_raw):
    '''(ds_int, ds_surf) for apply_isentropic_interpolation, on the whole sphere.'''
    return to_current_repo_format(mirror_to_sphere(lc_raw))


@pytest.fixture(scope='session')
def lc_der(lc_input, pp):
    '''Default interpolation (sorted, PCHIP).'''
    return quiet(apply_isentropic_interpolation, *lc_input, exp_type='IGCM', physical_params=pp,
                 n_sub=N_SUB)


@pytest.fixture(scope='session')
def lc_der_linear(lc_input, pp):
    return quiet(apply_isentropic_interpolation, *lc_input, exp_type='IGCM', physical_params=pp,
                 vertical='linear')


@pytest.fixture(scope='session')
def era_raw(pp):
    '''read_tradv output for one ERA time (60 model levels, N128 Gaussian grid).'''
    head, data = f'{TRADV_DIR}/dihead{ERA_DATE}', f'{TRADV_DIR}/diout{ERA_DATE}'
    _need(head, data)
    return read_tradv(head, data, date=ERA_DATE, physical_params=pp)


@pytest.fixture(scope='session')
def era_input(era_raw):
    return to_current_repo_format(era_raw)


@pytest.fixture(scope='session')
def era_der(era_input, pp):
    return quiet(apply_isentropic_interpolation, *era_input, exp_type='ERA5', physical_params=pp,
                 n_sub=N_SUB)


@pytest.fixture(scope='session', params=['lc', 'era'])
def der(request):
    '''The default interpolation of each data set.'''
    return request.getfixturevalue(f'{request.param}_der')


@pytest.fixture(scope='session')
def integrals(der):
    '''get_bgs_input with four settings: the default (cut, low_pv='hemisphere'), low_pv='contours',
    cut=False, and both.'''
    run = lambda **kw: quiet(get_bgs_input, der, **kw)
    return {'default': run(), 'contours': run(low_pv='contours'), 'nocut': run(cut=False),
            'nocut_contours': run(cut=False, low_pv='contours'), 'der': der}


def above_ground(ds, der):
    '''Levels of the integrals ds that are above the ground everywhere.'''
    return ds.thlev.values > float(der.thetalb.max())


def i0(ds):
    '''Index of the PV-0 contour along pvlev.'''
    return int(ds.attrs['n_bins'])


np.seterr(invalid='ignore', divide='ignore')
