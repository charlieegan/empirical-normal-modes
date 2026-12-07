'''Physical constants shared by every step of the background-state calculation.

A run defines one dictionary, physical_params, at the start and passes it to the data readers,
the isentropic interpolation and the mass and circulation integrals, and from there (via the
integrals' netCDF attributes, or directly) to atmosphere_bgs.DataLoader, which builds the OT
solver's PhysicalParameters (pp) from it. The defaults are the values used by the IDL code and
must stay identical to atmosphere_bgs.physical_params.DEFAULT_PHYSICAL_PARAMS (the two packages
do not depend on each other, so each keeps a copy).

Keys:
    a     - Earth radius [m]
    Omega - Earth angular velocity [rad/s]
    g     - gravitational acceleration [m/s^2]
    rdgas - gas constant for dry air [J/kg/K]
    kappa - rdgas/cp
    cp    - specific heat capacity at constant pressure [J/kg/K] (default rdgas/kappa)
    p00   - reference pressure [Pa]: of potential temperature, and in the OT cost function
    H     - scale height [m] of the pseudo-height -H*log(p/p00) used in post-processing

Usage:
    physical_params = enm.get_physical_params()            # defaults
    physical_params = enm.get_physical_params(p00=101325.) # with changes
'''
import warnings
import numpy as np

DEFAULT_PHYSICAL_PARAMS = dict(a=6371299., Omega=7.292e-5, g=9.80665, rdgas=287., kappa=2./7.,
                               cp=287./(2./7.), p00=1.e5, H=6500.)

ATTR_PREFIX = 'physical_params_'


def get_physical_params(physical_params=None, **overrides):
    '''Full, checked physical_params dictionary.

    physical_params - dict of (some of) the keys of DEFAULT_PHYSICAL_PARAMS, or None; missing
                      keys take the default values. cp, if not given, is rdgas/kappa.
    overrides       - individual values, applied after physical_params (None values ignored).
    '''
    given = dict(physical_params or {})
    overrides = {k: v for k, v in overrides.items() if v is not None}
    if overrides and 'cp' in given and 'cp' not in overrides and \
            ('rdgas' in overrides or 'kappa' in overrides):
        given.pop('cp') # re-derive cp from the overridden rdgas/kappa
    given.update(overrides)
    unknown = set(given) - set(DEFAULT_PHYSICAL_PARAMS)
    if unknown:
        raise KeyError(f'Unknown physical parameter(s) {sorted(unknown)}; '
                       f'allowed: {sorted(DEFAULT_PHYSICAL_PARAMS)}')
    params = {k: float(given.get(k, v)) for k, v in DEFAULT_PHYSICAL_PARAMS.items()}
    if 'cp' not in given:
        params['cp'] = params['rdgas']/params['kappa']
    elif not np.isclose(params['cp'], params['rdgas']/params['kappa'], rtol=1e-10, atol=0):
        warnings.warn(f"cp = {params['cp']} differs from rdgas/kappa = "
                      f"{params['rdgas']/params['kappa']}", RuntimeWarning)
    return params


def to_attrs(physical_params):
    '''physical_params as netCDF global attributes (physical_params_<key>).'''
    return {ATTR_PREFIX + k: float(v) for k, v in get_physical_params(physical_params).items()}


def from_attrs(attrs):
    '''physical_params stored in netCDF attributes by to_attrs, or None if there are none.'''
    found = {k[len(ATTR_PREFIX):]: float(v) for k, v in dict(attrs).items()
             if k.startswith(ATTR_PREFIX)}
    return get_physical_params(found) if found else None


def check_consistent(params_a, params_b, name_a='physical_params', name_b='input data'):
    '''Raise a ValueError if two physical_params dictionaries disagree.'''
    a, b = get_physical_params(params_a), get_physical_params(params_b)
    diff = {k: (a[k], b[k]) for k in a if not np.isclose(a[k], b[k], rtol=1e-12, atol=0)}
    if diff:
        raise ValueError(f'{name_a} and {name_b} use different physical constants: ' +
                         ', '.join(f'{k}: {va} vs {vb}' for k, (va, vb) in diff.items()))


def resolve(physical_params=None, attrs=None, name='input data', **overrides):
    '''The dictionary a step should use, given physical_params as an argument (plus individual
    overrides) and possibly also stored in its input's attributes: the argument with the
    overrides if any are given (and then checked against the attributes), else the attributes,
    else the defaults.'''
    stored = from_attrs(attrs) if attrs is not None else None
    if physical_params is not None or any(v is not None for v in overrides.values()):
        base = physical_params if physical_params is not None else stored
        params = get_physical_params(base, **overrides)
        if stored is not None:
            check_consistent(params, stored, 'physical_params', name)
        return params
    return stored if stored is not None else get_physical_params()
