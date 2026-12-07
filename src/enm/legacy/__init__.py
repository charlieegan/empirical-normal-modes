'''
Legacy options that reproduce the IDL code (backwa_pvinv_nbs.pro).

    apply_isentropic_interpolation_idl : the IDL's interpolation -- density from the Montgomery
        potential and the polar lower-troposphere modification (method='montgomery',
        polar_modification=True in enm.interpolation.apply_isentropic_interpolation).
    get_bgs_input_idl : the NH-only integrals of the IDL's "bs_" files (isentropic_integrals_idl).
    get_bgs_input_full_sphere_idl : the full-sphere integrals with fixed PV levels and the IDL's
        near-pole PV-spike chop (idl_spike_chop) -- the "old implementation" baseline.

The defaults (enm.interpolation.apply_isentropic_interpolation, enm.integrals.get_bgs_input) sort
each column by theta, with no polar modification, and integrate over equal-mass PV bins capped at
a smooth PV cut q_c(theta).
'''

from ..interpolation.isentropic_interpolation import apply_isentropic_interpolation as _interp
from .isentropic_integrals_idl import get_bgs_input as get_bgs_input_idl
from .idl_spike_chop import get_bgs_input_full_sphere_idl, get_symmetric_PV_levels


def apply_isentropic_interpolation_idl(ds_int, ds_surf, **kwargs):
    '''enm.interpolation.apply_isentropic_interpolation with the IDL's method:
    method='montgomery', polar_modification=True. Other keyword arguments (exp_type,
    physical_params, zs, nbound, lmovelb, mumod, ...) are passed through.'''
    for key in ('method', 'polar_modification'):
        if key in kwargs:
            raise TypeError(f'apply_isentropic_interpolation_idl sets {key} itself')
    return _interp(ds_int, ds_surf, method='montgomery', polar_modification=True, **kwargs)


__all__ = ['apply_isentropic_interpolation_idl', 'get_bgs_input_idl',
           'get_bgs_input_full_sphere_idl', 'get_symmetric_PV_levels']
