import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import os
import atmosphere_bgs

from enm.io.legacy_tradv import read_tradv, to_current_repo_format
from enm.interpolation import _get_lait2pv
from enm.legacy import apply_isentropic_interpolation_idl
from enm.legacy import get_bgs_input_idl

from mpl_toolkits.axes_grid1 import make_axes_locatable

from scipy.io import readsav

'''Test integral computation'''

###############################
# Get integrals

def get_idl_py_integrals():
    '''Returns input for BGS computed using IDL-interpolated 3-d variables and Python-integration routine'''
    HERE = os.path.dirname(os.path.abspath(__file__))
    HEAD = os.path.join(os.path.dirname(HERE.rstrip(os.sep)),'interpolation')
    print(HEAD)
    IDL_SAV_PATH = os.path.join(HEAD, "idl_output_2010022218.sav")

    if not os.path.exists(IDL_SAV_PATH):
        raise FileNotFoundError(f"IDL output not found: {IDL_SAV_PATH}")

    idl = readsav(IDL_SAV_PATH)

    idl['r'] = idl.pop('denth')
    idl['zeta_unmod'] = idl.pop('zetath')
    idl['zeta'] = idl.pop('zetamod')
    idl['q'] = idl.pop('qth')

    lait2pv = _get_lait2pv(idl['thlev'],thref=380.,exp_type='ERA5')

    # Convert IDL interpolated 3d variables into xarray dataset that is used as input to get_bgs_input
    ds_der = xr.Dataset(
            data_vars={
                'r' : (('time','thlev','latitude','longitude'), idl['r'][None,...]),
                'zeta' : (('time','thlev','latitude','longitude'), idl['zeta'][None,...]),
                'q' : (('time','thlev','latitude','longitude'), idl['q'][None,...]),
                'ptop' : (('time','latitude','longitude'), idl['ptop'][None,...]),
                'lait2pv' : (('thlev',), lait2pv),
                'thetalb' : (('time','latitude','longitude'),idl['thetalb'][None,...]),
                'mmed' : (('time'),np.array([35])),
            },
            coords={
                'time' : np.arange(1),
                'thlev' : idl['thlev'],
                'latitude' : idl['latitude'],
                'longitude' : idl['longitude'],
            },
        )
        
    return get_bgs_input_idl(ds_der, thref=380., nlat_wa=None,exp_type='ERA5')
    
def get_idl_idl_integrals():
    '''Returns input for BGS computed using full IDL routine'''
    data_type = 'ERA5'
    date = '201001'
    time = '2218'
    dtime = date+time

    idl_path = f'/storage/research/s2senm/wd914288/ENM_data/step2_integrals/2010/nbs/bs_diout{dtime}'

    if 'lc' in data_type:
        filepath = '/storage/research/diamet/swrmethn/inv3/tradv/LC/wadiag_highres/'
        filename = 'bs_'+data_type+dtime
        p00 = 1e+5
        pmin = 10
        ot_tol = 1e-4
    elif data_type == 'ERA5':
        filepath = f'/storage/research/s2senm/wd914288/ENM_data/step2_integrals/{date[:4]}/nbs/'    
        filename = 'bs_diout'+dtime
        p00 = None
        pmin = 1
        ot_tol = 1e-4

    input_data = atmosphere_bgs.DataLoader(filepath+filename,p00=1e+5,load_all=True,pmin=10,mode='legacy')
    idl_idl_integrals = input_data.data_dict

    ## rename and reshape variables
    nthlev = len(idl_idl_integrals['thlev'])
    npvlev = len(idl_idl_integrals['pvlev'])

    def vec_to_arr(vec):
        return np.reshape(vec,(nthlev, npvlev)).T

    idl_idl_integrals['bsmass'] = vec_to_arr(idl_idl_integrals.pop('bsmass'))
    idl_idl_integrals['bscirc'] = vec_to_arr(idl_idl_integrals.pop('bscirc'))
    idl_idl_integrals['pvmaxth'] = idl_idl_integrals.pop('pvmaxth')
    idl_idl_integrals['pzon'] = idl_idl_integrals.pop('pzon')
    return idl_idl_integrals

def get_py_py_integrals():
    '''Returns input for BGS computed using full Python routine'''
    date = '201001'
    time = '2218'
    dtime = date+time
    
    HEAD_PATH = f"/storage/research/diamet/swrmethn/inv3/tradv/diag_2009/dihead{dtime}"
    DATA_PATH = f"/storage/research/diamet/swrmethn/inv3/tradv/diag_2009/diout{dtime}"

    ds = read_tradv(HEAD_PATH, DATA_PATH)
    ds_int, ds_surf = to_current_repo_format(ds)
    ds_der = apply_isentropic_interpolation_idl(ds_int, ds_surf, exp_type="ERA5")

    ## Compute integrals etc.
    return get_bgs_input_idl(ds_der, thref=380., nlat_wa=None,exp_type='ERA5')

ipi = get_idl_py_integrals()
iii = get_idl_idl_integrals()
ppi = get_py_py_integrals()

##########################################################
# Compare
plot_figs = True

def colorbar(im, ax):
    """Colorbar matched to the height of im's axes, regardless of the image's aspect ratio
    (plt.colorbar(im, ax=ax) sizes off the full axes bounding box, not the image extent, so it
    comes out oversized whenever imshow's own aspect makes the image shorter than its axes)."""
    cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
    return plt.colorbar(im, cax=cax)

def _as_native_float_array(arr):
    arr = np.asarray(arr)
    if arr.dtype.kind not in 'fc':
        arr = arr.astype(np.float64, copy=False)
    if arr.dtype.byteorder not in ('=', '|'):
        arr = arr.astype(arr.dtype.newbyteorder('='), copy=False)
    return arr.astype(np.float64, copy=False)


def compare(name, arr0, arr1, rtol=1e-2, atol=0):
    if arr0 is None:
        print(f"[{name}] SKIPPED -- not found in IDL output")
        return
    if arr1 is None:
        print(f"[{name}] SKIPPED -- not found in Python output")
        return
    arr0 = _as_native_float_array(arr0)
    arr1 = _as_native_float_array(arr1)
    if arr0.shape != arr1.shape:
        print(f"[{name}] SHAPE MISMATCH: idl={arr0.shape} python={arr1.shape}")
        return
    diff = arr1 - arr0
    finite = np.isfinite(diff)
    if not finite.any():
        print(f"[{name}] no finite values to compare")
        return
    diff = diff[finite]
    close = np.isclose(arr1, arr0, rtol=rtol, atol=atol, equal_nan=True)
    frac_close = close[finite].mean()
    print(f"[{name}] shape={arr0.shape}  max|diff|={np.abs(diff).max():.6g}  "
          f"mean|diff|={np.abs(diff).mean():.6g}  "
          f"fraction within rtol={rtol:g}: {frac_close:.4%}")
    
var_names = ['thlev','pvlev','bscirc','bsmass','pvmaxth','pzon','lait2pv']

integrals = [iii,ppi,ipi]
combs = [[0,1],[0,2],[1,2]]
titles = ['IDL','Python','Mix']

for comb in combs:
    tts = [titles[comb[0]],titles[comb[1]]]
    its = [integrals[comb[0]],integrals[comb[1]]]
        
    for var_name in var_names:
        its0 = its[0]
        its1 = its[1]
        var0 = np.squeeze(its0[var_name])
        var1 = np.squeeze(its1[var_name])
        
        compare(var_name, var0, var1, rtol=1e-2,atol=0)
        
        if plot_figs:
            if var_name in ['bscirc','bsmass']:

                if var_name == 'bsmass':
                    var0 = np.log10(var0)
                    var1 = np.log10(var1)

                var0 = _as_native_float_array(var0)
                var1 = _as_native_float_array(var1)

                fig, ax = plt.subplots(1,3,dpi=400,figsize=(12,4),layout='tight')        
                im0 = ax[0].contourf(its0['pvlev'],its0['thlev'],var0.T,cmap='coolwarm')
                ax[0].set_title(tts[0]+' '+var_name)
                colorbar(im0,ax[0])
                
                im0 = ax[1].contourf(its1['pvlev'],its1['thlev'],var1.T,cmap='coolwarm')
                ax[1].set_title(tts[1]+' '+var_name)
                colorbar(im0,ax[1])
            
                log_rel_err = np.log10(np.abs(var0 - var1) / np.abs(var0))
                im2 = ax[2].contourf(its0['pvlev'],its0['thlev'],log_rel_err.T,cmap='coolwarm')
                ax[2].set_title(var_name+' log(relative error)')
                colorbar(im2,ax[2])
                
                for axk in ax:
                    axk.set_xlabel('PV')
                    axk.set_ylabel('theta')
                    