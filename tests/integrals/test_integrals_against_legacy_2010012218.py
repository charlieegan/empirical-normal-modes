import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import os
import atmosphere_bgs

from enm.io.legacy_tradv import read_tradv, to_current_repo_format, read_tradv_orography
from enm.legacy import apply_isentropic_interpolation_idl
from enm.legacy import get_bgs_input_idl

from mpl_toolkits.axes_grid1 import make_axes_locatable


def colorbar(im, ax):
    """Colorbar matched to the height of im's axes, regardless of the image's aspect ratio
    (plt.colorbar(im, ax=ax) sizes off the full axes bounding box, not the image extent, so it
    comes out oversized whenever imshow's own aspect makes the image shorter than its axes)."""
    cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
    return plt.colorbar(im, cax=cax)


#################################################################################
plot_figs = True

# Read the input for the background state computation, generated using IDL code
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
idl = input_data.data_dict

## rename and reshape variables
#idl['pvlev'] = idl.pop('TRACER MIXING RATIO CONTOURS')
#idl['thlev'] = idl.pop('ISENTROPIC LEVELS')
#idl['lait2pv'] = idl.pop('FACTOR TO CONVERT FROM LAIT TO ERTEL PV')

nthlev = len(idl['thlev'])
npvlev = len(idl['pvlev'])

def vec_to_arr(vec):
    return np.reshape(vec,(nthlev, npvlev)).T

idl['bsmass'] = vec_to_arr(idl.pop('bsmass'))
idl['bscirc'] = vec_to_arr(idl.pop('bscirc'))
idl['pvmaxth'] = idl.pop('pvmaxth')
idl['pzon'] = idl.pop('pzon')

# Get the input for the background state computation, generated using python code
## Get the 3-d derived variables

HEAD_PATH = f"/storage/research/diamet/swrmethn/inv3/tradv/diag_2009/dihead{dtime}"
DATA_PATH = f"/storage/research/diamet/swrmethn/inv3/tradv/diag_2009/diout{dtime}"
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"mass_circ_era5_{dtime}.nc")

ds = read_tradv(HEAD_PATH, DATA_PATH)
ds_int, ds_surf = to_current_repo_format(ds)

# The 2010 legacy files were produced with backwa_pvinv_ERAI.pro settings: nbound=2, lmovelb=1 (lower
# boundary moved to zero geopotential using ERA-Interim orography) and the whole-shell fill for PV levels
# below the minimum ('shell'). The 2009 legacy files instead use the archived backwa_pvinv_nbs.pro settings
# (nbound=1, lmovelb=0, qsmall_fill='max'), i.e. the defaults.
OROG_PATH = '/storage/research/diamet/swrmethn/4sol/orogout_erainterim'
zs = read_tradv_orography(OROG_PATH, ds.sizes['latitude'], ds.sizes['longitude'])
ds_der = apply_isentropic_interpolation_idl(ds_int, ds_surf, exp_type="ERA5", nbound=2, lmovelb=True, zs=zs)

## Compute integrals etc.
py = get_bgs_input_idl(ds_der, thref=380., nlat_wa=None,exp_type='ERA5', qsmall_fill='shell')
py.to_netcdf(OUT_PATH)

# Compare outputs of IDL and python
def compare(name, idl_arr, py_arr, rtol=1e-2, atol=0):
    if idl_arr is None:
        print(f"[{name}] SKIPPED -- not found in IDL output")
        return
    if py_arr is None:
        print(f"[{name}] SKIPPED -- not found in Python output")
        return
    idl_arr = np.asarray(idl_arr, dtype=np.float64)
    py_arr = np.asarray(py_arr, dtype=np.float64)
    if idl_arr.shape != py_arr.shape:
        print(f"[{name}] SHAPE MISMATCH: idl={idl_arr.shape} python={py_arr.shape}")
        return
    diff = py_arr - idl_arr
    finite = np.isfinite(diff)
    if not finite.any():
        print(f"[{name}] no finite values to compare")
        return
    diff = diff[finite]
    close = np.isclose(py_arr, idl_arr, rtol=rtol, atol=atol, equal_nan=True)
    frac_close = close[finite].mean()
    print(f"[{name}] shape={idl_arr.shape}  max|diff|={np.abs(diff).max():.6g}  "
          f"mean|diff|={np.abs(diff).mean():.6g}  "
          f"fraction within rtol={rtol:g}: {frac_close:.4%}")
    
var_names = ['thlev','pvlev','bscirc','bsmass','pvmaxth','pzon','lait2pv']


for var_name in var_names:
    idl_var = idl[var_name]
    py_var = np.squeeze(py[var_name])
    
    compare(var_name, idl_var, py_var, rtol=1e-2,atol=0)
    
    if plot_figs:
        if var_name in ['bscirc','bsmass']:

            if var_name == 'bsmass':
                idl_var = np.log10(idl_var)
                py_var = np.log10(py_var)
            
            fig, ax = plt.subplots(1,3,dpi=400,figsize=(12,4),layout='tight')        
            im0 = ax[0].contourf(idl['pvlev'],idl['thlev'],idl_var.T,cmap='coolwarm')
            ax[0].set_title('IDL '+var_name)
            colorbar(im0,ax[0])
            
            im0 = ax[1].contourf(py['pvlev'],py['thlev'],py_var.T,cmap='coolwarm')
            ax[1].set_title('Python '+var_name)
            colorbar(im0,ax[1])
        
            log_rel_err = np.abs((idl_var-py_var))/np.abs(idl_var)
            py_max = py_var>idl_var
            im2 = ax[2].contourf(py['pvlev'],py['thlev'],py_max.T*log_rel_err.T,cmap='coolwarm')
            ax[2].set_title(var_name+' log(relative error)')
            colorbar(im2,ax[2])
            
            for axk in ax:
                axk.set_xlabel('PV')
                axk.set_ylabel('theta')
        

    