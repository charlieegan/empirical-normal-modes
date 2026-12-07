import xarray as xr
import os

import atmosphere_bgs
import enm

import matplotlib.pyplot as plt
import numpy as np

from mpl_toolkits.axes_grid1 import make_axes_locatable

def colorbar(im, ax):
    """Colorbar matched to the height of im's axes, regardless of the image's aspect ratio
    (plt.colorbar(im, ax=ax) sizes off the full axes bounding box, not the image extent, so it
    comes out oversized whenever imshow's own aspect makes the image shorter than its axes)."""
    cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
    return plt.colorbar(im, cax=cax)

# 0. Define the simulation parameters
ot_tol = 1e-4       # tolerance for optimal transport problem
eps = 1e-3          # smoothing parameter, if None then set depending on data type later on
res = [2**8,2**8]   # resolution of gridded data in latitude and log(pressure)
p00 = 1e+5
pmin = 10

# 1. Load mass and circulation integrals and define input data for the background state computation
print('Loading input data')

base_dir = os.path.dirname(os.path.abspath(__file__))

date = '201001'
time = '2218'
dtime = date+time

input_datas = []
dss = []

for mode in ['legacy',None]:
    if mode == 'legacy':
        input_path = f'/storage/research/s2senm/wd914288/ENM_data/step2_integrals/2010/nbs/bs_diout{dtime}'
        output_path = os.path.join(base_dir, f"otbgs_era5_{dtime}_legacy.nc")
    else:
        input_path = os.path.join(base_dir, "..", "integrals", f"mass_circ_era5_{dtime}.nc")
        output_path = os.path.join(base_dir, f"otbgs_era5_{dtime}.nc")

    input_data = atmosphere_bgs.DataLoader(input_path,p00=p00,load_all=True,pmin=pmin,mode=mode)
    input_datas.append(input_data)
    
    # 2. Solve the optimal transport problem to get Laguerre diagram
    print('Solving optimal transport problem')
    solv = atmosphere_bgs.OTSolver(input_data)
    solv.ot_tol = ot_tol
    solv.get_bgs(verbose=True)

    # 3. Apply post processing steps to obtain gridded smooth solution in geophysical (s,p) and isentropic (lat,theta) coordinates
    print('Obtaining smooth gridded solution')
    bscirc = input_data.bscirc
    pvlevs = input_data.pvlevs
    thlevs = input_data.thlevs
    pvmaxth = input_data.data_dict['pvmaxth']   # previously 'MAX PV ON THETA LEVELS'
            
    mlm = atmosphere_bgs.PostProcessor(solv,bscirc,pvlevs,thlevs,pvmaxth,eps=eps,nb_type='Lag_cell_8',res=res,make_surface_adjustments=True)

    # 4. Put gridded data into an xarray Dataset
    print('Saving gridded data in netCDF format')

    data_dict = atmosphere_bgs.data_io.get_mlm_data_dict(mlm)
    ds = atmosphere_bgs.data_io.save_bgs_to_netCDF(data_dict,file_path=output_path)
    
    dss.append(ds)


# 5. Compare outputs of IDL and python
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


plot_figs = True

var_names = ['zonal_angular_momentum',
             'potential_temperature_field',
             'zonal_wind']

idl = dss[0]
py = dss[1]

for var_name in var_names:
    idl_var = idl[var_name].values
    py_var = py[var_name].values
    
    compare(var_name, idl_var, py_var, rtol=1e-1,atol=0)
    
    if plot_figs:
        ncontours = 20
                    
        fig, ax = plt.subplots(1,3,dpi=400,figsize=(12,4),layout='tight')        
        im0 = ax[0].contourf(idl['latitude'],idl['pressure'],idl_var.T,levels=ncontours,cmap='coolwarm')
        ax[0].set_title('IDL '+var_name)
        colorbar(im0,ax[0])
        
        im0 = ax[1].contourf(py['latitude'],py['pressure'],py_var.T,levels=ncontours,cmap='coolwarm')
        ax[1].set_title('Python '+var_name)
        colorbar(im0,ax[1])
    
        log_rel_err = np.log10(np.abs((idl_var-py_var))/np.abs(idl_var))
        im2 = ax[2].contourf(py['latitude'],py['pressure'],log_rel_err.T,levels=ncontours,cmap='coolwarm')
        ax[2].set_title(var_name+' log(relative error)')
        colorbar(im2,ax[2])
        
        if var_name == 'potential_temperature_field':
            for axk in ax:
                axk.set_yscale('log')
                
        for axk in ax:
            axk.set_xlabel('Latitude')
            axk.set_ylabel('Pressure')