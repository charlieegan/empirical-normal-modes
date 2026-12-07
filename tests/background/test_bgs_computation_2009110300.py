import xarray as xr
import os

import atmosphere_bgs
import enm
from enm.io.legacy_tradv import read_tradv, to_current_repo_format
from enm.legacy import apply_isentropic_interpolation_idl
from enm.legacy import get_bgs_input_idl

import matplotlib.pyplot as plt
import numpy as np

from mpl_toolkits.axes_grid1 import make_axes_locatable

def colorbar(im, ax):
    """Colorbar matched to the height of im's axes, regardless of the image's aspect ratio
    (plt.colorbar(im, ax=ax) sizes off the full axes bounding box, not the image extent, so it
    comes out oversized whenever imshow's own aspect makes the image shorter than its axes)."""
    cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
    return plt.colorbar(im, cax=cax)

dtime = '2009110300'

# -2. Get the 3-d derived variables
HEAD_PATH = f"/storage/research/diamet/swrmethn/inv3/tradv/diag_2009/dihead{dtime}"
DATA_PATH = f"/storage/research/diamet/swrmethn/inv3/tradv/diag_2009/diout{dtime}"
base_dir = os.path.dirname(os.path.abspath(__file__))
integral_path = os.path.normpath(os.path.join(base_dir, "..", "integrals", f"mass_circ_era5_{dtime}.nc"))

ds = read_tradv(HEAD_PATH, DATA_PATH)
ds_int, ds_surf = to_current_repo_format(ds)
ds_der = apply_isentropic_interpolation_idl(ds_int, ds_surf, exp_type="ERA5")

# -1. compute the mass and circulation integrals
py = get_bgs_input_idl(ds_der, thref=380., nlat_wa=None,exp_type='ERA5')
py.to_netcdf(integral_path)

# 0. Define the simulation parameters
ot_tol = 1e-4       # tolerance for optimal transport problem
eps = 1e-3          # smoothing parameter, if None then set depending on data type later on
res = [2**8,2**8]   # resolution of gridded data in latitude and log(pressure)
p00 = 1e+5
pmin = 10

# 1. Load mass and circulation integrals and define input data for the background state computation
print('Loading input data')
input_path = integral_path
output_path = os.path.join(base_dir, f"otbgs_era5_{dtime}.nc")
input_data = atmosphere_bgs.DataLoader(input_path,p00=p00,load_all=True,pmin=pmin,mode=None)
    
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

# 5. Plot the zonal wind
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
def make_diverging_cmap(vmin=-1, vmax=1, vmid=0, n=512):
    # Colormap over [vmin, vmax] that switches from neg to pos exactly at vmid.
    # Use with a norm spanning [vmin, vmax] (e.g. Normalize(vmin, vmax), or the data limits).
    if not vmin < vmid < vmax:
        raise ValueError("require vmin < vmid < vmax")
    # Negative side (vmin -> vmid): light blue -> blue -> purple -> black
    neg = LinearSegmentedColormap.from_list(
        "neg", ["#a6d8ff","#1f4fd1", "#5b1a8b","#000000"]
    )
    # Positive side (vmid -> vmax): white -> green -> yellow -> orange -> red -> deep red
    pos = LinearSegmentedColormap.from_list(
        "pos", ["#ffffff","#2ca02c", "#ffe600", "#ff8c00", "#e31a1c", "#67000d"]
    )
    # split the n colours in proportion to each side's share of the range
    n_neg = int(round(n * (vmid - vmin) / (vmax - vmin)))
    n_neg = min(max(n_neg, 1), n - 1)
    colours = np.vstack([neg(np.linspace(0, 1, n_neg)), pos(np.linspace(0, 1, n - n_neg))])
    return ListedColormap(colours, name="asym_div")

div_cmap = make_diverging_cmap()

lat_lims = [84,90]
p_lims = [10,1.1e+5]
u_sub = ds['zonal_wind'].where(
    (ds['latitude'] >= lat_lims[0]) & (ds['latitude'] <= lat_lims[1]) &
    (ds['pressure'] >= p_lims[0]) & (ds['pressure'] <= p_lims[1]),
    drop=True,
)
u_sub.values = np.where(u_sub.values>0,np.nan,u_sub.values)

ax = u_sub.plot(x='latitude', y='pressure', yscale='log', yincrease=False, cmap=div_cmap)

