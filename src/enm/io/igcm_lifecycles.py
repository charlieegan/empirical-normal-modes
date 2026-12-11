"""
Reader for the IGCM baroclinic life-cycle data (LC1, LC2) in the legacy TRADV format -- specific to this dataset.

The files ``lc1head<date>``/``lc1out<date>`` (and lc2) hold ONE wavelength of a zonal-wavenumber-6 life cycle, i.e.
60 degrees of longitude, on their 180 longitudes. The TRADV header only says "180 LONGITUDES REGULARLY SPACED", and the
generic reader (enm.io.legacy_tradv.read_tradv) labels them 0-358 degrees as for global data. Evidence that the
domain is 60 degrees: with 360 degrees the lowest-level meridional wind is ~4.7 times its geostrophic value (from the
surface-pressure gradient), with 60 degrees ~0.8 times (LC2, 2001-01-07). The legacy IDL (backwa_pvinv_nbs.pro) handles
this with moct=6 for the life-cycle experiments only: longitudes divided by moct, longitude derivatives with the true
spacing dlon/moct, but area weights with the global 2*pi/nlon.

read_lc_tradv returns the data with their true longitudes (0 to 60 degrees, spacing 1/3 degree) and records the
periodicity in the attributes. The general code then needs nothing dataset-specific:
  - longitude derivatives (the vorticity, enm.interpolation) use the coordinate spacing and wrap round the sector;
  - area weights (enm.integrals) are each column's share of the full circle, so sector integrals come out as
    whole-circle ones.
tile_sector repeats the sector round the circle, for plotting.
"""
import os

import numpy as np
import xarray as xr

from .legacy_tradv import read_tradv

LC_DIR = os.environ.get('LC_DIR', '/storage/research/diamet/swrmethn/inv3/tradv/LC')   # env LC_DIR overrides
LC_ZONAL_WAVENUMBER = 6                       # the life cycles are wavenumber-6 waves
LC_SECTOR_DEG = 360. / LC_ZONAL_WAVENUMBER    # longitude span of the data in the files


def read_lc_tradv(exp: str, date, lc_dir: str = LC_DIR, physical_params: dict = None) -> xr.Dataset:
    """Read one time of the LC1/LC2 life-cycle data with its true longitudes.

    exp : 'lc1' or 'lc2'; date : YYYYMMDDHH (int or str).
    Returns read_tradv's Dataset with longitude in [0, 60) degrees and attributes zonal_sector_deg (60) and
    zonal_repeats (6).
    """
    if exp not in ('lc1', 'lc2'):
        raise ValueError(f"unknown life-cycle experiment {exp!r} (expected 'lc1' or 'lc2')")
    date = str(date)
    ds = read_tradv(f'{lc_dir}/{exp}head{date}', f'{lc_dir}/{exp}out{date}', date=int(date),
                    physical_params=physical_params)
    lon = ds.longitude.values * (LC_SECTOR_DEG / 360.)
    ds = ds.assign_coords(longitude=lon)
    ds.longitude.attrs.update(units='degrees_east',
                              note=f'one wavelength of a wavenumber-{LC_ZONAL_WAVENUMBER} flow; periodic over '
                                   f'{LC_SECTOR_DEG:g} degrees')
    ds.attrs.update(zonal_sector_deg=LC_SECTOR_DEG, zonal_repeats=LC_ZONAL_WAVENUMBER,
                    longitude_note=('IGCM life cycle: the files hold one 60-degree wavelength (IDL moct=6); '
                                    'longitudes set by enm.io.igcm_lifecycles.read_lc_tradv'))
    return ds


def tile_sector(obj, n=None, sector_deg=None):
    """Repeat periodic-sector data (a DataArray or Dataset with a longitude coordinate) n times round the circle
    (default: the whole circle). The sector width is sector_deg if given, else the attribute zonal_sector_deg
    (set on Datasets by read_lc_tradv), else LC_SECTOR_DEG.
    For plotting only; the returned longitudes run from the first longitude over n sectors."""
    sector = float(sector_deg if sector_deg is not None else obj.attrs.get('zonal_sector_deg', LC_SECTOR_DEG))
    if n is None:
        n = int(round(360. / sector))
    parts = [obj.assign_coords(longitude=obj.longitude.values + k * sector) for k in range(n)]
    kw = dict(data_vars='minimal') if isinstance(obj, xr.Dataset) else {}
    out = xr.concat(parts, dim='longitude', coords='minimal', compat='override', **kw)
    out.attrs = dict(obj.attrs)
    return out
