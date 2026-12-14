import iris 
import pandas as pd 
from collections import defaultdict 
from pathlib import Path
from iris.util import equalise_attributes
import xarray as xr 
import numpy as np 
import os
import src.lat_lon.lat_lon_utils as ll
from pyproj import CRS, Transformer
from scipy.interpolate import griddata


DY3DIR = Path('/gws/ssde/j25b/kscale/DYAMOND3_reruns') 
sims_dict = {
    'RAL3' : {'sim_name': 'glm.n2560_RAL3p3_tuned', 'color': '#0D0C6E'},
    r'GAL9$_{\mathrm{10km}}$' : {'sim_name': 'glm.n1280_GAL9_v2', 'color':'#B79394'},
    r'CoMA9$_{\mathrm{5km}}$'     : {'sim_name': 'glm.n2560_CoMA9_hier_v2', 'color': '#D17A2F'}, 
    r'CoMA9$_{\mathrm{10km}}$' : {'sim_name': 'glm.n1280_CoMA9_v2', 'color':  '#AC2078'},
    r'GAL9$_{\mathrm{60km}}$': {'sim_name': 'glm.n216_GAL9', 'color':  "#206DAC"}

}

############################
## ACCESSING SIMULATIONS ##
############################


def get_sim_ids(sim_dict): 
    names = [list(sim_dict.values())[a]['sim_name'] for a in range(5)]

    return names


def find_sims(dirs): 
    sims = {}
    for d in dirs: 
        patterns = [('*/*/field.pp/apvera.pp/*.apvera_20200120T0000Z.pp', 3), 
                    ('*/*/apvera/*.apvera_20200120T0000Z.pp', 2)]
        for pattern, n_up in patterns: 
            for first_ppa in sorted(d.glob(pattern)): 
                simkey = '.'.join(first_ppa.name.split('.')[:-2])
                basedir = first_ppa.parents[n_up - 1]
                is_global = 'glm' in simkey
                sims[simkey] = {'basedir': basedir, 'is_global': is_global}
    return sims


def _parse_date_from_pp_path(path):
    datestr = path.stem.split('.')[-1].split('_')[1]
    if datestr[-1] == 'Z':
        return pd.to_datetime(datestr, format="%Y%m%dT%H%MZ")
    else:
        return pd.to_datetime(datestr, format="%Y%m%dT%H")


def find_dyamond3_pp_dates_to_paths(basedir):
    """Search for pp_paths with a specific date (N.B. filename sensitive)."""
    pp_paths = sorted(basedir.glob('field.pp/apve*/**/*.pp'))
    if not pp_paths:
        pp_paths = sorted(basedir.glob('apve*/**/*.pp'))
    pp_paths = [p for p in pp_paths if p.is_file()]
    dates_to_paths = defaultdict(dict)
    for path in pp_paths:
        if 'apvere' in path.stem:
            continue
        stream = path.name.split('.')[-2][5]
        dates_to_paths[_parse_date_from_pp_path(path)][stream] = path
    # Only keep completed downloads.
    dates_to_paths = {k: v for k, v in dates_to_paths.items() if len(v) == 4}
    return dates_to_paths


def select_dates(dates_to_paths, start=None, end=None): 
    """Return sorted dates within [start, end] (inclusive). None means open-ended"""
    start = pd.Timestamp(start) if start is not None else None 
    end = pd.Timestamp(end) if end is not None else None
    return [
        d for d in sorted(dates_to_paths)
        if (start is None or d >= start) and (end is None or d <= end)
    ] 


def load_sim_timerange(siminfo, start=None, end=None, streams=None, 
                       constraint=None, concatenate=True): 
    """Load all available timestamps for a simulation within a time window.
    
    Parameters
    -----------
    sims: dict from find_sims 
    simkey : str, key into sims 
    start, end : anything pd.Timestamp accepts (or None for open-ended)
    streams : iterable of stream letters e.g. ['a'] or ['a', 'b']; None = all 
    constraint : optional iris constraint (e.g. iris.Constraint(name='air_temperature'))
    concatenate : merge cubes along time into a single cube per variable 
    """
    dates_to_paths = find_dyamond3_pp_dates_to_paths(siminfo['basedir'])
    dates = select_dates(dates_to_paths, start, end)
    if not dates: 
        raise ValueError('No complete timesteps in that range')
    paths = []
    for d in dates: 
        for s, p in dates_to_paths[d].items(): 
            if streams is None or s in streams: 
                paths.append(p)

    cubes = iris.load(paths, constraint)
    if concatenate: 
        equalise_attributes(cubes)
        cubes = cubes.concatenate()
    return cubes


##############################
#### ANALYSING SIMULATIONS ###
##############################

def slanted_mask(da, start, end, width, lat='latitude', lon='longitude'): 
    """width in km; start/end are (lon, lat) in degrees."""
    lon0, lat0 = start
    crs = CRS.from_proj4(
        f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs"
    )
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x1, y1 = tr.transform(*end)
    length = np.hypot(x1, y1)
    if length == 0:
        raise ValueError("Start and end must differ.")
    ux, uy = x1 / length, y1 / length

    LON, LAT = np.meshgrid(da[lon].values, da[lat].values)
    X, Y = tr.transform(LON, LAT)
    # s is the along coord (parallel to transect);
    #  t the across coordinate (perpendicular to transect)
    s, t = X * ux + Y * uy, -X * uy + Y * ux
    mask = (s >= 0) & (s <= length) & (np.abs(t) < width * 500)
    coords = {lat: da[lat], lon: da[lon]}
    out = da.where(xr.DataArray(mask, dims=(lat, lon), coords=coords))
    return out.assign_coords(
        along=( (lat, lon), s / 1000),
        across=((lat, lon), t / 1000)
    ), length / 1000



def transect(da, lon0, lat0, bearing, length_km, width_km,
              step_km=10, lat='latitude', lon='longitude'): 
    """
    Sample da on an (across, along) grid. bearing: degrees clockwise from north of 
    the along-transect direction. Returns da with dims (..., across, along)
    """
    crs = CRS.from_proj4(f'+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m')
    inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    th = np.deg2rad(bearing)  ## angle theta
    ux, uy = np.sin(th), np.cos(th)

    s = np.arange(0, length_km + step_km, step_km)
    t = np.arange(-width_km / 2, width_km/2 + step_km, step_km)
    s = xr.DataArray(s, dims='along', coords={'along': s})
    t = xr.DataArray(t, dims='across', coords={'across': t})

    X = (s*ux - t*uy) * 1000
    Y = (s*uy + t*ux) * 1000
    lo, la = inv.transform(X.values, Y.values)
    lo = xr.DataArray(lo, dims=X.dims, coords=X.coords)
    la = xr.DataArray(la, dims=X.dims, coords=X.coords)

    return da.interp({lat:la, lon:lo}).transpose(..., 'across', 'along')

def transect_box(lon0, lat0, bearing, length_km, width_km, n=50): 
    crs = CRS.from_proj4(f'+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m')
    inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    th = np.deg2rad(bearing)  ## angle theta
    ux, uy = np.sin(th), np.cos(th)
    L, h = length_km, width_km / 2
    s = np.r_[np.linspace(0, L, n), np.full(n, L), np.linspace(L, 0, n), np.zeros(n)]
    t = np.r_[np.full(n, -h), np.linspace(-h, h, n), np.full(n, h), np.linspace(h, -h, n)]
    X = (s * ux - t * uy) * 1000 
    Y = (s * uy + t * ux) * 1000

    return inv.transform(X, Y)

def get_orography(sim_id): 
    """sim_id needs to contain the gaussian grid number of the simulation made in
    order to match the orography to 
    """

    print("getting orography")

    orog_base = "/gws/ssde/j25b/kscale/DYAMOND3_reruns/orography/orography-"
    add_on = 'n1280e.nc' if 'n1280' in sim_id else 'n2560e.nc'

    orog_ds = xr.open_dataset(orog_base + add_on)

    return orog_ds.surface_altitude




def time_mean(da, lon1, lon2, per_step_to_day): 
    return (da.sel(longitude=slice(lon1, lon2)).mean('time') * per_step_to_day).load()

def latitude_mean(m, lat1, lat2): 
    b = m.sel(latitude=slice(lat1, lat2))
    w = np.cos(np.deg2rad(b.latitude))
    return b.weighted(w).mean('latitude')


def get_precip(p): 
    da = xr.open_dataset(p, chunks={'time': 240}).precipitation 

    return da * 3600 if '/raw/' in p else da

def get_uwind(u, p_level=975): 
    da = xr.open_dataset(u, chunks={'time': 240}).ua

    return da.sel(pressure=p_level) 


##############################################
#####   CACHE ############
##############################################

user = 'jtjasmin'
cache_dir = f'/home/users/{user}/monsoon_dc/data/cache/'

def cached_precip(da, name, lat0, lat1, lon0, lon1):
    f = f'{cache_dir}/{name}_{lat0}_{lat1}_{lon0}_{lon1}.nc'
    if os.path.exists(f): 
        return xr.open_dataarray(f).load()
    m.to_netcdf(f + '.tmp')
    os.rename(f + '.tmp', f)

    
def cached_time_mean(get_da, name, lon1, lon2, factor, start, end, months=None): 
    os.makedirs(cache_dir, exist_ok=True)
    mtag = 'allm' if months is None else 'm' + '-'.join(f'{m:02d}' for m in sorted(months))
    f = f'{cache_dir}/{name}_{lon1}_{lon2}_{start}_{end}_{mtag}_tmean.nc'
    if os.path.exists(f): 
        return xr.open_dataarray(f).load()
    da = get_da().sel(longitude=slice(lon1, lon2))
    if months is not None: 
        da = da.sel(time=da.time.dt.month.isin(months))
    m = time_mean(da, lon1, lon2, factor)
    m.to_netcdf(f + '.tmp')
    os.rename(f + '.tmp', f)

    return m


def cached_lon_time_mean(da, name, longitudes, latitudes, start_print, end_print): 
    lon1, lon2 = longitudes 
    lat1, lat2 = latitudes
    os.makedirs(cache_dir, exist_ok=True)
    f = f'{cache_dir}/{name}_LAT{lat1}_{lat2}_'\
        f'LON{lon1}_{lon2}_{start_print}_{end_print}_lon-hovmoller.nc'
    if os.path.exists(f): 
            return xr.open_dataarray(f).load()
    m = da

    m.name = 'precipitation'
    m.to_netcdf(f + '.tmp')
    os.rename(f + '.tmp', f)

def cached_monthly_mean(get_da, name, lon1, lon2, factor, start, end, months=None): 
    os.makedirs(cache_dir, exist_ok=True)
    mtag = 'allm' if months is None else 'm' + '-'.join(f'{m:02d}' for m in sorted(months))
    f = f'{cache_dir}/{name}_{lon1}_{lon2}_{start}_{end}_{mtag}_monthly.nc'
    if os.path.exists(f): 
        return xr.open_dataarray(f).load()
    da = get_da().sel(longitude=slice(lon1, lon2))
    if months is not None: 
        da = da.sel(time=da.time.dt.month.isin(months))
    m = (da.groupby('time.month').mean('time') * factor).load()
    m.name = 'precipitation'
    m.to_netcdf(f + '.tmp')
    os.rename(f + '.tmp', f)

    return m

def cached_daily_mean(get_da, name, lon1, lon2, factor, start, end, months=None): 
    os.makedirs(cache_dir, exist_ok=True)
    mtag = 'allm' if months is None else 'm' + '-'.join(f'{m:02d}' for m in sorted(months))
    f = f'{cache_dir}/{name}_{lon1}_{lon2}_{start}_{end}_{mtag}_daily.nc'
    if os.path.exists(f): 
        return xr.open_dataarray(f).load()
    da = get_da().sel(longitude=slice(lon1, lon2))
    if months is not None: 
        da = da.sel(time=da.time.dt.month.isin(months))
    m = (da.groupby('time.day').mean('time') * factor).load()
    m.name = 'precipitation'
    m.to_netcdf(f + '.tmp')
    os.rename(f + '.tmp', f)

    return m


def cached_monthly_3h_diurnal(da, name, lon1, lon2, start_print, end_print, months): 
    os.makedirs(cache_dir, exist_ok=True)
    f = f'{cache_dir}/{name}_{lon1}_{lon2}_{start_print}_{end_print}_3h_diurnal_cycle.nc'
    if os.path.exists(f): 
        return xr.open_dataarray(f).load()
    subset = da.sel(longitude=slice(lon1, lon2))
    subset = subset.sel(time=subset.time.dt.hour.isin(range(0, 24, 3)))

    out = []

    for mon in months: 
        s = subset.sel(time=subset.time.dt.month==mon)
        out.append(s.groupby('time.hour').mean('time'))
    m = xr.concat(out, dim=xr.DataArray(months, dims='month', name='month')).load()
    
    m.name = 'precipitation'
    m.to_netcdf(f + '.tmp')
    os.rename(f + '.tmp', f)
    return m



def cached_monthly_1h_diurnal(get_da, name, lon1, lon2, start_print, end_print, months): 
    os.makedirs(cache_dir, exist_ok=True)
    f = f'{cache_dir}/{name}_{lon1}_{lon2}_{start_print}_{end_print}_1h_diurnal_cycle.nc'
    if os.path.exists(f): 
        return xr.open_dataarray(f).load()
    da = get_da()
    subset = da.sel(longitude=slice(lon1, lon2))
    subset = subset.sel(time=subset.time.dt.hour.isin(range(0, 24, 1)))

    out = []

    for mon in months: 
        s = subset.sel(time=subset.time.dt.month==mon)
        out.append(s.groupby('time.hour').mean('time'))
    m = xr.concat(out, dim=xr.DataArray(months, dims='month', name='month')).load()
    
    m.name = 'precipitation'
    m.to_netcdf(f + '.tmp')
    os.rename(f + '.tmp', f)
    return m
