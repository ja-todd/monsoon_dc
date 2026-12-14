import numpy as np
import xarray as xr 
import ultraplot as uplt 
import src.healpix.hp_models as models 
import src.healpix.hp_utils as utils 
import src.regions as regions
import src.general_utils as g_utils
import src.plot_utils as p_utils 
import os
from src.lat_lon.lat_lon_utils import cache_dir

# MODEL_NAMES, REGION_CFG, COLORS = p_utils.plot_var_setup(region='birch')



models_dict = models.models_name_dict
MODEL_NAMES = models_dict.keys()
# REGION_CFG = regions.DOMAINS['birch']
COLORS = [models_dict[m]['color'] for m in models_dict.keys()]
mnames = [models.models_name_dict[name]['path_id'].split('/')[1] for name in MODEL_NAMES]
plot_names = list(models.models_name_dict.keys())



def regional_zonal_mean(da, dlat=0.25):
    p0, p1 = float(da.lat.min()), float(da.lat.max())
    edges = np.arange(np.floor(p0 / dlat) * dlat, np.ceil(p1 / dlat) * dlat + dlat / 2, dlat)
    zm = da.groupby_bins("lat", edges).mean("cell")
    zm = zm.assign_coords(lat_bins=0.5 * (edges[1:] + edges[:-1]))
    return zm.rename(lat_bins="lat")





def lat_dist_rainfall(region_cfg, months=[6, 7, 8]):
    month_names = [g_utils.monthDict[m]['month'] for m in months]
    season_string = month_names[0]
    if len(months) > 1: 
        season_string = ''.join(month_names)[::3]
    region = region_cfg['display']
    # proj = ccrs.PlateCarree()
    pr_cache = {}
    for mname in mnames:     
            ds1h = utils.open_region_1h_dataset(mname, region_cfg, zoom=9)
            ds1h_jja = utils.filter_season(ds1h, months=months)
            zm = regional_zonal_mean(ds1h_jja.pr.mean('time'), dlat=0.1)
            pr_cache[mname] = zm.compute()

    fig, axs = uplt.subplot()
    for mname, color, pname in zip(mnames, COLORS, plot_names): 
        pr = pr_cache[mname]
        axs.plot(pr * 3600 * 24, pr.lat, color=color, label=pname)
    axs.legend(loc='b')
    axs.format(xlabel='Precipitation [mm d$^{-1}$]', ylabel='Latitude [$\\degree$]')
    fig.savefig(f'figs/lat_dist_precipitation_{region}')
    
def diurnal_cycle(var): 
            return var.groupby('time.hour').mean('time')

R, g0 = 6.371e6, 9.81

def gradient_diurnal(da, dlat=0.25):
    """da: (time, cell) height. Returns d(Phi)/dy vs hour, in m s-2."""
    diurnal = da.groupby("time.hour").mean("time")            # (hour, cell)
    zm = regional_zonal_mean(diurnal, dlat).dropna("lat")     # (hour, lat)
    y = xr.DataArray(R * np.deg2rad(zm.lat.values), dims="lat", coords={"lat": zm.lat})
    yc = y - y.mean()
    slope = ((zm - zm.mean("lat")) * yc).sum("lat") / (yc**2).sum()
    return slope * g0

def gradient_diurnal_2pt(da, lat_n=24, lat_s=12, dlat=0.1):
    """dz/dy (dimensionless) vs hour from the difference between two latitudes."""
    zm = regional_zonal_mean(da.groupby("time.hour").mean("time"), dlat)
    zn, zs = zm.sel(lat=lat_n, method="nearest"), zm.sel(lat=lat_s, method="nearest")
    dy = R * np.deg2rad(float(zs.lat) - float(zn.lat))   # use the bins actually selected
    return (zn - zs) / dy


def closed(a):
    return np.append(a, a[0])


def plot_gph_map(): 
    MODEL_NAMES = models_dict.keys()
    REGION_CFG = regions.DOMAINS['marsham']
    COLORS = [models_dict[m]['color'] for m in models_dict.keys()]
    mnames = [models_dict[name]['path_id'].split('/')[1] for name in MODEL_NAMES]
    plot_names = list(models.models_name_dict.keys()) 


def phase_gp_v(): 
    MODEL_NAMES = models_dict.keys()
    REGION_CFG = regions.DOMAINS['marsham']
    COLORS = [models_dict[m]['color'] for m in models_dict.keys()]
    mnames = [models_dict[name]['path_id'].split('/')[1] for name in MODEL_NAMES]
    plot_names = list(models.models_name_dict.keys())


    v_dict = {}
    gp_dict = {}

    
    print("first loop")
    for mname in mnames: 
        fname = f"{cache_dir}/dHt_dy_v_{mname}_z9_p950_lat12-24_dlat0.1.nc"   # encode what changes the result

        if os.path.exists(fname):
            with xr.open_dataset(fname) as c:
                c = c.load()                         # read into memory, release the file handle
            gp_dict[mname], v_dict[mname] = c["dHt_dy"], c["d_v"]
            continue
        ds3h = utils.open_region_dataset(mname, region_cfg=REGION_CFG, zoom=9)
        gph = ds3h.zg.sel(pressure=950)
        v = ds3h.va.sel(pressure=950)
        
        v_diurnal = diurnal_cycle(v)
        v_diurnal_zm = regional_zonal_mean(v_diurnal, dlat=0.1)
        d_v = (v_diurnal_zm.sel(lat=12, method='nearest') - v_diurnal_zm.sel(lat=24, method='nearest')).compute()

        dHt_dy = gradient_diurnal_2pt(ds3h.zg.sel(pressure=950)).compute()     # variable name is a guess

        xr.Dataset({"dHt_dy": dHt_dy, "d_v": d_v}).to_netcdf(fname + ".tmp")
        os.rename(fname + ".tmp", fname)             # same safe-write pattern as your IMERG script
        gp_dict[mname], v_dict[mname] = dHt_dy, d_v

    fig, ax = uplt.subplot(figsize=(5, 4))
    print("plotting loop")
    
    hours = np.arange(0, 24, 3)
    for mname, p_name, color in zip(mnames, plot_names, COLORS):
        x = -(gp_dict[mname] / 1e-5).values      # drop the leading minus if you decide not to flip
        y = v_dict[mname].values

        ax.plot(closed(x), closed(y), '+-', color=color, lw=2, label=p_name)
        for xi, yi, h in zip(x, y, hours):
            ax.annotate(str(h), (xi, yi), xytext=(-8, 5), textcoords='offset points',
                        color=color, fontsize=10)
                
    ax.format(xlabel='dHt/dy x10$^{-5}$', ylabel='v wind (ms$^{-1}$)')
    fig.legend(loc='b')
    # ax.set_xlim(10, 4)
    fig.savefig('figs/phase_diagram_attempt.png')
    print("saved figure")

lat_dist_rainfall(region_cfg = regions.DOMAINS['birch'])
lat_dist_rainfall(region_cfg = regions.DOMAINS['marsham'])
# phase_gp_v()