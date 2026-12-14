from src.common import *
from src.imerg.imerg_loaders import load_imerg
import src.lat_lon.lat_lon_utils as ll
from src.lat_lon.lat_lon_utils import DY3DIR, sims_dict,\
      cache_dir, get_precip, transect
from src.general_utils import disk_cache
import matplotlib.dates as mdates 
import src.plot_utils as p_utils
import os
from src.plot_utils import hov_orog_figure, draw_box


model_names = ll.get_sim_ids(sims_dict)
## take one model to start 
p_utils.apply_plot_style()

imerg_base = '/gws/ssde/j25a/ncas_climate/vol1/users/jtodd/data/imerg7India_sfc_30m/raw'
model_base_dir = "/gws/ssde/j25a/ncas_climate/vol1/users/jtodd/data/glm"
model_uwind_dir = "/gws/ssde/j25b/kscale/USERS/jtodd/data/glm"


names = ll.get_sim_ids(sims_dict)
access_names = [name.split('.')[1] for name in names]

chosen_model = access_names[0]


def find_regridded_precip(mname): 
    access_name = mname.split('.')[1]
    in_dir = f"{model_base_dir}/{access_name}/precip/{region}"
    precip_file = f"{in_dir}/regridded/{start_print}_{end_print}_0p1deg.nc"
    if not os.path.exists(precip_file): 
        precip_file = f'{in_dir}/raw/{start_print}_{end_print}.nc'
        if not os.path.exists(precip_file): 
            raise FileNotFoundError(f'No precip file found for {mname} in {in_dir}')

    return access_name, precip_file 

def to_lst(hov, lst_hours=None): 
    if lst_hours is None: 
        lst_hours = hov.hour.values 

    ext = xr.concat([hov.assign_coords(hour=hov.hour - 24), 
                     hov, 
                     hov.assign_coords(hour=hov.hour + 24)], dim='hour')
    utc_needed = xr.DataArray(lst_hours, dims='lst') - hov.longitude / 15
    utc_needed = utc_needed.assign_coords(lst=lst_hours)
    out = ext.interp(hour=utc_needed)

    return out.drop_vars('hour').rename(lst='hour')

def diurnal_hovmoller(da, avg_dim=None, lst=True): 
    """For longitude-time plot"""
    # hovmoller = ll.latitude_mean(da, lat1, lat2)
    hov_diurnal = da.groupby('time.hour').mean('time')

    if lst: 
        hov_diurnal = to_lst(hov_diurnal)
    if avg_dim is not None: 
        hov_diurnal = hov_diurnal.mean(avg_dim)
    extra = hov_diurnal.isel(hour=slice(0, 6))
    extra = extra.assign_coords(hour=extra.hour + 24)
    hov_diurnal = xr.concat([hov_diurnal, extra], dim='hour')

    return hov_diurnal

def cached_lon_time_mean(get_da, name, longitudes, latitudes, start_print, end_print, lst=True): 
    """
    flat lon_time
    """
    lon1, lon2 = longitudes 
    lat1, lat2 = latitudes
    os.makedirs(cache_dir, exist_ok=True)
    f = f'{cache_dir}/{name}_LAT{lat1}_{lat2}_'\
        f'LON{lon1}_{lon2}_{start_print}_{end_print}_lon-hovmoller.nc'
    if os.path.exists(f): 
            return xr.open_dataarray(f).load()
    da = get_da()
    m = diurnal_hovmoller(da, lat1, lat2, lst)
    
    m.name = 'precipitation'
    m.to_netcdf(f + '.tmp')
    os.rename(f + '.tmp', f)

    return m 


def angled_lon_time_mean(get_da, name, longitudes, latitudes, start_print, end_print, lst=True): 
    """
    flat lon_time
    """
    lon1, lon2 = longitudes 
    lat1, lat2 = latitudes

    start_coords = [lon1, lat1]
    end_coords   = [lon2, lat2]

    os.makedirs(cache_dir, exist_ok=True)
    f = f'{cache_dir}/{name}_LAT{lat1}_{lat2}_'\
        f'LON{lon1}_{lon2}_{start_print}_{end_print}_lon-hovmoller.nc'
    if os.path.exists(f): 
            return xr.open_dataarray(f).load()
    da = get_da()
    m = diurnal_hovmoller(da, lat1, lat2, lst)
    
    m.name = 'precipitation'
    m.to_netcdf(f + '.tmp')
    os.rename(f + '.tmp', f)

    return m 

def test_model(chosen_model, latitudes, longitudes): 

    lat1, lat2 = latitudes
    lon1, lon2 = longitudes

    model_precip_ds = xr.open_dataset(f'{model_base_dir}/{chosen_model}/precip/INDIA/regridded/20200601_20200930_0p1deg.nc')
    model_precip = model_precip_ds.precipitation.sel(longitude=slice(lon1, lon2))
    hovmoller = ll.latitude_mean(model_precip, lat1, lat2)
    hov_diurnal = hovmoller.groupby('time.hour').mean('time')
    extra = hov_diurnal.isel(hour=slice(0, 6))
    extra = extra.assign_coords(hour=extra.hour + 24)
    hov_diurnal = xr.concat([hov_diurnal, extra], dim='hour')

    fig, ax = plt.subplots()
    hov_diurnal.plot.contourf(x='longitude', y='hour', ax=ax, cmap='magma', levels=np.arange(0, 1.1, 0.1),\
                          vmin=0, vmax=2.5, yincrease=False)
    hov_diurnal.plot.contour(x='longitude', y='hour', ax=ax, levels=[.6], colors='black', yincrease=False)
    # ax.yaxis_inverted()
    plt.title('')
    plt.savefig(f'../figs/diurnal_cycle/precip_hov_{chosen_model}_LAT{lat1}_{lat2}_LON{lon1}_{lon2}')



region = 'INDIA'
start_print, end_print = '20200601', '20200930'

def _plot_hovmollers(latitudes, longitudes, lst=True): 

    lat1, lat2 = latitudes
    lon1, lon2 = longitudes

    print("getting imerg")
    imerg_hov = cached_lon_time_mean(lambda: load_imerg("2020-06-01", "2020-09-30").precipitation,\
                                      'imerg', longitudes,\
                                      latitudes, start_print, end_print, lst)

    n2560_orog = ll.get_orography(model_names[0])
    orog = n2560_orog.sel(longitude=slice(lon1, lon2))
    orog_lat_sl = orog.sel(latitude=slice(lat1, lat2))
    orog_mean       = orog_lat_sl.mean(dim='latitude') 
    orog_lons = orog_mean.longitude

    model_precip_cache = {}
    for mname in model_names: 
        print(f"processing {mname} data")
        access_name = mname.split('.')[1]
        in_dir = f"{model_base_dir}/{access_name}/precip/{region}"
        precip_file = f"{in_dir}/regridded/{start_print}_{end_print}_0p1deg.nc"
        if not os.path.exists(precip_file): 
            precip_file = f'{in_dir}/raw/{start_print}_{end_print}.nc'
            if not os.path.exists(precip_file): 
                raise FileNotFoundError(f'No precip file found for {mname} in {in_dir}')
        model_precip_cache[mname] = \
            cached_lon_time_mean(lambda p=precip_file: get_precip(p),
                                                          access_name, longitudes, latitudes,
                                                          start_print, end_print, lst)

    fig, axs = plt.subplots(4, 3, figsize=(18, 14), sharex='col', squeeze=False,\
                             gridspec_kw={'height_ratios': [4, 1, 4, 1], 'hspace': 0.17})
    
    hov_axes = axs[0::2].flatten()
    orog_axes = axs[1::2].flatten()

    for a in hov_axes[1:]: 
        a.sharey(hov_axes[0])

    panels = [('IMERG', imerg_hov)]
    panels += [(sim, model_precip_cache[mname]) for mname, sim in 
            zip(model_names, list(sims_dict.keys()))]
    
    for (title, hov), ax, oax in zip(panels, hov_axes, orog_axes):
        # print(hov) 
        ctrf = ax.contourf(hov.longitude, hov.hour, 
                           hov, cmap='magma', levels=np.arange(0, 2.2, 0.2),\
                                vmin=0, vmax=2., extend='max')
        ax.contour(hov.longitude, hov.hour, 
                           hov, levels=[.6], colors='black')
        
        ax.set_title(title)
        ax.tick_params(labelbottom=False)
        ax.set_xlim(lon1, lon2)

        oax.fill_between(orog_lons, 0, orog_mean, color='green')
        
        oax.set_yscale('function', functions=(np.sqrt, np.square))
        oax.set_ylim(0, 600)
        oax.set_yticks([0, 20, 100, 200, 500])
        oax.set_xlim(lon1, lon2)


    hov_axes[0].invert_yaxis()

    time_units = 'LST' if lst else 'UTC'

    for a, b in zip(orog_axes[::3], hov_axes[::3]): 
        a.set_ylabel('Height [m]')
        b.set_ylabel(f'Hour [{time_units}]')

    # plt.tight_layout()
    fig.supxlabel('Longitude [$\\degree$E]', y=0.05)
    cbar_ax = fig.add_axes([0.9, 0.1, 0.02, 0.8])  # placeholder, gets resized
    cbar = fig.colorbar(ctrf, cax=cbar_ax, label='Precipitation [mm hr$^{-1}$]', extend='max')
    p_utils.match_colorbar_to_axes(fig, cbar, axs, orientation='vertical', 
                                    width_fraction=0.6)        
    plt.savefig(f'../figs/diurnal_cycle/JJAS_pr_hov_LAT{lat1}_{lat2}_LON{lon1}_{lon2}_v2') 


@disk_cache('transect-hovmoller', var='precipitation')
def transect_hovmoller(da, lon0, lat0, bearing, length_km, width_km, 
                  start, end, lst=True): 
    tr = transect(da, lon0, lat0, bearing, length_km, width_km)

    return diurnal_hovmoller(tr, 'across', lst)


@disk_cache('transect-hovmoller', var='u_pl')
def transect_u_hovmoller(da, lon0, lat0, bearing, length_km, width_km, 
                  start, end, lst=True): 
    tr = transect(da, lon0, lat0, bearing, length_km, width_km)

    return diurnal_hovmoller(tr, 'across', lst)

def reorder_sims(reorder): 
    reordered_mnames = [model_names[i] for i in reorder]
    reordered_sims = [list(sims_dict.keys())[i] for i in reorder]

    return reordered_mnames, reordered_sims

def _plot_ang_hov(start_coords, bearing,
                   dims_km, step_km=10, lst=True, flip_x=True):

    """
    start_coords = [lon0, lat0]
    bearing      = angle in degrees for the transect
    dims_km      = length, width of transect in km
    """
    lon0, lat0 = start_coords
    length_km, width_km  = dims_km
    n1280_orog = ll.get_orography(model_names[1])
    orog_tr    = transect(n1280_orog, lon0, lat0,
                           bearing, length_km, width_km)
    orog_mean  = orog_tr.mean(dim='across')

    start, end = '2020-06-01', '2020-09-30'

    imerg_pr_hov = transect_hovmoller(
        lambda: load_imerg(start, end).precipitation, 
        'imerg', lon0, lat0, bearing, length_km, width_km, start, end, lst
    )
    # '/gws/ssde/j25a/ncas_climate/vol1/users/jtodd/data/era5/2020-1_jjas_850_925_975_u_v.grib'
    # era5_u_hov  = transect_hovmoller(, 'imerg', lon0, lat0, bearing, length_km, width_km, 
    #                                  start, end, lst)

    model_precip_cache = {}
    model_uwind_cache = {}
    for mname in model_names:
        print(f"processing {mname} data")
        access_name, precip_file = find_regridded_precip(mname)
        uwind_files = model_uwind_dir + f'/{access_name}' + 'u_pl/TROPICS/raw/' + "*.nc" 
        print(uwind_files)
        uwind_ds = xr.open_mfdataset(
            uwind_files,
            combine="by_coords",
            chunks={
                "time": 36,
                "latitude": 200,
                "longitude": 600
            }
        )
        model_precip_cache[mname] = \
        transect_hovmoller(lambda p=precip_file: get_precip(p),
                        access_name, lon0, lat0, bearing, length_km,
                          width_km, start, end, lst)
        uwind_ds = uwind_ds.sel(pressure=975)
        model_uwind_cache[mname] = transect_u_hovmoller(uwind_ds, access_name, lon0, lat0,
                                                       bearing, length_km,
                                  width_km, start, end, lst)
        
    reorder = [0, 2, 3, 1, 4]
    new_mnames, new_sims = reorder_sims(reorder)
    panels = [('IMERG', imerg_pr_hov)]
    panels += [(sim, model_precip_cache[mname], model_uwind_cache[mname]) for mname, sim in 
            zip(new_mnames, new_sims)]
    nrows, ncols = 2, 3
    fig, hov_axes, orog_axes = hov_orog_figure(nrows, ncols, figsize=(18, 10), hspace=0.25 )

    for ax, oax, (title, pr_hov, u_hov) in zip(hov_axes.flat, orog_axes.flat, panels): 
        ax.set_title(title)
        ctrf = ax.contourf(pr_hov.along, pr_hov.hour, 
                           pr_hov, cmap='Blues', levels=np.arange(0, 1.5, 0.1),\
                                vmin=0, vmax=1.5, extend='max')
        ctr  = ax.contour(u_hov.along, u_hov.hour, 
                           pr_hov, levels=[-3, -2, -1, 0, 1, 2, 3], colors='Reds')
        pr_hov.close()
        
        ax.tick_params(labelbottom=False)
        ax.set_yticks([0, 4, 8, 12, 16, 20, 24, 28])
        ax.set_yticklabels(['0', '4', '8', '12', '16', '20', '0', '4'])
        if flip_x:
            ax.set_xlim(length_km, 0)
            oax.set_xlim(length_km, 0)
        else: 
            ax.set_xlim(0, length_km)
            oax.set_xlim(0, length_km)

        oax.fill_between(orog_mean.along, 0, orog_mean, color='green')
        
        oax.set_yscale('function', functions=(np.sqrt, np.square))
        
        oax.set_ylim(0, orog_mean.max())
        # oax.set_yticks([0, 5, 10, 20])
        


    hov_axes.flat[0].invert_yaxis()
    
    time_units = 'LST' if lst else 'UTC'

    for a, b in zip(orog_axes[:, 0], hov_axes[:, 0]): 
        a.set_ylabel('Height [m]')
        b.set_ylabel(f'Hour [{time_units}]')

    # plt.tight_layout()
    fig.supxlabel('Distance [km]', y=0.05)
    cbar_ax = fig.add_axes([0.9, 0.1, 0.02, 0.8])  # placeholder, gets resized
    cbar = fig.colorbar(ctrf, cax=cbar_ax, label='Precipitation [mm hr$^{-1}$]', extend='max')
    p_utils.match_colorbar_to_axes(fig, cbar, hov_axes, orientation='vertical', 
                                    width_fraction=1)        
    fig_name = f'JJAS_pr_transect_hov_{lon0}_{lat0}_{bearing}_len{length_km}km_wid{width_km}km'
    path = f'../figs/hovmollers/'
    png_path = f'../figs/hovmollers/pngs/'
    os.makedirs(path, exist_ok=True); os.makedirs(png_path, exist_ok=True)
    plt.savefig(f'{path}' + f'{fig_name}')
    # plt.savefig(f'{png_path}' + f'{fig_name}' + '.png') 


def _plot_tr_box(start_coords, bearing, dims_km): 
    lon0, lat0 = start_coords
    length_km, width_km  = dims_km
    fig, axs = plt.subplots(subplot_kw={'projection': ccrs.PlateCarree()})
    draw_box(axs, lon0, lat0, bearing, length_km, 
            width_km)
    axs.coastlines()
    fig_name = f'JJAS_pr_transect_hov_{lon0}_{lat0}_{bearing}_len{length_km}km_wid{width_km}km_box'
    path = f'../figs/hovmollers/'
    png_path = f'../figs/hovmollers/pngs/'
    os.makedirs(path, exist_ok=True); os.makedirs(png_path, exist_ok=True)
    plt.savefig(f'{path}' + f'{fig_name}')
    # plt.savefig(f'{png_path}' + f'{fig_name}' + '.png') 
    print("saved fig")

# lengths_km = [2000, 3000, 4000]
# bearings   = [280, 300, 330]

# for len_km in lengths_km: 
#     for be in bearings: 
#         _plot_ang_hov(start_coords, be, dims_km=[len_km, width_km])
#         _plot_tr_box(start_coords, be, dims_km=[len_km, width_km])

start_coords = [84, 19]
bearings =[143]
lengths_km = [2000]
length_km = 1000 
width_km = 1350

def _plot_hov_box_loop(start_coords, bearings, lengths_km, flip_x=False): 
    for len_km in lengths_km: 
        for be in bearings: 
            _plot_ang_hov(start_coords, be, dims_km=[len_km, width_km], flip_x=flip_x)
            _plot_tr_box(start_coords, be, dims_km=[len_km, width_km])


_plot_hov_box_loop(start_coords, bearings, lengths_km) 

# _plot_ang_hov(start_coords, be, dims_km=[len_km, width_km])
# _plot_tr_box(start_coords, be, dims_km=[len_km, width_km])