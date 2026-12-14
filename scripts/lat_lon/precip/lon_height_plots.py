from src.common import * 
import src.lat_lon.lat_lon_utils as ll
from src.lat_lon.lat_lon_utils import DY3DIR, sims_dict,\
            cached_time_mean, cached_monthly_3h_diurnal, cached_monthly_mean
import src.plot_utils as p_utils 
from src.imerg.imerg_loaders import load_imerg
from src.regions import location_dict
import os

p_utils.apply_plot_style()
plt.rcParams.update({'axes.spines.right': True, 
                     'lines.linewidth': 3, 
                     'axes.facecolor':  'white',
                     'grid.color': 'white',
                     'axes.grid': False,
                     'axes.spines.top': True, })


model_base_dir = "/gws/ssde/j25a/ncas_climate/vol1/users/jtodd/data/glm"




region = "INDIA"
start_print, end_print = "20200601", "20200930"

sims = ll.find_sims([DY3DIR])
model_names = ll.get_sim_ids(sims_dict)[:4]
title_names = list(sims_dict.keys())[:4]
colors = [sims_dict[sim]['color'] for sim in title_names]



### plot longitude bounds
lon1, lon2 = 65, 85


def filter_month(da, month): 
    return da.where(da.time.dt.month.isin(month), drop=True)

def plot_orog_precip_season_locations(): 
    
    imerg = load_imerg("2020-06-01", "2020-09-30")
    imerg_color = 'limegreen'

    print("filtering IMERG by longitude")
    imerg_map = cached_time_mean(imerg.precipitation, "imerg", lon1, lon2, 24, start_print, 
                                end_print)

    print("setting up model precip cache")
    model_precip_cache = {}
    for mname in model_names: 
        access_name = mname.split('.')[1]
        in_dir = f"{model_base_dir}/{access_name}/precip/{region}"
        precip_file = f"{in_dir}/regridded/{start_print}_{end_print}_0p1deg.nc"
        da = xr.open_dataset(precip_file, chunks={'time': 240}).precipitation
        model_precip_cache[mname] = cached_time_mean(da, access_name, lon1, lon2, 24, start_print, 
                                                     end_print)

    print("model precip cache built")
    
    n2560_orog = ll.get_orography(model_names[0])
    orog = n2560_orog.sel(longitude=slice(lon1, lon2))

    print("got orography, setting up figure")
    fig, axs = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
    ax1, ax2, ax3, ax4 = axs.flatten()
    # axt1, axt2, axt3, axt4 = [_ax.twinx() for _ax in axs.flatten()]

    for lo, ax in zip(list(location_dict.keys()), axs.flatten()): 
        # print(ax)
        print(f"plotting for {lo} latitudes")
        lat1, lat2 = location_dict[lo]['latitudes']
        orog_lat_sl = orog.sel(latitude=slice(lat1, lat2))
        orog_mean       = orog_lat_sl.mean(dim='latitude')  
        orog_lons = orog_mean.longitude
        fill      = ax.fill_between(orog_lons, 0, orog_mean, color='grey')
        ax.set_ylim(0, 2000)
        im_pr = ll.latitude_mean(imerg_map, lat1, lat2)
        ax_twin = ax.twinx()
        ax_twin.plot(im_pr.longitude, im_pr, color='blue', linestyle='--')
        ax_twin.set_ylim(0,  60)
        
        ax.set_xlim(lon1, lon2)
        ax.set_title(lo)
        for mname, sim in zip(model_names, list(sims_dict.keys())[:4]): 
            print(f"plotting {mname} precip")
            ds = model_precip_cache[mname]
            ds_mean = ll.latitude_mean(ds, lat1, lat2)
            color = sims_dict[sim]['color']
            ax_twin.plot(ds_mean.longitude, ds_mean, color=color)

    ## plot model name lines    
    for color, name in zip(colors, title_names): 
        ax1.plot([], [], color=color, label=name)

    ## imerg line for legend
    ax1.plot([], [], color='blue', linestyle='--', label='IMERG')

    for _ax in [ax3, ax4]: 
        _ax.set_xlabel('Longitude [$\\degree$ E]')
        _ax.set_xticks(np.arange(lon1, lon2 + 2.5, 2.5))
    for _ax in [ax1, ax3]: 
        _ax.set_ylabel('Height [m]')
    # for _ax in [axt2, axt4]: 
    #     _ax.set_ylabel('Precipitation [mm day$^{-1}$]')
    
    
    p_utils.label_subplots(axs, y_offset=1.03)
    p_utils.centre_legend_above(fig, axs, ncols=5, y_offset=1.06)
    plt.savefig(f'../figs/vertical_structure/precip_orog_locations_{start_print}_{end_print}_mean')


def plot_orog_precip_season(latitudes=[10, 20]): 
    
    imerg = load_imerg("2020-06-01", "2020-09-30")
    lat1, lat2 = latitudes

    print("filtering IMERG by longitude")
    imerg_map = cached_time_mean(imerg.precipitation, "imerg", lon1, lon2, 24, start_print, 
                                end_print)

    print("setting up model precip cache")
    model_precip_cache = {}
    for mname in model_names: 
        access_name = mname.split('.')[1]
        in_dir = f"{model_base_dir}/{access_name}/precip/{region}"
        precip_file = f"{in_dir}/regridded/{start_print}_{end_print}_0p1deg.nc"
        da = xr.open_dataset(precip_file, chunks={'time': 240}).precipitation
        model_precip_cache[mname] = cached_time_mean(da, access_name, lon1, lon2, 24, start_print, 
                                                     end_print)

    print("model precip cache built")
    
    n2560_orog = ll.get_orography(model_names[0])
    orog = n2560_orog.sel(longitude=slice(lon1, lon2))
    orog_lat_sl = orog.sel(latitude=slice(lat1, lat2))
    orog_mean       = orog_lat_sl.mean(dim='latitude')  
    orog_lons = orog_mean.longitude
    print("got orography, setting up figure")

    fig, ax = plt.subplots(figsize=(6, 4))
    
    fill      = ax.fill_between(orog_lons, 0, orog_mean, color='grey')
    ax.set_ylim(0, 2000)
    im_pr = ll.latitude_mean(imerg_map, lat1, lat2)
    ax_twin = ax.twinx()
    ax_twin.plot(im_pr.longitude, im_pr, color='blue', linestyle='--')
    ax_twin.set_ylim(0,  40)
    
    ax.set_xlim(lon1, lon2)
    for mname, sim in zip(model_names, list(sims_dict.keys())[:4]): 
        print(f"plotting {mname} precip")
        ds = model_precip_cache[mname]
        ds_mean = ll.latitude_mean(ds, lat1, lat2)
        color = sims_dict[sim]['color']
        ax_twin.plot(ds_mean.longitude, ds_mean, color=color)

    ## plot model name lines    
    for color, name in zip(colors, title_names): 
        ax.plot([], [], color=color, label=name)

    ## imerg line for legend
    ax.plot([], [], color='blue', linestyle='--', label='IMERG')

    ax.set_xlabel('Longitude [$\\degree$E]')
    ax.set_xticks(np.arange(lon1, lon2 + 2.5, 2.5))
     
    ax.set_ylabel('Height [m]')
    ax_twin.set_ylabel(r'Precipitation [mm day$^{-1}$]')
    
    p_utils.label_subplots(ax, y_offset=1.03)
    p_utils.centre_legend_above(fig, ax, ncols=5, y_offset=1.06)
    plt.savefig(f'../figs/vertical_structure/precip_orog_{start_print}_{end_print}_mean')


ral3_list = [model_names[0] for i in model_names]


def plot_precip_seasonal_cycle(months=[6, 7, 8, 9], latitudes=[10, 20]): 
    """Only possible with the months as given so far
    Latitude: any reasonable [low_lat, high_lat] pair within the INDIAN region
                                                 (at the moment)
    
    """
    month_names = [g_utils.monthDict[mo] for mo in months]
    lat1, lat2 = latitudes
    imerg = load_imerg("2020-06-01", "2020-09-30")
    imerg_color = 'limegreen'

    print("filtering IMERG by longitude")
    imerg_map = cached_monthly_mean(imerg.precipitation, "imerg", lon1, lon2, 24, start_print, 
                                end_print)

    print("setting up model precip cache")
    model_precip_cache = {}
    for mname in model_names: ## change back to model_names
        access_name = mname.split('.')[1]
        in_dir = f"{model_base_dir}/{access_name}/precip/{region}"
        precip_file = f"{in_dir}/regridded/{start_print}_{end_print}_0p1deg.nc"
        da = xr.open_dataset(precip_file, chunks={'time': 240}).precipitation
        model_precip_cache[mname] = cached_monthly_mean(da, access_name, lon1, lon2, 24, start_print, 
                                                        end_print)

    print("model precip cache built")
    
    n2560_orog = ll.get_orography(model_names[0])
    orog = n2560_orog.sel(longitude=slice(lon1, lon2))
    orog_lat_sl = orog.sel(latitude=slice(lat1, lat2))
    orog_mean       = orog_lat_sl.mean(dim='latitude')  
    orog_lons = orog_mean.longitude


    print("got orography, setting up figure")
    fig, axs = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
    ax1, ax2, ax3, ax4 = axs.flatten()

    twins = []
    for month, ax in zip(months, axs.flatten()): 
        month_name = g_utils.monthDict[month]
        
        fill      = ax.fill_between(orog_lons, 0, orog_mean, color='grey')
        ax.set_ylim(0, 2000)

        imerg_mon = imerg_map.sel(month=month)
        im_pr = ll.latitude_mean(imerg_mon, lat1, lat2)
        ax_twin = ax.twinx()
        twins.append(ax_twin)
        ax_twin.plot(im_pr.longitude, im_pr, color='blue', linestyle='--')
        ax_twin.set_ylim(0,  55)
    
        ax.set_xlim(lon1, lon2)
        ax.set_title(month_name)
        for mname, sim in zip(model_names, list(sims_dict.keys())[:4]): 
            print(f"plotting {mname} precip")
            ds = model_precip_cache[mname]
            ds_mon = ds.sel(month=month)
            ds_mean = ll.latitude_mean(ds_mon, lat1, lat2)
            color = sims_dict[sim]['color']
            ax_twin.plot(ds_mean.longitude, ds_mean, color=color)

    for color, name in zip(colors, title_names): 
        ax1.plot([], [], color=color, label=name)
    
        ## imerg line for legend
    ax1.plot([], [], color='blue', linestyle='--', label='IMERG')

    for _ax in axs.flatten(): 
        
        _ax.set_xticks(np.arange(lon1, lon2 + 5, 5))

    fig.supxlabel('Longitude [$\\degree$ E]')
    
    ax1.set_ylabel('Height [m]')
    twins[-1].set_ylabel(r'Precipitation [mm day$^{-1}$]')
    for t in twins[:-1]: 
            t.tick_params(axis='y', labelright=False)
    twins[-1].set_yticks(np.arange(0, 60, 5))
    
    p_utils.label_subplots(axs, y_offset=1.03)
    p_utils.centre_legend_above(fig, axs, ncols=5, y_offset=1.06)
    plt.savefig(f'../figs/vertical_structure/precip_orog_'\
                f'{month_names[0]}-{month_names[-1]}_latitudes_{lat1}_{lat2}')    


def plot_precip_diurnal_cycle(months=[6, 7, 8, 9], latitudes=[10, 20], longitudes=[lon1, lon2]): 
    """Only possible with the months as given so far
    Latitude: any reasonable [low_lat, high_lat] pair within the INDIAN region
                                                 (at the moment)
    
    """
    month_names = [g_utils.monthDict[mo] for mo in months]
    lon1, lon2 = longitudes
    lat1, lat2 = latitudes
    imerg = load_imerg("2020-06-01", "2020-09-30")

    print("filtering IMERG by longitude")
    imerg_map = cached_monthly_3h_diurnal(imerg.precipitation, "imerg", lon1, lon2, start_print, 
                                end_print, months)

    days = xr.DataArray([30, 31, 31, 30], dims='month', coords={'month': months})
    imerg_3h = imerg_map.weighted(days).mean('month')

    print("setting up model precip cache")
    model_precip_cache = {}
    for mname in model_names: ## change back to model_names
        access_name = mname.split('.')[1]
        in_dir = f"{model_base_dir}/{access_name}/precip/{region}"
        precip_file = f"{in_dir}/regridded/{start_print}_{end_print}_0p1deg.nc"
        da = xr.open_dataset(precip_file, chunks={'time': 240}).precipitation
        model_precip_cache[mname] = cached_monthly_3h_diurnal(da, access_name, lon1, lon2, start_print, 
                                                        end_print, months)

    print("model precip cache built")
        
    n2560_orog = ll.get_orography(model_names[0])
    orog = n2560_orog.sel(longitude=slice(lon1, lon2))
    orog_lat_sl = orog.sel(latitude=slice(lat1, lat2))
    orog_mean       = orog_lat_sl.mean(dim='latitude')  
    orog_lons = orog_mean.longitude


    print("got orography, setting up figure")
    fig, axs = plt.subplots(2, 4, figsize=(15, 7), sharey=True, constrained_layout=True)
    ax1, _, _, _, _, _, _, _ = axs.flatten()

    twins = []


    hours = np.arange(0, 24, 3)
    hr_labels = [
    f'{(h + 5) % 24:02d}{30 if h % 1 == 0 else 0:02d} IST'
    for h in hours
    ]
    for hour, hr_label, ax in zip(hours, hr_labels, axs.flatten()): 
        
        
        fill      = ax.fill_between(orog_lons, 0, orog_mean, color='grey')
        ax.set_ylim(0, 50)

        imerg_h = imerg_3h.sel(hour=hour)
        im_pr = ll.latitude_mean(imerg_h, lat1, lat2)
        ax_twin = ax.twinx()
        twins.append(ax_twin)
        ax_twin.plot(im_pr.longitude, im_pr, color='blue', linestyle='--')
        ax_twin.set_ylim(0,  2)
        # ax_twin.set_yticks([])
        
        
        ax.set_xlim(lon1, lon2)
        ax.set_title(hr_label)
        for mname, sim in zip(model_names, list(sims_dict.keys())[:4]): 
            print(f"plotting {mname} precip")
            ds = model_precip_cache[mname]
            ds = ds.weighted(days).mean('month')
            ds_hr = ds.sel(hour=hour)
            ds_mean = ll.latitude_mean(ds_hr, lat1, lat2)
            color = sims_dict[sim]['color']
            ax_twin.plot(ds_mean.longitude, ds_mean, color=color)

    for color, name in zip(colors, title_names): 
        ax1.plot([], [], color=color, label=name)
        
            ## imerg line for legend
    ax1.plot([], [], color='blue', linestyle='--', label='IMERG')

    for _ax in axs[1, :]: 
        # _ax.set_xlabel('Longitude [$\\degree$E]')
        _ax.set_xticks(np.arange(lon1, lon2 + 5, 5))
    for _ax in axs[0, :]: 
        _ax.tick_params(axis='x', labelbottom=False)
    
    fig.supxlabel('Longitude [$\\degree$E]')

    nrows, ncols = axs.shape
    for i, t in enumerate(twins):
        last_in_rw = (i % ncols == ncols -1 )
        t.tick_params(axis='y', labelright=last_in_rw)
        if last_in_rw: 
            t.set_yticks(np.arange(0, 2.2, 0.2))

    
    
    for a in axs[:, 0]: 
        a.set_ylabel('Height [m]')
    
        

    # plt.subplots_adjust(hspace=0.2)
    p_utils.label_subplots(axs, y_offset=1.03)
    p_utils.centre_legend_above(fig, axs, ncols=5, y_offset=1.06)
    plt.savefig(f'../figs/vertical_structure/precip_orog_'\
                f'{month_names[0]}-{month_names[-1]}_seasonal_mean_latitudes_{lat1}_{lat2}_3h_DC') 








# plot_orog_precip_season_locations()
# plot_orog_precip_season()

# plot_precip_seasonal_cycle()

plot_precip_diurnal_cycle(latitudes=[10, 15], longitudes=[78, 95])