from src.common import * 
import src.plot_utils as p_utils 
from matplotlib.colors import BoundaryNorm, PowerNorm
p_utils.apply_plot_style()
from src.lat_lon.lat_lon_utils import cached_monthly_mean, cached_daily_mean, cached_time_mean,\
      sims_dict, DY3DIR, get_precip
from src.imerg.imerg_loaders import load_imerg
from src.regions import location_dict
import os
import colormaps as cm 
from src.plot_utils import stacked_map_figure
from src.general_utils import reorder_sims
import src.regions as REGIONS

# p_utils.apply_plot_style()
# plt.rcParams.update({'axes.spines.right': True, 
#                      'lines.linewidth': 3, 
#                      'axes.facecolor':  'white',
#                      'grid.color': 'white',
#                      'axes.grid': False,
#                      'axes.spines.top': True, })


model_base_dir = "/gws/ssde/j25a/ncas_climate/vol1/users/jtodd/data/glm"




# region = "INDIA"
start_print, end_print = "20200601", "20200930"

sims = ll.find_sims([DY3DIR])
model_names = ll.get_sim_ids(sims_dict)
title_names = list(sims_dict.keys())
colors = [sims_dict[sim]['color'] for sim in title_names]


# lon1, lon2 = 55, 100

def _plot_daily_precip_INDIA(months=[6, 7, 8, 9], latitudes=[10, 20]): 
    """Only possible with the months as given so far
    Latitude: any reasonable [low_lat, high_lat] pair within the INDIAN region
                                                 (at the moment)
    
    """
    month_names = [g_utils.monthDict[mo] for mo in months]
    lat1, lat2 = latitudes
    # imerg = load_imerg("2020-06-01", "2020-09-30")
    imerg_color = 'limegreen'

    print("filtering IMERG by longitude")
    imerg_map = cached_daily_mean(lambda: load_imerg("2020-06-01", "2020-09-30").precipitation,
                                     "imerg", lon1, lon2, 24, start_print, 
                                end_print)

    print("setting up model precip cache")
    model_precip_cache = {}
    for mname in model_names: ## change back to model_names
        print("processing {mname} data")
        access_name = mname.split('.')[1]
        in_dir = f"{model_base_dir}/{access_name}/precip/{region}"
        precip_file = f"{in_dir}/regridded/{start_print}_{end_print}_0p1deg.nc"
        if not os.path.exists(precip_file): 
                    precip_file = f'{in_dir}/raw/{start_print}_{end_print}.nc'
                    if not os.path.exists(precip_file): 
                        raise FileNotFoundError(f'No precip file found for {mname} in {in_dir}')
        # da = xr.open_dataset(precip_file, chunks={'time': 240}).precipitation
        model_precip_cache[mname] = cached_daily_mean(lambda p=precip_file: get_precip(p), access_name,
                                                         lon1, lon2, 24, start_print, 
                                                        end_print)

    proj = ccrs.PlateCarree()
    fig, axs = plt.subplots(2, 3, figsize=(18, 10), 
                            sharey=True, sharex=True, subplot_kw={'projection': proj}) 

    ax1, ax2, ax3, ax4, ax5, ax6 = axs.flatten()


    panels = [('IMERG', imerg_map, ax1)]
    panels += [(sim, model_precip_cache[mname], ax) for mname, sim, ax in 
            zip(model_names, list(sims_dict.keys()), [ax2, ax3, ax4, ax5, ax6])]

    cmap = 'viridis'
    levels = [0, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    cmap = plt.get_cmap('viridis', len(levels) - 1)  
    cmap = cm.ice_r # one colour per bin
    # norm = BoundaryNorm(levels, ncolors=cmap.N)
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=64)
    for title, da, ax in panels: 
        ax.set_extent([lon1, lon2, da.latitude.min()+0.1, da.latitude.max()+0.1], crs=proj)
        pm = ax.pcolormesh(da.longitude, da.latitude, da, cmap=cmap, norm=norm,
                                   shading='nearest', transform=proj)
        ax.set_title(title)
        p_utils.add_map_features(ax)
        
    plt.tight_layout()
    ticks = [0, 1, 2, 4, 8, 16, 32]
    cbar_ax = fig.add_axes([0.9, 0.1, 0.02, 0.8])  # placeholder, gets resized
    cbar = fig.colorbar(pm, cax=cbar_ax, ticks=ticks, extend='max', label='Precipitation [mm day$^{-1}$]')
    p_utils.match_colorbar_to_axes(fig, cbar, axs, orientation='vertical', 
                                    width_fraction=0.6)       
    filename = f'../figs/maps/JJAS_mean_daily_precip_INDIA' 
    plt.savefig(filename) 
    plt.savefig(filename + '.png', dpi=600)

start, end = "20200601", "20200930"
tropics_dir = "/gws/ssde/j25a/ncas_climate/vol1/users/jtodd/data/imerg7_LON-41_106_LAT-1_41_sfc_30m/raw"

imerg_on_60km = '/gws/ssde/j25a/ncas_climate/vol1/users/jtodd/data/imerg7_sfc_30m/TROPICS/imerg_on_60km.nc'
def _plot_daily_precip_TROPICS(region_cfg, months:list, imerg_dir=None, anomaly_from_imerg=False): 
    """Only possible with the months as given so far
    Latitude: any reasonable [low_lat, high_lat] pair within the INDIAN region
                                                 (at the moment)
    
    """
    month_names = [g_utils.monthDict[mo] for mo in months]
    lon_min, lon_max, lat_min, lat_max = \
                (region_cfg[k] for k in ('lon_min', 'lon_max', 'lat_min', 'lat_max'))
                    
    lon_min = lon_min - 360 if lon_min > lon_max else lon_min
    lon1 = lon_min
    lon2 = lon_max
    # imerg = load_imerg("2020-06-01", "2020-09-30")
    imerg_color = 'limegreen'

    print("filtering IMERG by longitude")
    imerg_map = cached_time_mean(lambda: load_imerg("2020-06-01", "2020-09-30", data_dir=imerg_dir).precipitation,
                                     "imerg", lon_min, lon_max, 24, start_print, 
                                end_print, months=months)

    print("setting up model precip cache")

    model_precip_cache = {}
    for mname in model_names: 
        print(f"processing {mname} data")
        access_name = mname.split('.')[1]
        in_dir = f"{model_base_dir}/{access_name}/precip/{region}"
        precip_file = f"{in_dir}/regridded/{start_print}_{end_print}.nc"
        print(f"{precip_file}")
        if not os.path.exists(precip_file): 
            precip_file = f'{in_dir}/raw/{start_print}_{end_print}.nc'
            if not os.path.exists(precip_file): 
                raise FileNotFoundError(f'No precip file found for {mname} in {in_dir}')
        
        model_precip_cache[mname] = cached_time_mean(lambda p=precip_file: get_precip(p),\
                                access_name, lon_min, lon_max,24, start_print, 
                                                        end_print, months)

    proj = ccrs.PlateCarree()
    fig, axs, cax = stacked_map_figure(6, lon1, lon2, lat_min, lat_max,W=7, gap=0.4 )
    
    ax1, ax2, ax3, ax4, ax5, ax6 = axs

    reorder = [0, 2, 3, 1, 4]
    reordered_mnames, reordered_sims = reorder_sims(model_names, sims_dict, reorder)


    panels = [('IMERG', imerg_map, ax1)]
    panels += [(sim, model_precip_cache[mname], ax) for mname, sim, ax in 
            zip(reordered_mnames, reordered_sims, [ax2, ax3, ax4, ax5, ax6])]

    if anomaly_from_imerg: 
        cmap = 'BrBG'
        cbar_label = 'Precipitation anomaly [mm day$^{-1}$]'
        cbar_kw    = {}
        levels = [-8, -4, -2, -1, 1, 2, 4, 8]      # symmetric about 0, units of your anomaly
        n_colours = len(levels) + 1                 # (len-1) interior bins + 2 extension colours

        cmap = plt.get_cmap('BrBG', n_colours)      # sample the map into n_colours discrete colours
        norm = BoundaryNorm(levels, ncolors=cmap.N, extend='both')
        # field_tag = 'first_harmonic_phase'
        start_letter = 'g'
        ticks = levels
            
    
    else: 
        cmap = cm.ice_r
        cbar_label = r'Precipitation [mm day$^{-1}$]'
        cbar_kw    = {'extend': 'max'}
        norm=PowerNorm(gamma=0.5, vmin=0, vmax=64)
        # field_tag = 'first_harmonic_amplitude'
        start_letter = 'a'
        ticks = [0, 1, 2, 4, 8, 16, 32]

    imerg_on_coarse = {r'GAL9$_{\mathrm{60km}}$': xr.open_dataarray(imerg_on_60km).load()}
    # cmap = 'viridis'
    levels = [0, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    # cmap = plt.get_cmap('Blues', len(levels) - 1)  
    title_fontsize=15
    for title, da, ax in panels:
        ax.set_extent([lon1, lon2, -30, 30], crs=proj)
        if anomaly_from_imerg:
            if 'IMERG' in title:
                ax.set_visible(False); continue      # or plot it elsewhere
            if da.sizes == imerg_map.sizes:
                ref = imerg_map.reindex_like(da, method='nearest', tolerance=0.01)
            else:
                ref = imerg_on_coarse[title].reindex_like(da, method='nearest', tolerance=0.01)
            da = da - ref
        pm = ax.pcolormesh(da.longitude, da.latitude, da, cmap=cmap, norm=norm,
                                shading='nearest', transform=proj)
        ax.set_title(title)
        p_utils.add_map_features(ax)

    


    plt.tight_layout()
          
    p_utils.label_subplots(axs, fontsize=title_fontsize+3, start=start_letter)
    fig.colorbar(pm, cax=cax, ticks=ticks, orientation='horizontal', label=cbar_label, **cbar_kw)
    filename = f'../figs/maps/JJAS_mean_daily_precip_{region}' 
    
    if anomaly_from_imerg: 
        filename += '_anom_from_IMERG'
    
    plt.savefig(filename) 
    plt.savefig(filename + '.pdf', dpi=300)
    # plt.savefig(filename + '.png', dpi=600)
region="TROPICS"
imerg_dir = f"/gws/ssde/j25a/ncas_climate/vol1/users/jtodd/data/imerg7_sfc_30m/{region}/raw"
_plot_daily_precip_TROPICS(region_cfg=REGIONS.DOMAINS['TROPICS'], months=[6, 7, 8, 9], imerg_dir=imerg_dir, anomaly_from_imerg=False)
_plot_daily_precip_TROPICS(region_cfg=REGIONS.DOMAINS['TROPICS'], months=[6, 7, 8, 9], imerg_dir=imerg_dir, anomaly_from_imerg=True)


def plot_precip_dist(region_cfg, months:list, imerg_dir=None, anomaly_from_imerg=False): 
    """
    
    """