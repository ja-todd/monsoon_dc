from src.common import *
import src.lat_lon.lat_lon_utils as ll
from src.lat_lon.lat_lon_utils import sims_dict, DY3DIR,\
      cached_monthly_1h_diurnal, get_precip
from src.imerg.imerg_loaders import load_imerg
import numpy as np
import pandas as pd
import src.plot_utils as p_utils 
import cartopy.crs as ccrs
import src.regions as REGIONS
import os
from src.plot_utils import draw_box

# MODEL_NAMES, REGION_CFG, COLORS = p_utils.plot_var_setup(region='india')
mnames = models.get_model_names()
p_utils.apply_plot_style()

model_base_dir = "/gws/ssde/j25a/ncas_climate/vol1/users/jtodd/data/glm"




region = "TROPICS"
start_print, end_print = "20200601", "20200930"

sims = ll.find_sims([DY3DIR])
model_names = ll.get_sim_ids(sims_dict)
title_names = list(sims_dict.keys())
colors = [sims_dict[sim]['color'] for sim in title_names]

def phase_map(da, phase_mask=False): 
    da = da.load()
    amp, phase_utc = g_utils.first_harmonic(da, dim='hour')
    mean = da.mean('hour')
    rel_amp = amp/mean
    mask = (rel_amp > 0.1) & (mean > 0.1)
    phase_lst = (phase_utc + da.longitude/ 15) % 24 ## 15 = 24/360 

    phase_return = phase_lst
    if phase_mask: 
        phase_return = phase_lst.where(mask)

    return xr.Dataset({
        'phase':phase_return, 
        'amp': amp, 
        'rel_amp': rel_amp.where(mask), 
        'mean': mean
    })


def reorder_sims(reorder): 
    reordered_mnames = [model_names[i] for i in reorder]
    reordered_sims = [list(sims_dict.keys())[i] for i in reorder]

    return reordered_mnames, reordered_sims

def stacked_map_figure(n, lon1, lon2, lat1, lat2, W=7.0,
                       left=0.07, right=0.98, title_h=0.28, gap=0.18,
                       cbar_h=0.9, top=0.1):
    AR = (lon2 - lon1) / (lat2 - lat1)
    w_ax = (right - left) * W            # axes width, inches
    h_ax = w_ax / AR                     # axes height, inches (true geometry)
    H = top + n * (h_ax + title_h + gap) + cbar_h
    fig = plt.figure(figsize=(W, H))
    proj = ccrs.PlateCarree()
    axes = []
    for i in range(n):
        y_top = H - top - i * (h_ax + title_h + gap) - title_h
        ax = fig.add_axes([left, (y_top - h_ax) / H, right - left, h_ax / H],
                          projection=proj)
        ax.set_extent([lon1, lon2, lat1, lat2], crs=proj)
        axes.append(ax)
    cax = fig.add_axes([left, 0.3 / H, right - left, 0.18 / H])   # wide, thin bar
    return fig, axes, cax

def _plot_tr_box(start_coords, bearing, dims_km): 
    lon0, lat0 = start_coords
    length_km, width_km  = dims_km
    fig, axs = plt.subplots(subplot_kw={'projection': ccrs.PlateCarree()})
    draw_box(axs, lon0, lat0, bearing, length_km, 
            width_km)

## best box coords 
start_coords = [84, 19]
bearing = 143
len_km = 2000
wid_km = 1350


def harmonic_diurnal_cycle_region(region_cfg, months:list, phase=True, plot_box=True): 
    month_names = [g_utils.monthDict[m]['month'] for m in months]
    # print(month_names)
    season_string = month_names[0]
    if len(months) > 1: 
        season_string = ''.join(month_names)[::3]
    region_name = region_cfg['display']
    lon_min, lon_max, lat_min, lat_max = \
            (region_cfg[k] for k in ('lon_min', 'lon_max', 'lat_min', 'lat_max'))
                
    lon_min = lon_min - 360 if lon_min > lon_max else lon_min
    lon1 = lon_min
    lon2 = lon_max

    print(lon1, lon2)

    print("filtering IMERG by longitude")
    imerg_map = cached_monthly_1h_diurnal(lambda: load_imerg("2020-06-01", "2020-09-30").precipitation,\
                             "imerg", lon1, lon2, start_print, end_print, months)

    days = xr.DataArray([30, 31, 31, 30], dims='month', coords={'month': months})
    imerg_1h = imerg_map.weighted(days).mean('month')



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
        
        model_precip_cache[mname] = cached_monthly_1h_diurnal(lambda p=precip_file: get_precip(p),\
                             access_name, lon1, lon2, start_print, 
                                                        end_print, months)

    proj = ccrs.PlateCarree()
    fig, axs = plt.subplots(2, 3, figsize=(18, 9), 
                            sharey=True, sharex=True, subplot_kw={'projection': proj}) 

    ax1, ax2, ax3, ax4, ax5, ax6 = axs.flatten()
    # ax6.set_visible(False)


    reorder = [0, 2, 3, 1, 4]
    new_mnames, new_sims = reorder_sims(reorder)

    panels = [('IMERG', imerg_1h, ax1)]
    panels += [(sim, model_precip_cache[mname], ax) for mname, sim, ax in 
            zip(new_mnames, new_sims, [ax2, ax3, ax4, ax5, ax6])]

    if phase: 
        cmap, norm = p_utils.diurnal_harmonic_phase_cmap()
        cbar_label = 'Hour [LST]'
        cbar_kw    = {}
        tag = 'first_harmonic'

    else: 
        cmap, norm = p_utils.diurnal_harmonic_amp_cmap()
        cbar_label = r'Diurnal amplitude [mm day$^{-1}$]'
        cbar_kw    = {'extend': 'max'}
        tag = 'first_harmonic_amplitude'


    for title, da, ax in panels: 
        print(f'plotting {title}')
        da = da.weighted(days).mean('month')
        if '60' in title: 
            da = da * 3600
        out = phase_map(da)
        field = out.phase if phase else out.amp * 24
        # if not '60' in title:
            # field = field.isel(longitude=slice(None, None, 2), latitude=slice(None, None, 2))
        print(type(field), field.dims)
        ax.set_title(title, fontsize=25)
        ax.set_extent([55, 100, 0, 34.9], crs=proj)
        pm = ax.pcolormesh(field.longitude, field.latitude, field, cmap=cmap, norm=norm, 
                           shading='nearest', transform=proj)

        p_utils.add_map_features(ax)

    hov_lon, hov_lat = start_coords

    if phase:
        if plot_box:
            draw_box(ax1, hov_lon, hov_lat, bearing, len_km, wid_km, color='black', linewidth=3)

    plt.tight_layout()
    cbar_ax = fig.add_axes([0.9, 0.1, 0.02, 0.8])  # placeholder, gets resized
    cbar = fig.colorbar(pm, cax=cbar_ax, label=cbar_label, **cbar_kw)
    p_utils.label_subplots(axs, fontsize=28)
    p_utils.match_colorbar_to_axes(fig, cbar, axs, orientation='vertical', 
                                   width_fraction=0.8, offset=0.04)       
    filename = f'../figs/diurnal_cycle/{season_string}_mean_{tag}_{region_name}' 
    plt.savefig(filename) 
    # plt.savefig(filename + '.png', dpi=300)



def harmonic_diurnal_cycle_TROPICS(region_cfg, months:list, phase=True, imerg_dir=None, phase_mask=False): 
    month_names = [g_utils.monthDict[m]['month'] for m in months]
    # print(month_names)
    season_string = month_names[0]
    if len(months) > 1: 
        season_string = ''.join(month_names)[::3]
    region_name = region_cfg['display']
    lon_min, lon_max, lat_min, lat_max = \
            (region_cfg[k] for k in ('lon_min', 'lon_max', 'lat_min', 'lat_max'))
                
    lon_min = lon_min - 360 if lon_min > lon_max else lon_min
    lon1 = lon_min
    lon2 = lon_max


    print("filtering IMERG by longitude")
    imerg_map = cached_monthly_1h_diurnal(lambda: load_imerg("2020-06-01", "2020-09-30", data_dir=imerg_dir).precipitation,\
                             "imerg", lon1, lon2, start_print, end_print, months)

    days = xr.DataArray([30, 31, 31, 30], dims='month', coords={'month': months})
    imerg_1h = imerg_map.weighted(days).mean('month')

    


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
        
        model_precip_cache[mname] = cached_monthly_1h_diurnal(lambda p=precip_file: get_precip(p),\
                             access_name, lon1, lon2, start_print, 
                                                        end_print, months)

    proj = ccrs.PlateCarree()
    # fig, axs = plt.subplots(6, 1, figsize=(7, 11), 
    #                         sharey=True, sharex=True, subplot_kw={'projection': proj}) 

    fig, axs, cax = stacked_map_figure(6, lon1, lon2, lat_min, lat_max,W=7 )

    ax1, ax2, ax3, ax4, ax5, ax6 = axs
    # ax6.set_visible(False)

    reorder = [0, 2, 3, 1, 4]
    reordered_mnames, reordered_sims = reorder_sims(reorder)

    panels = [('IMERG', imerg_1h, ax1)]
    panels += [(sim, model_precip_cache[mname], ax) for mname, sim, ax in 
            zip(reordered_mnames, reordered_sims, [ax2, ax3, ax4, ax5, ax6])]

     

    if phase: 
        cmap, norm = p_utils.diurnal_harmonic_phase_cmap()
        cbar_label = 'Hour [LST]'
        cbar_kw    = {}
        field_tag = 'first_harmonic_phase'
        start_letter = 'g'
        

    else: 
        cmap, norm = p_utils.diurnal_harmonic_amp_cmap()
        cbar_label = r'Diurnal amplitude [mm day$^{-1}$]'
        cbar_kw    = {'extend': 'max'}
        field_tag = 'first_harmonic_amplitude'
        start_letter = 'a'

    if phase_mask:
        mask_tag = '_mask_on'
    else: 
        mask_tag = '_mask_off'

    field_tag = field_tag + mask_tag
    title_fontsize=15
    for title, da, ax in panels: 
        print(f'plotting {title}')
        da = da.weighted(days).mean('month')
        out = phase_map(da, phase_mask=phase_mask)
        field = out.phase if phase else out.amp * 24
        field = field.isel(longitude=slice(None, None, 3), latitude=slice(None, None, 3))
        print(type(field), field.dims)
        ax.set_title(title, fontsize=title_fontsize-2)
        ax.set_extent([lon1, lon2, lat_min+0.1, lat_max-0.1], crs=proj)
        # ax.set_aspect('auto')
        pm = ax.pcolormesh(field.longitude, field.latitude, field, cmap=cmap, norm=norm, 
                           shading='nearest', transform=proj, rasterized=True)

        p_utils.add_map_features(ax)

    plt.tight_layout()
    # cbar_ax = fig.add_axes([0.9, 0.1, 0.02, 0.8])  # placeholder, gets resized
    # cbar = fig.colorbar(pm, cax=cbar_ax, label=cbar_label, **cbar_kw)
    p_utils.label_subplots(axs, fontsize=title_fontsize+3, start=start_letter)
    fig.colorbar(pm, cax=cax, orientation='horizontal', label=cbar_label, **cbar_kw)
    # p_utils.match_colorbar_to_axes(fig, cbar, axs, orientation='vertical', 
    #                                width_fraction=0.5, offset=0.04)       
    filename = f'../figs/diurnal_cycle/{season_string}_mean_{field_tag}_{region_name}' 
    plt.savefig(filename) 
    # plt.savefig(filename + '.png', dpi=300)
    print("figure made")

imerg_dir = f"/gws/ssde/j25a/ncas_climate/vol1/users/jtodd/data/imerg7_sfc_30m/{region}/raw"
# harmonic_diurnal_cycle_TROPICS(region_cfg=REGIONS.DOMAINS['TROPICS'],
#                                 months=[6, 7, 8, 9], phase=True, phase_mask=False, imerg_dir=imerg_dir)
# harmonic_diurnal_cycle_TROPICS(region_cfg=REGIONS.DOMAINS['TROPICS'],
#                                 months=[6, 7, 8, 9], phase=False, phase_mask=False, imerg_dir=imerg_dir)
# harmonic_diurnal_cycle_TROPICS(region_cfg=REGIONS.DOMAINS['TROPICS'],
#                                 months=[6, 7, 8, 9], phase=True, phase_mask=True, imerg_dir=imerg_dir)


harmonic_diurnal_cycle_region(region_cfg=REGIONS.DOMAINS['india'], months=[6, 7, 8, 9], phase=True, plot_box=True)
# harmonic_diurnal_cycle_region(region_cfg=REGIONS.DOMAINS['india'], months=[6, 7, 8, 9], phase=False)