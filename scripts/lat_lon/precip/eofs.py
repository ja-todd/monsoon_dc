from src.common import *
from src.imerg.imerg_loaders import load_imerg
import ultraplot as uplt 
import numpy as np 
from scipy.ndimage import convolve1d
import os

imerg_base = '/gws/ssde/j25a/ncas_climate/vol1/users/jtodd/data/imerg7India_sfc_30m/raw'
model_base = "/gws/ssde/j25a/ncas_climate/vol1/users/jtodd/data/glm"
tropics_dir = "/gws/ssde/j25a/ncas_climate/vol1/users/jtodd/data/imerg7_LON-41_106_LAT-1_41_sfc_30m/raw"

months = [6, 7, 8, 9]

def lanczos_lowpass_weights(cutoff_period, dt, n): 
    fc = dt / cutoff_period 
    k = np.arange(-n, n+1)
    w = 2 * fc * np.sinc(2 * fc * k) * np.sinc(k/n)

    return w / w.sum()


def plot_imerg_eofs(latitudes, longitudes, months): 
    lat0, lat1 = latitudes 
    lon0, lon1 = longitudes
    f = 'hunt_etal_2020_region_imerg_jjas.nc'

    if os.path.exists(f): 
        print("loading cached file")
        h = xr.open_dataset(f)['precipitation'].load()
    else: 
        print("loading imerg")
        imerg_full = load_imerg('2011', '2020', data_dir=tropics_dir, months=months) # (n_time, n_lat, n_lon)
        print("filtering to region")
        india_im = imerg_full.sel(latitude=slice(lat0, lat1), longitude=slice(lon0, lon1))
        print("resampling")
        h = india_im.resample(time='1h').mean() ## not strictly necessary but good practice
        print("shifting by half an hour")
        h = h.assign_coords(time=h.time + pd.Timedelta(minutes=30))
        pr = h['precipitation'] if 'precipitation' in h else h
        print("removing null dates")
        good = pr.notnull().any(['latitude', 'longitude'])
        h = h.isel(time=np.flatnonzero(good.values))
        f = 'hunt_etal_2020_region_imerg_jjas.nc'
        h.to_netcdf(f + '.tmp')
        os.rename(f + '.tmp', f)
        h = h['precipitation'].load()

    

    print("creating mask for dates without any data")
    mask = np.isfinite(h.values).all(axis=0)

    print("applying lanczos lowpass filter")
    n=96
    w = lanczos_lowpass_weights(48., 1., n)
    blocks, times = [], []
    for yr, g in h.groupby('time.year'): 
        Xg = g.values[:, mask]
        Xf = convolve1d(Xg, w, axis=0, mode='constant')[n:-n]
        blocks.append(Xf[::24])
        times.append(g.time.values[n:-n][::24])
        
    X = np.concatenate(blocks) * 24 ##concat and convert to mm/day
    time_axis = np.concatenate(times)


    print("applying latitude weighting")
    lat = h.latitude.values 
    latw = np.sqrt(np.cos(np.deg2rad(lat)))[:, None] * np.ones(mask.shape)
    wts  = latw[mask]
    Xa = X - X.mean(axis=0)
    Xw = Xa * wts

    print("removing the time mean")
    # Xw = Xw - Xw.mean(axis=0)

    print("SVD")
    U, S, Vt = np.linalg.svd(Xw, full_matrices=False)
    nt = Xw.shape[0] ## num. times
    frac = S**2 / np.sum(S**2)
    print('frac[:10] returns:', frac[:10])

    
    nmodes = 5
    print(f"extracting the first {nmodes} EOFs")
    eofs = np.full((nmodes,) + mask.shape, np.nan)
    for k in range(nmodes): 
        eofs[k][mask] = Vt[k] / wts
    
    print("and PCs")
    pcs = U[:, :nmodes] * S[:nmodes]
    pcs_norm = (pcs[:, :3] - pcs[:, :3].mean(axis=0)) / pcs[:, :3].std(axis=0)

    #------------
    reg = np.full((3,) + mask.shape, np.nan)
    for k in range(3): 
        reg[k][mask] = (pcs_norm[:, k] @ Xa) / nt



    
    t = pd.to_datetime(time_axis)
    gap = np.where(np.diff(t) > pd.Timedelta(days=5))[0]
    colors = ['C0', 'C1', 'C3']
    v = np.nanmax(np.abs(reg))

    print("setting up figure")
    array = [  # the "picture" (1 == subplot A, 2 == subplot B, etc.)
    [1, 2, 3], 
    [6, 6, 6],
    [4, 4, 4], 
    ]
    fig, axs = uplt.subplots(array, figwidth=8, hratios=(2, 0.2, 1.5, 1.5),
                              span=False, proj={1:'pcarree', 2:'pcarree', 3:'pcarree'})
    
    for k, ax in enumerate(axs[:3]): 
        ax.set_extent([lon0+0.5, lon1-0.5, lat0+0.5, lat1-0.5])
        m = ax.pcolormesh(h.longitude, h.latitude, reg[k],
         symmetric=True, vmin=-v, vmax=v )
        ax.format(title=f'EOF{k+1} ({100*frac[k]:.1f}%)')
    axs[:3].format(coast=True, lonlabels='b', latlabels='l')
    cax = axs[5]
    cax.format(xticks='none', yticks='none')
    fig.colorbar(m, cax=cax, orientation='horizontal', label=r'EOF magnitude [mm day$^{-1}$]')


    
    for k in range(3): 
        axs[3].plot(pcs[:, k], color=colors[k], label=f'PC{k+1}')
    axs[3].legend(loc='ur', ncols=1)
    axs[3].format(ylabel='PC amplitude')

    # for k in range(3): 
    #     axs[4].plot(pcs_norm[:, k], color=colors[k], label=f'PC{k+1}')
    # axs[4].legend(loc='ur', ncols=1)
    # axs[4].format(ylabel='PC (std. units)', xlabel='Sample index')

    for ax in (axs[3]): 
        for i in gap + 1: 
            ax.axvline(i, color='k', lw=0.5)
        # axs[3].format(xlabel='Sample index', ylabel='PC amplitude')

    plt.savefig('../figs/maps/eofs_huntetal_region_imerg')
    print("done")
    plt.close()


plot_imerg_eofs(latitudes=[10.5, 15.5], longitudes=[69.5, 77.5], months=[6, 7, 8, 9])