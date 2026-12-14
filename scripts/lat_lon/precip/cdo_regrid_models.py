import argparse, os, shutil, subprocess, sys
import numpy as np 
import xarray as xr 
import src.lat_lon.lat_lon_utils as ll
from src.lat_lon.lat_lon_utils import sims_dict

TARGET_GRID = '/gws/ssde/j25a/ncas_climate/vol1/users/jtodd/data/imerg7_sfc_30m/TROPICS/raw/imerg_grid.txt'
TARGET_DX   = 0.15 #### it is only this because technically GAL9 and CoMA9_10km are coarser than 0.1 at the equator 
model_base_dir = "/gws/ssde/j25a/ncas_climate/vol1/users/jtodd/data/glm"

def check_grid(infile): 
    "Return longitude spacing; stop if longitude not a full circle"
    with xr.open_dataset(infile) as ds: 
        lon = ds['longitude'].values
        dx = float(np.diff(lon).mean())
        span = len(lon) * dx 
        if abs(span - 360) > 1: 
            sys.exit(f'{infile}: longitude spans {span:.1f} deg, not 360')

    return dx 


def wrap_lon(infile, tmp): 
    ds = xr.open_dataset(infile)
    ds  = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180))
    ds = ds.sortby('longitude')
    ds['precipitation'] = ds['precipitation'] * 3600
    ds['precipitation'].attrs['units'] = 'mm/hr'
    ds.to_netcdf(tmp)
    ds.close()



def regrid_model(name, start, end, region): 
    mname = name.split(".")[1]
    stem = f'{start.replace('-', '')}_{end.replace('-','')}.nc'
    in_dir = f"{model_base_dir}/{mname}/precip/{region}/raw"
    out_dir = f"{model_base_dir}/{mname}/precip/{region}/regridded"
    infile, outfile = f'{in_dir}/{stem}', f'{out_dir}/{stem}'
    os.makedirs(out_dir, exist_ok=True)

    if os.path.exists(outfile):
        print(f"Skipping {name}, already done", flush=True)
        return 
    if not os.path.exists(infile): 
        sys.exit(f'Missing input {infile}')

    dx = check_grid(infile)
    tmp = outfile.replace('.nc', '.tmp.nc') ## must end in .nc so cdo picks netCDF

    if dx > TARGET_DX: 
        print(f'{name}: dx = {dx:.4f} is coarser than target, copying', flush=True)
        wrap_lon(infile, tmp)
    else: 
        cmd = ['cdo', '-f', 'nc4', 
               f'remapcon,{TARGET_GRID}', 
               '-setunit,mm/hr', '-mulc,3600',
               infile, tmp]
        print(' '.join(cmd), flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(r.stderr, flush=True)
        r.check_returncode()
    os.rename(tmp, outfile)
    print(f'wrote {outfile}', flush=True)


def main(): 
    p = argparse.ArgumentParser()
    p.add_argument('--start', required=True)
    p.add_argument('--end', required=True)
    p.add_argument('--region', required=True)
    p.add_argument('--index', type=int, default=None)
    a = p.parse_args()

    names = ll.get_sim_ids(sims_dict)

    idx = a.index
    if idx is None and 'SLURM_ARRAY_TASK_ID' in os.environ: 
        idx = int(os.environ['SLURM_ARRAY_TASK_ID'])
    todo = names if idx is None else [names[idx]]
    for n in todo: 
        regrid_model(n, a.start, a.end, a.region)


if __name__ == '__main__': 
    main()