import argparse, os, sys
import iris, pandas as pd, xarray as xr, yaml
import src.lat_lon.lat_lon_utils as ll
from src.lat_lon.lat_lon_utils import DY3DIR, sims_dict
from iris.util import equalise_attributes 
from iris.cube import CubeList
import warnings 

warnings.filterwarnings('ignore', message='.*HybridHeightFactory.*')

base_dir = "/gws/ssde/j25b/kscale/USERS/jtodd/data/glm"


lon1, lon2 = 0, 360
lat1, lat2 = -40, 40

# lon1, lon2, lat1, lat2 = -41, 106, -1, 41

def is_mean(c):
    return any(m.method == 'mean' and 'time' in m.coord_names for m in c.cell_methods)

def stash_constraint(codes):
    codes = set(codes)
    return iris.Constraint(cube_func=lambda c: str(c.attributes.get('STASH')) in codes)

def group_concat(cubes): 
    """concat along time within each STASH group, so equalise attrs can't 
    strip STASH """
    groups = {}
    for c in cubes: 
        groups.setdefault(str(c.attributes.get('STASH')), CubeList()).append(c)
    out = CubeList()
    for g in groups.values(): 
        if len(g) > 1: 
            equalise_attributes(g)
            g = g.concatenate()
        out.extend(g.concatenate())

    return out

def crop(cube): 
    cube = cube.extract(iris.Constraint(latitude=lambda x: lat1 <= x <= lat2))

    return cube.intersection(longitude=(lon1, lon2), ignore_bounds=True)

def pick(cubes, code, time):
    out = [c for c in cubes if str(c.attributes.get('STASH')) == code]
    if time != 'any':
        out = [c for c in out if is_mean(c) == (time == 'mean')]
    if len(out) > 1:
        raise ValueError(f'{code}: {len(out)} cubes match; cell methods: '
                         f'{[c.cell_methods for c in out]}. Set `time:` in the recipe.')
    return out[0] if out else None

def resolve(cubes, recipe):
    """First source whose STASH codes are all found; those cubes are summed."""
    for codes in recipe['sources']:
        found = [pick(cubes, code, recipe['time']) for code in codes]
        if all(f is not None for f in found):
            print(f'using {codes}', flush=True)
            return sum(found[1:], found[0])
    raise ValueError(f'none of {recipe["sources"]} found')

def chunks(start, end): 
    """
    Calendar month chunks (chunk_start, chunk_end) as 'YYYY-MM-DD' strings
    """
    string_type = '%Y-%m-%d'
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    out = []
    for p in pd.period_range(s, e, freq='M'): 
        out.append((max(p.start_time.normalize(), s).strftime(string_type), 
                   min(p.end_time.normalize(), e).strftime(string_type)))

    return out

def outpath(mname, key, region, cs, ce): 
    d = f'{base_dir}/{mname}/{key}/{region}/raw'
    os.makedirs(d, exist_ok=True)

    out_nc_path = f'{d}/{cs.replace('-', '')}_{ce.replace('-', '')}.nc'

    return out_nc_path 




def extract(keys, recipes, name, siminfo, cs, ce, region):
    mname = name.split('.')[1]
    todo = [k for k in keys if not os.path.exists(outpath(mname, k, region, cs, ce))]

    for k in set(keys) - set(todo): 
        print(f'Skipping {name} {k} {cs} {ce}, already done', flush=True)

    t_start = pd.Timestamp(cs)
    t_end   = pd.Timestamp(ce) + pd.Timedelta(hours=23, minutes=59, seconds=59)
    load_start = t_start - pd.Timedelta(hours=12)
    load_end = pd.Timestamp(ce) + pd.Timedelta(hours=12)

    stream_keys = {recipes[k]['stream'] for k in todo}
    for stream in sorted(stream_keys): 
        ks = [k for k in todo if recipes[k]['stream'] == stream]
        codes = []
        for k in ks: 
            for src in recipes[k]['sources']: 
                codes.extend(src)
        
        cubes = ll.load_sim_timerange(siminfo, start=load_start, end=load_end,
                                  streams=[stream],
                                  constraint=[stash_constraint(codes)], 
                                  concatenate=False)
        if len(cubes) == 0: 
            sys.exit(f'No cubes matched {codes} in stream {stream}')

        cubes = group_concat(cubes)

        for k in ks: 
            cube = crop(resolve(cubes, recipes[k]))
            da = xr.DataArray.from_iris(cube)
            da = da.sel(time=slice(t_start, t_end)).chunk({'time': 4})
            da.name = recipes[k]['name']
            out = outpath(mname, k, region, cs, ce)
            da.to_netcdf(out + '.tmp')
            os.rename(out + '.tmp', out)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--variable', required=True, help='key in recipes.yaml')
    p.add_argument('--start', required=True)
    p.add_argument('--end', required=True)
    p.add_argument('--region', required=True)
    p.add_argument('--index', type=int, default=None)
    p.add_argument('--recipes', default=os.path.join(os.path.dirname(__file__), 'recipes.yaml'))
    a = p.parse_args()

    recipes = yaml.safe_load(open(a.recipes))
    keys = a.variable.split(',')
    bad = [k for k in keys if k not in recipes]
    if bad: 
        sys.exit(f'{bad} not in {list(recipes)}')

    sims = ll.find_sims([DY3DIR])
    names = ll.get_sim_ids(sims_dict)
    cl = chunks(a.start, a.end)

    idx = a.index 
    if idx is None: 
        if 'SLURM_ARRAY_TASK_ID' not in os.environ: 
            sys.exit('Pass --index, or run as a SLURM array job')
        idx = int(os.environ['SLURM_ARRAY_TASK_ID'])
    if idx >= len(names) * len(cl):
        print(f'Index {idx} beyond {len(names)} * {len(cl)} tasks'); sys.exit(0)

    m, c = divmod(idx, len(cl)) ## model = idx // n_chunks, chunk = idx % n_chunks
    print(f'Running {names[m]}, {cl[c][0]}..{cl[c][1]}, {keys}', flush=True)
    extract(keys, recipes, names[m], sims[names[m]],
            *cl[c], a.region)

if __name__ == '__main__':
    main()
