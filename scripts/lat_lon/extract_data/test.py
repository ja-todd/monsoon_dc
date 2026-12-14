import time, iris 
import src.lat_lon.lat_lon_utils as ll
import pandas as pd 
from src.lat_lon.lat_lon_utils import DY3DIR, sims_dict
import warnings
from iris.fileformats import pp
import yaml 
import make_var as mv
import numpy as np
warnings.filterwarnings('ignore', message='.*HybridHeightFactory.*')

lon1, lon2, lat1, lat2 = -41, 106, -1, 41

t = time.time() 
sims = ll.find_sims([DY3DIR])
siminfo = sims['glm.n2560_RAL3p3_tuned']

recipes = yaml.safe_load(open('recipes.yaml'))
cubes = ll.load_sim_timerange(siminfo, start=pd.Timestamp('2020-06-01'),
        end=pd.Timestamp('2020-06-01 12:00'), streams=['c'],
        constraint=[mv.stash_constraint(['m01s15i201', 'm01s15i202'])], concatenate=False)

cubes = mv.group_concat(cubes)

# for k in ('u_pl', 'v_pl'):
#     c = mv.crop(mv.resolve(cubes, recipes[k]))
#     lon = c.coord('longitude').points
#     print(k, c.shape, c.has_lazy_data())
#     print('lon ends:', lon[[0, -1]], 'lat ends:', c.coord('latitude').points[[0, -1]])
#     print('lon spacing:', np.unique(np.diff(lon).round(4)))

def near(coord, value, tol):
    return lambda cell: abs(cell.point - value) < tol

raw = mv.resolve(cubes, recipes['u_pl'])
c = mv.crop(raw)
a = raw.extract(mv.iris.Constraint(longitude=near('lon', 90, 0.04),
                                   latitude=near('lat', 20, 0.03)))
b = c.extract(mv.iris.Constraint(longitude=near('lon',90, 0.04),
                                 latitude=near('lat', 20, 0.03)))
print(a.shape, b.shape)
print(a.data.ravel()[:3], b.data.ravel()[:3])
