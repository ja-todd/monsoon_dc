import numpy as np 
import xarray as xr 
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
from src.common import * 
start_print, end_print = "20200601", "20200930"
model_base_dir = "/gws/ssde/j25a/ncas_climate/vol1/users/jtodd/data/glm"
sims = ll.find_sims([DY3DIR])
model_names = ll.get_sim_ids(sims_dict)
title_names = list(sims_dict.keys())
colors = [sims_dict[sim]['color'] for sim in title_names]
region = "TROPICS"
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
model_precip_cache
RAL3 = xr.open_dataset('/gws/ssde/j25a/ncas_climate/vol1/users/jtodd/data/glm/n2560_RAL3p3_tuned/precip/TROPICS/regridded/20200601_20200930.nc')
india_cfg = REGIONS.DOMAINS['india']
# ral3_pr_india = RAL3.sel()
print(RAL3)
# --------------------------------------------------
# 3. Calculate 3-hourly mean rainfall rate
# --------------------------------------------------
precip = RAL3.precipitation.sel(latitude=slice(10, 40), longitude=slice(55, 90))
# Non-overlapping 3-hour periods
precip_3hr = precip.coarsen(
    time=3,
    boundary="exact"
).mean(skipna=False)

# Units remain mm/hr
print("3-hourly dataset:")
print(precip_3hr)

# --------------------------------------------------
# 4. Define rainfall-rate bins
# --------------------------------------------------

bin_width = 0.1  # mm/hr

# Determine maximum 3-hourly rainfall rate
max_rate = float(precip_3hr.max(skipna=True).compute())

# Ensure final bin includes the maximum value
n_bins = max(1, int(np.ceil(max_rate / bin_width)))

bins = np.arange(n_bins + 1) * bin_width

print("Maximum rainfall rate:", max_rate, "mm/hr")
print("Number of rainfall bins:", n_bins)

# --------------------------------------------------
# 5. Calculate latitude-dependent area weights
# --------------------------------------------------

# For a regular latitude-longitude grid,
# grid-cell area is proportional to cos(latitude).

lat_weights = np.cos(
    np.deg2rad(precip.latitude.values)
)

# --------------------------------------------------
# 6. Calculate rainfall contribution
#    using memory-efficient batches
# --------------------------------------------------

hist_total = np.zeros(n_bins, dtype=np.float64)

# Process 12 three-hourly periods per batch
batch_size = 12

n_times = precip_3hr.sizes["time"]

for start in range(0, n_times, batch_size):

    stop = min(start + batch_size, n_times)

    print(
        f"Processing periods {start} to {stop} "
        f"of {n_times}"
    )

    # Load only the current batch into memory
    block = precip_3hr.isel(
        time=slice(start, stop)
    ).compute()

    rates = block.values

    # Flatten rainfall rates
    rates_flat = rates.ravel()

    # Broadcast relative grid-cell area weights
    area_weights = np.broadcast_to(
        lat_weights[None, :, None],
        rates.shape
    ).ravel()

    # Remove missing and physically invalid values
    valid = (
        np.isfinite(rates_flat)
        & (rates_flat >= 0)
    )

    rates_valid = rates_flat[valid]

    area_valid = area_weights[valid]

    # Convert mean rainfall rate into 3-hour
    # accumulated rainfall (mm).
    #
    # Multiply by relative grid-cell area to
    # obtain area-weighted rainfall contribution.

    rainfall_weights = (
        rates_valid * 3.0 * area_valid
    )

    # Accumulate rainfall within each intensity bin
    hist, _ = np.histogram(
        rates_valid,
        bins=bins,
        weights=rainfall_weights
    )

    hist_total += hist

# --------------------------------------------------
# 7. Calculate fractional contribution (%)
# --------------------------------------------------

total_rainfall = np.sum(hist_total)

if total_rainfall <= 0:
    raise ValueError("Total rainfall is zero or invalid.")

fractional_contribution = (
    hist_total / total_rainfall
) * 100.0

# Bin centres
bin_centres = (
    bins[:-1] + bins[1:]
) / 2.0

# --------------------------------------------------
# 8. Plot fractional contribution
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 6))

ax.bar(
    bin_centres,
    fractional_contribution,
    width=bin_width,
    color="steelblue",
    edgecolor="none",
    align="center"
)

ax.set_xlabel(
    "3-hourly mean rainfall rate (mm/hr)",
    fontsize=13
)

ax.set_ylabel(
    "Fractional contribution to total rainfall (%)",
    fontsize=13
)

ax.set_xlim(0, bins[-1])

ax.tick_params(
    axis="both",
    labelsize=11
)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

ax.set_axisbelow(True)

plt.tight_layout()

plt.savefig(
    "fractional_rainfall_contribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# --------------------------------------------------
# 9. Save results
# --------------------------------------------------

results = xr.Dataset(
    {
        "fractional_contribution": (
            "rainfall_rate",
            fractional_contribution
        )
    },
    coords={
        "rainfall_rate": bin_centres
    }
)

results["rainfall_rate"].attrs["units"] = "mm/hr"

results["fractional_contribution"].attrs["units"] = "%"

results.to_netcdf(
    "fractional_rainfall_contribution.nc"
)

print(
    "Sum of fractional contributions:",
    fractional_contribution.sum(),
    "%"
)

print("Processing complete!")