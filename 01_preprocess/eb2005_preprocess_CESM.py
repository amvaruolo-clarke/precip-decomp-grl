"""
eb2005_preprocess.py
--------------------
Build the histogram inputs that eb2005_decomposition.py reads, from RAW DAILY
OMEGA500 + PRECT, for the CESM2-LENS2 ensemble. Writes, per member per period:

  <prefix>_omega_histogram.nc     var 'histogram_OMEGA500'   dims (ensemble, lat, lon, OMEGA500_bin)
                                  density-normalized PDF of omega500
  <prefix>_Pr_omega_histogram.nc  unnamed DataArray          dims (ensemble, bins, lat, lon)
                                  mean precip [mm/day] conditioned on each omega bin

The DJF-mean _precipitation.nc files are made by the companion script
make_precipitation_files.py (same <prefix>), NOT here.

Correctness points (these keep r(total_EB, actual) ~ 1.0):
  * ONE common set of omega bin edges for every member AND both periods; a coverage
    warning prints if samples fall outside the edges.
  * The omega histogram is a DENSITY: sum(density * BIN_WIDTH) == 1 per grid point,
    so BIN_WIDTH here MUST equal BIN_WIDTH in eb2005_decomposition.py.
  * Empty-bin conditional means -> EMPTY_BIN_FILL (NaN reproduces the original).

Requires: xarray, numpy, xhistogram   (pip install xhistogram)
"""

import os
import glob
import numpy as np
import xarray as xr
from xhistogram.xarray import histogram


# ══ CONFIG ═══════════════════════════════════════════════════════════════════
# These four blocks MUST match make_precipitation_files.py and the decomposition.

RAW_ROOT = "/glade/campaign/cgd/cesm/CESM2-LE/atm/proc/tseries/day_1"   # CESM2-LENS2 root; per-variable subdirs beneath
OUT_DIR  = "/glade/campaign/univ/udrt0019/EB2005decomp_R1_202607/CESM2/19-71N"               # MUST equal DATA_DIR in the decomposition

MEMBERS = [
    "1001.001", "1021.002", "1041.003", "1061.004", "1081.005",
    "1101.006", "1121.007", "1141.008", "1161.009", "1181.010",
    "1231.001", "1231.002", "1231.003", "1231.004", "1231.005",
    "1231.006", "1231.007", "1231.008", "1231.009", "1231.010",
    "1251.001", "1251.002", "1251.003", "1251.004", "1251.005",
    "1251.006", "1251.007", "1251.008", "1251.009", "1251.010",
    "1281.001", "1281.002", "1281.003", "1281.004", "1281.005",
    "1281.006", "1281.007", "1281.008", "1281.009", "1281.010",
    "1301.001", "1301.002", "1301.003", "1301.004", "1301.005",
    "1301.006", "1301.007", "1301.008", "1301.009", "1301.010",
]

OMEGA_VAR, PRECIP_VAR = "OMEGA500", "PRECT"
TIME_DIM, LAT_DIM, LON_DIM = "time", "lat", "lon"

# CAM units (verify w/ ncdump; standard CAM): OMEGA500 Pa/s, PRECT m/s.
PRECIP_SCALE = 86400 * 1000        # m/s -> mm/day (= 8.64e7)
OMEGA_SCALE  = -(86400 / 100)      # Pa/s -> hPa/day, sign-flipped so positive = ascent (= -864)

# --- domain / season ---
LAT_MIN, LAT_MAX = 19.0, 71.0
BAND_TOKEN       = "19-71N"        # used in the output filename; must match the other scripts
DJF_MONTHS       = [12, 1, 2]

# --- periods: case name, raw-file date-range token, and INCLUSIVE DJF-year window ---
# (defaults mirror the original EB2005 windows: 20 yr historical vs 20 yr end-of-century)
PERIODS = {
    "hist": dict(case="BHISTcmip6",   djf_start=1981, djf_end=2000),
    "futr": dict(case="BSSP370cmip6", djf_start=2081, djf_end=2100),
}

# --- omega bins: MUST bracket the full omega500 range across ALL members+periods ---
BIN_WIDTH = 50.0                   # MUST equal BIN_WIDTH in eb2005_decomposition.py
OMEGA_EDGES = np.arange(-700, 1500 + 50, 50, dtype=float)   # widened to span the omega tails
OMEGA_MIN, OMEGA_MAX = float(OMEGA_EDGES[0]), float(OMEGA_EDGES[-1])

# Empty-bin conditional mean: np.nan reproduces the original (skipna sum drops them);
# 0.0 makes Total reconstruct Actual more closely but changes the covariance term.
EMPTY_BIN_FILL = np.nan


def _raw_file(member, period, var):
    p = PERIODS[period]
    d = os.path.join(RAW_ROOT, var)   # CESM2-LENS2: per-variable subdir
    pat = os.path.join(d, f"b.e21.{p['case']}.f09_g17.LE2-{member}.cam.h1.{var}.*.nc")
    return sorted(glob.glob(pat))


def out_prefix(member, period):
    """Shared stem. MUST be identical in make_precipitation_files.py and the decomposition."""
    p = PERIODS[period]
    return os.path.join(
        OUT_DIR,
        f"b.e21.{p['case']}.f09_g17.LE2-{member}.cam.DJF."
        f"{p['djf_start']}-{p['djf_end']}.{BAND_TOKEN}")

# ══ END CONFIG ═══════════════════════════════════════════════════════════════


BIN_DIM_RAW = f"{OMEGA_VAR}_bin"   # xhistogram names the bin dim after the input var


def _open(member, period, var):
    files = _raw_file(member, period, var)
    if not files:
        raise FileNotFoundError(f"No raw {var} files for {member}/{period}")
    return xr.open_mfdataset(files, combine="by_coords", chunks={TIME_DIM: 365})[var]


def _subset(da, period):
    """Select DJF SEASONS y0..y1 + lat band.

    A DJF season labelled year Y = December(Y-1) + January(Y) + February(Y). We pull
    the leading December (year y0-1), assign each December to the following year, keep
    only whole seasons y0..y1, and drop the partial leading Jan/Feb and trailing Dec.
    This makes the histograms span exactly the same days as the precip climatology.
    """
    p = PERIODS[period]
    y0, y1 = p["djf_start"], p["djf_end"]
    da = da.sel({TIME_DIM: slice(f"{y0-1}", f"{y1}")})          # include the leading December
    month = da[TIME_DIM].dt.month
    year  = da[TIME_DIM].dt.year
    djf_year = xr.where(month == 12, year + 1, year)            # Dec belongs to next year
    keep = month.isin(DJF_MONTHS) & (djf_year >= y0) & (djf_year <= y1)
    da = da.sel({TIME_DIM: keep})
    return da.sortby(LAT_DIM).sel({LAT_DIM: slice(LAT_MIN, LAT_MAX)})


def _build(member, period):
    omega  = _subset(_open(member, period, OMEGA_VAR),  period) * OMEGA_SCALE
    precip = _subset(_open(member, period, PRECIP_VAR), period) * PRECIP_SCALE
    omega, precip = xr.align(omega, precip, join="inner")   # guard against off-by-one time

    counts = histogram(omega, bins=[OMEGA_EDGES], dim=[TIME_DIM])
    psum   = histogram(omega, bins=[OMEGA_EDGES], weights=precip, dim=[TIME_DIM])

    ntot  = counts.sum(BIN_DIM_RAW)
    ndays = omega.sizes[TIME_DIM]
    lost  = float((1.0 - (ntot / ndays)).max())
    if lost > 1e-3:
        print(f"    WARNING [{member} {period}]: up to {lost*100:.2f}% of omega samples "
              f"fall outside [{OMEGA_MIN}, {OMEGA_MAX}] — widen the bin range.")

    # density PDF: sum(density * BIN_WIDTH) == 1
    density = (counts / (ntot * BIN_WIDTH)).astype("float32")
    # conditional-mean precip per bin; empty bins -> EMPTY_BIN_FILL
    cond_mean = (psum / counts).where(counts > 0, EMPTY_BIN_FILL).astype("float32")
    return density, cond_mean


def _save(member, period, density, cond_mean):
    prefix = out_prefix(member, period)

    def _add_ens(da):
        return da.assign_coords(ensemble=member).expand_dims("ensemble")

    hist_da = density.rename({BIN_DIM_RAW: "OMEGA500_bin"}) \
                     .transpose(LAT_DIM, LON_DIM, "OMEGA500_bin")
    _add_ens(hist_da).to_dataset(name="histogram_OMEGA500").to_netcdf(
        f"{prefix}_omega_histogram.nc",
        encoding={"histogram_OMEGA500": {"zlib": True, "complevel": 4}})

    pr_da = cond_mean.rename({BIN_DIM_RAW: "bins"}).transpose("bins", LAT_DIM, LON_DIM)
    _add_ens(pr_da).to_dataset(name="__xarray_dataarray_variable__").to_netcdf(
        f"{prefix}_Pr_omega_histogram.nc",
        encoding={"__xarray_dataarray_variable__": {"zlib": True, "complevel": 4}})


def main():
    print("=" * 60)
    print("EB2005 preprocessing (CESM2-LENS2) — raw daily -> histogram inputs")
    print("=" * 60)
    print(f"Band {BAND_TOKEN} | {len(OMEGA_EDGES)-1} omega bins of width {BIN_WIDTH} "
          f"over [{OMEGA_MIN}, {OMEGA_MAX}]")
    os.makedirs(OUT_DIR, exist_ok=True)

    for member in MEMBERS:
        for period in PERIODS:
            p = PERIODS[period]
            print(f"\n[{member} / {period}]  DJF {p['djf_start']}-{p['djf_end']}")
            density, cond_mean = _build(member, period)
            _save(member, period, density, cond_mean)
            print("    wrote omega_histogram / Pr_omega_histogram")

    print("\nDone. Run make_precipitation_files.py for the _precipitation.nc files, "
          "then eb2005_decomposition.py.")


# Optional command-line override: `python <script>.py 1001.001 [1021.002 ...]`
# runs only the listed members instead of MEMBERS. Handy for single-member tests.
import sys as _sys
if len(_sys.argv) > 1:
    MEMBERS = _sys.argv[1:]

if __name__ == "__main__":
    main()
