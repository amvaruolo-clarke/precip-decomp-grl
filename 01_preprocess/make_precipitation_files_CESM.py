"""
make_precipitation_files.py
---------------------------
Build the DJF-mean precipitation files (_precipitation.nc) that
eb2005_decomposition.py reads, reproducing the method sketched in the scratch
cells of get_4histograms_loop.ipynb, adapted to CESM2-LENS2 raw daily PRECT.

Method (matches the notebook exactly):
  1. load daily PRECT, convert m/s -> mm/day  (* 86400 * 1000)
  2. subset the lat band
  3. calendar-monthly means            (resample 'ME')  -- day-weighted within a month
  4. for each DJF year Y, average the THREE monthly means Dec(Y-1), Jan(Y), Feb(Y)
     with EQUAL weight per month  (this is the notebook's np.mean over the 3 months,
     NOT a pooled 90-day mean -- Feb's fewer days are up-weighted, on purpose)
  5. drop incomplete DJF seasons (the leading Jan/Feb and trailing Dec)
  6. save as an UNNAMED DataArray (-> __xarray_dataarray_variable__),
     dims (ensemble, time, lat, lon), with time = integer DJF-year labels
     (e.g. 1981..2000), matching the file the decomposition reads.

Requires: xarray, numpy  (cftime for the noleap calendar is pulled in automatically)
"""

import os
import glob
import numpy as np
import xarray as xr


# ══ CONFIG — EDIT FOR YOUR DATASET ═══════════════════════════════════════════

RAW_ROOT = "/glade/campaign/cgd/cesm/CESM2-LE/atm/proc/tseries/day_1"   # CESM2-LENS2 root; per-variable subdirs beneath
OUT_DIR  = "/glade/campaign/univ/udrt0019/EB2005decomp_R1_202607/CESM2/19-71N"               # MUST equal DATA_DIR in the decomposition script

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

PRECIP_VAR = "PRECT"
TIME_DIM   = "time"
LAT_DIM    = "lat"
LON_DIM    = "lon"

PRECIP_SCALE = 86400 * 1000        # m/s -> mm/day  (= 8.64e7), confirmed from the header

# --- lat band: MUST match the band used to build the omega histogram files ---
LAT_MIN, LAT_MAX = 19.0, 71.0

# --- periods: E3SM case name, raw-file date-range token, INCLUSIVE DJF-year span ---
# (label Y = Dec[Y-1], Jan[Y], Feb[Y]; the loader pulls calendar years start-1 .. end).
# MUST match the windows in eb2005_preprocess.py.
PERIODS = {
    "hist": dict(case="BHISTcmip6",   djf_start=1981, djf_end=2000),
    "futr": dict(case="BSSP370cmip6", djf_start=2081, djf_end=2100),
}

BAND_TOKEN = "19-71N"              # used in the output filename; must match the other scripts

# --- DJF weighting for the reference climatology ---
#   "month" : average the Dec/Jan/Feb MONTHLY means (equal weight per month). This
#             reproduces your notebook, but its weighting differs from the daily
#             decomposition (Feb's 28 days count as much as Dec's 31), which adds a
#             small residual to the r(total, actual) check.
#   "day"   : day-weighted DJF mean (every DJF day equal). This matches exactly what
#             the decomposition's sum(Pr|w * PDFw) reconstructs, so total and actual
#             are the same quantity. Recommended for the tightest validation.
# Keep "month" only if you need methodology identical to a prior CESM run.
DJF_WEIGHTING = "month"

# ══ END CONFIG ═══════════════════════════════════════════════════════════════


def raw_precip_files(member, period):
    """Glob of raw daily PRECT file(s) for a member/period. E3SM here is one file."""
    p = PERIODS[period]
    d = os.path.join(RAW_ROOT, PRECIP_VAR)   # CESM2-LENS2: per-variable subdir
    pat = os.path.join(d, f"b.e21.{p['case']}.f09_g17.LE2-{member}.cam.h1.{PRECIP_VAR}.*.nc")
    return sorted(glob.glob(pat))


def out_precip_file(member, period):
    """Output path the decomposition's hist_precip_file / futr_precip_file must return."""
    p = PERIODS[period]
    return os.path.join(
        OUT_DIR,
        f"b.e21.{p['case']}.f09_g17.LE2-{member}.cam.DJF."
        f"{p['djf_start']}-{p['djf_end']}.{BAND_TOKEN}_precipitation.nc")


def _monthly_mean(pr):
    """Calendar-monthly means; 'ME' with a fallback for older xarray ('M')."""
    try:
        return pr.resample({TIME_DIM: "ME"}).mean()
    except (ValueError, KeyError):
        return pr.resample({TIME_DIM: "M"}).mean()


def djf_year_mean(pr):
    """One DJF value per year, weighted per DJF_WEIGHTING."""
    if DJF_WEIGHTING == "day":
        return _djf_day_weighted(pr)
    return _djf_month_weighted(pr)


def _djf_month_weighted(pr):
    """Equal-weight mean of the Dec/Jan/Feb monthly means (matches the notebook)."""
    monthly = _monthly_mean(pr)

    month = monthly[TIME_DIM].dt.month
    year  = monthly[TIME_DIM].dt.year
    djf_year = xr.where(month == 12, year + 1, year)          # Dec belongs to next year

    monthly = monthly.assign_coords(djf_year=(TIME_DIM, djf_year.values))
    monthly = monthly.sel({TIME_DIM: month.isin([12, 1, 2])})

    # keep only complete seasons (all three monthly means present)
    dy = monthly["djf_year"].values
    uniq, cnt = np.unique(dy, return_counts=True)
    complete = uniq[cnt == 3]

    djf = monthly.groupby("djf_year").mean(TIME_DIM).sel(djf_year=complete)
    return djf.rename({"djf_year": TIME_DIM})


def _djf_day_weighted(pr):
    """Day-weighted DJF mean: every DJF day equal (consistent with the decomposition)."""
    month = pr[TIME_DIM].dt.month
    year  = pr[TIME_DIM].dt.year
    djf_year = xr.where(month == 12, year + 1, year)          # Dec belongs to next year

    pr = pr.assign_coords(djf_year=(TIME_DIM, djf_year.values))
    pr = pr.sel({TIME_DIM: month.isin([12, 1, 2])})

    # keep only complete seasons; noleap DJF = 90 days, standard = 90/91.
    # partials here are the leading Jan+Feb (~59) and trailing Dec (~31), so >=89 works.
    dy = pr["djf_year"].values
    uniq, cnt = np.unique(dy, return_counts=True)
    complete = uniq[cnt >= 89]

    djf = pr.groupby("djf_year").mean(TIME_DIM).sel(djf_year=complete)
    return djf.rename({"djf_year": TIME_DIM})


def build(member, period):
    p = PERIODS[period]
    files = raw_precip_files(member, period)
    if not files:
        raise FileNotFoundError(f"No raw PRECT files for {member}/{period}")

    pr = xr.open_mfdataset(files, combine="by_coords",
                           chunks={TIME_DIM: 365})[PRECIP_VAR] * PRECIP_SCALE

    # pull calendar years (djf_start-1 .. djf_end) so each season's leading Dec is present
    pr = pr.sel({TIME_DIM: slice(f"{p['djf_start']-1}", f"{p['djf_end']}")})
    pr = pr.sortby(LAT_DIM).sel({LAT_DIM: slice(LAT_MIN, LAT_MAX)})

    djf = djf_year_mean(pr).astype("float32")
    djf = djf.transpose(TIME_DIM, LAT_DIM, LON_DIM)

    # size-1 ensemble dim per file, matching the histogram files
    djf = djf.assign_coords(ensemble=member).expand_dims("ensemble")
    return djf


def main():
    print("=" * 60)
    print("Building DJF-mean _precipitation.nc files (E3SMv2, EB2005)")
    print("=" * 60)
    os.makedirs(OUT_DIR, exist_ok=True)

    for member in MEMBERS:
        for period in PERIODS:
            out = out_precip_file(member, period)
            print(f"\n[{member} / {period}] -> {os.path.basename(out)}")
            djf = build(member, period).compute()
            n = djf.sizes[TIME_DIM]
            print(f"    {n} DJF seasons, domain-mean = {float(djf.mean()):+.3f} mm/day")

            ds = djf.to_dataset(name="__xarray_dataarray_variable__")
            ds.to_netcdf(out, encoding={
                "__xarray_dataarray_variable__": {"zlib": True, "complevel": 4}})
            print("    saved.")

    print("\nDone. Point the decomposition's hist_precip_file / futr_precip_file "
          "at these paths.")


# Optional command-line override: `python <script>.py 1001.001 [1021.002 ...]`
# runs only the listed members instead of MEMBERS. Handy for single-member tests.
import sys as _sys
if len(_sys.argv) > 1:
    MEMBERS = _sys.argv[1:]

if __name__ == "__main__":
    main()
