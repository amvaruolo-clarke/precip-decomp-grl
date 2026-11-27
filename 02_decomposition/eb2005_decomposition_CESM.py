"""
eb2005_decomposition.py
-----------------------
Emori & Brown (2005) thermodynamic/dynamic precipitation decomposition
for CESM2-LENS2, DJF, 50 cmip6 ensemble members.

Reference:
    Emori, S., & Brown, S. J. (2005). Dynamic and thermodynamic changes in
    mean and extreme precipitation under changed climate.
    Geophysical Research Letters, 32(17).
    https://doi.org/10.1029/2005GL023272

Method overview
---------------
Daily mean precipitation P and 500 hPa vertical velocity ω are used to
decompose the change in mean DJF precipitation into three terms:

    δP̄ = ∫ Pω · δPDFω dω     [dynamic: change in ω distribution]
         + ∫ δPω · PDFω dω     [thermodynamic: change in P|ω]
         + ∫ δPω · δPDFω dω    [covariance term]

where:
    PDFω  = probability density function of ω in historical climate
    Pω    = mean precipitation conditioned on ω bin in historical climate
    δ     = future minus historical

Inputs (pre-computed per-member histogram files)
-------------------------------------------------
    *_omega_histogram.nc      : PDFω at each grid point  (ensemble, lat, lon, bins)
    *_Pr_omega_histogram.nc   : Pω  at each grid point   (ensemble, bins, lat, lon)
    *_precipitation.nc        : DJF mean precipitation   (ensemble, time, lat, lon)

Outputs
-------
    eb2005_decomposition.nc   : ensemble of Dyn, Therm, Cov, Total, Climo fields
                                (ensemble, lat, lon) in mm/day and % change
"""

import os
import glob
import numpy as np
import xarray as xr
from cartopy.util import add_cyclic_point

# ── Configuration ──────────────────────────────────────────────────────────────

DATA_DIR   = "/glade/campaign/univ/udrt0019/EB2005decomp_R1_202607/CESM2/19-71N/"
OUTPUT_DIR = "/glade/campaign/univ/udrt0019/EB2005decomp_R1_202607/CESM2/"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "eb2005_decomposition_CESM.nc")

# Bin width for omega histogram — MUST equal BIN_WIDTH in eb2005_preprocess.py
BIN_WIDTH = 50.0   # bins are 50 units wide

# Naming shared with eb2005_preprocess.py / make_precipitation_files.py
BAND = "19-71N"
HIST_CASE, HIST_Y0, HIST_Y1 = "BHISTcmip6",   1981, 2000
FUTR_CASE, FUTR_Y0, FUTR_Y1 = "BSSP370cmip6", 2081, 2100

ALL_MEMS = [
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

# ── File path helpers ──────────────────────────────────────────────────────────

def _prefix(case, member, y0, y1):
    # MUST match out_prefix() in eb2005_preprocess.py / make_precipitation_files.py
    return os.path.join(
        DATA_DIR, f"b.e21.{case}.f09_g17.LE2-{member}.cam.DJF.{y0}-{y1}.{BAND}")

def hist_omega_file(member):
    return _prefix(HIST_CASE, member, HIST_Y0, HIST_Y1) + "_omega_histogram.nc"

def futr_omega_file(member):
    return _prefix(FUTR_CASE, member, FUTR_Y0, FUTR_Y1) + "_omega_histogram.nc"

def hist_pr_omega_file(member):
    return _prefix(HIST_CASE, member, HIST_Y0, HIST_Y1) + "_Pr_omega_histogram.nc"

def futr_pr_omega_file(member):
    return _prefix(FUTR_CASE, member, FUTR_Y0, FUTR_Y1) + "_Pr_omega_histogram.nc"

def hist_precip_file(member):
    return _prefix(HIST_CASE, member, HIST_Y0, HIST_Y1) + "_precipitation.nc"

def futr_precip_file(member):
    return _prefix(FUTR_CASE, member, FUTR_Y0, FUTR_Y1) + "_precipitation.nc"


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Emori & Brown (2005) Decomposition — CESM2-LENS2 DJF")
    print("=" * 60)

    # Check all files exist before starting
    print("\nChecking input files...")
    missing = []
    for member in ALL_MEMS:
        for f in [hist_omega_file(member), futr_omega_file(member),
                  hist_pr_omega_file(member), futr_pr_omega_file(member),
                  hist_precip_file(member), futr_precip_file(member)]:
            if not os.path.exists(f):
                missing.append(f)
    if missing:
        print(f"WARNING: {len(missing)} files missing:")
        for f in missing[:5]:
            print(f"  {f}")
        if len(missing) > 5:
            print(f"  ... and {len(missing)-5} more")
    else:
        print(f"All files found for {len(ALL_MEMS)} members.")

    # Load all members using open_mfdataset
    print("\nLoading data...")

    # ── Omega PDFs ─────────────────────────────────────────────────────────────
    Hp = xr.open_mfdataset(
        [hist_omega_file(m) for m in ALL_MEMS],
        combine="nested", concat_dim="ensemble"
    ).histogram_OMEGA500 * BIN_WIDTH   # (ensemble, lat, lon, OMEGA500_bin)

    Hf = xr.open_mfdataset(
        [futr_omega_file(m) for m in ALL_MEMS],
        combine="nested", concat_dim="ensemble"
    ).histogram_OMEGA500 * BIN_WIDTH

    # Rename bin dimension for alignment
    Hp = Hp.rename({"OMEGA500_bin": "bins"})
    Hf = Hf.rename({"OMEGA500_bin": "bins"})

    print(f"Omega PDF shape: {Hp.shape}")

    # ── Precip binned by omega ─────────────────────────────────────────────────
    PRw_p = xr.open_mfdataset(
        [hist_pr_omega_file(m) for m in ALL_MEMS],
        combine="nested", concat_dim="ensemble"
    ).__xarray_dataarray_variable__   # (ensemble, bins, lat, lon)

    PRw_f = xr.open_mfdataset(
        [futr_pr_omega_file(m) for m in ALL_MEMS],
        combine="nested", concat_dim="ensemble"
    ).__xarray_dataarray_variable__

    print(f"Pr|omega shape: {PRw_p.shape}")

    # ── DJF mean precipitation ─────────────────────────────────────────────────
    PRp = xr.open_mfdataset(
        [hist_precip_file(m) for m in ALL_MEMS],
        combine="nested", concat_dim="ensemble"
    ).__xarray_dataarray_variable__   # (ensemble, time, lat, lon)

    PRf = xr.open_mfdataset(
        [futr_precip_file(m) for m in ALL_MEMS],
        combine="nested", concat_dim="ensemble"
    ).__xarray_dataarray_variable__

    print(f"Precip shape: {PRp.shape}")

    # ── Assign member IDs as ensemble coordinate ───────────────────────────────
    for da in [Hp, Hf, PRw_p, PRw_f, PRp, PRf]:
        da["ensemble"] = ALL_MEMS

    # ── EB2005 Decomposition ───────────────────────────────────────────────────
    print("\nComputing decomposition terms...")

    # Dynamic: change in omega PDF with historical P|omega
    dyn   = PRw_p * (Hf - Hp)           # (ensemble, bins, lat, lon)

    # Thermodynamic: change in P|omega with historical omega PDF
    therm = (PRw_f - PRw_p) * Hp        # (ensemble, bins, lat, lon)

    # Covariance: joint change
    cov   = (PRw_f - PRw_p) * (Hf - Hp) # (ensemble, bins, lat, lon)

    # Sum over omega bins
    dyn_sum   = dyn.sum(dim="bins")      # (ensemble, lat, lon)
    therm_sum = therm.sum(dim="bins")
    cov_sum   = cov.sum(dim="bins")
    total_sum = dyn_sum + therm_sum + cov_sum

    print("Decomposition complete.")

    # ── Climatologies ──────────────────────────────────────────────────────────
    climo_hist = PRp.mean(dim="time")    # (ensemble, lat, lon)
    climo_futr = PRf.mean(dim="time")
    actual_change = climo_futr - climo_hist

    # ── Fractional changes (%) ─────────────────────────────────────────────────
    # Use historical climatology as reference, avoid division by ~zero
    safe_climo = climo_hist.where(climo_hist > 0.01)   # mask near-zero

    dyn_perc   = (dyn_sum   / safe_climo) * 100
    therm_perc = (therm_sum / safe_climo) * 100
    cov_perc   = (cov_sum   / safe_climo) * 100
    total_perc = (total_sum / safe_climo) * 100
    actual_perc = (actual_change / safe_climo) * 100

    # ── Validation: correlation between decomposed total and actual change ─────
    print("\nValidation — spatial correlation across ensemble mean:")
    r_total = float(xr.corr(
        total_sum.mean(dim="ensemble"),
        actual_change.mean(dim="ensemble")
    ))
    r_therm = float(xr.corr(
        total_sum.mean(dim="ensemble"),
        therm_sum.mean(dim="ensemble")
    ))
    r_dyn = float(xr.corr(
        total_sum.mean(dim="ensemble"),
        dyn_sum.mean(dim="ensemble")
    ))
    print(f"  r(total_EB, actual_change) = {r_total:.4f}  (should be ~1.0)")
    print(f"  r(total_EB, thermodynamic) = {r_therm:.4f}")
    print(f"  r(total_EB, dynamic)       = {r_dyn:.4f}")

    # ── Ensemble statistics ────────────────────────────────────────────────────
    print("\nEnsemble mean summary (domain mean):")
    print(f"  Hist climo:   {float(climo_hist.mean()):+.3f} mm/day")
    print(f"  Actual change:{float(actual_change.mean()):+.3f} mm/day")
    print(f"  Total EB:     {float(total_sum.mean()):+.3f} mm/day")
    print(f"  Thermodynamic:{float(therm_sum.mean()):+.3f} mm/day")
    print(f"  Dynamic:      {float(dyn_sum.mean()):+.3f} mm/day")
    print(f"  Covariance:   {float(cov_sum.mean()):+.3f} mm/day")

    # ── Save output ────────────────────────────────────────────────────────────
    print(f"\nSaving to {OUTPUT_FILE}...")

    lat = climo_hist.lat
    lon = climo_hist.lon

    ds_out = xr.Dataset(
        {
            # Absolute changes [mm/day]
            "dyn_mmday"    : dyn_sum.assign_coords(ensemble=ALL_MEMS),
            "therm_mmday"  : therm_sum.assign_coords(ensemble=ALL_MEMS),
            "cov_mmday"    : cov_sum.assign_coords(ensemble=ALL_MEMS),
            "total_mmday"  : total_sum.assign_coords(ensemble=ALL_MEMS),
            "actual_mmday" : actual_change.assign_coords(ensemble=ALL_MEMS),
            # Fractional changes [%]
            "dyn_pct"      : dyn_perc.assign_coords(ensemble=ALL_MEMS),
            "therm_pct"    : therm_perc.assign_coords(ensemble=ALL_MEMS),
            "cov_pct"      : cov_perc.assign_coords(ensemble=ALL_MEMS),
            "total_pct"    : total_perc.assign_coords(ensemble=ALL_MEMS),
            "actual_pct"   : actual_perc.assign_coords(ensemble=ALL_MEMS),
            # Climatologies
            "climo_hist"   : climo_hist.assign_coords(ensemble=ALL_MEMS),
            "climo_futr"   : climo_futr.assign_coords(ensemble=ALL_MEMS),
        },
        attrs={
            "description"  : "Emori & Brown (2005) thermodynamic/dynamic decomposition",
            "model"        : "CESM2-LENS2 BHISTcmip6 + BSSP370cmip6",
            "hist_period"  : f"{HIST_Y0}-{HIST_Y1} DJF",
            "futr_period"  : f"{FUTR_Y0}-{FUTR_Y1} DJF",
            "domain"       : BAND,
            "n_members"    : len(ALL_MEMS),
            "omega_var"    : "OMEGA500 (500 hPa vertical velocity)",
            "precip_var"   : "PRECT (total precipitation)",
            "bin_width"    : BIN_WIDTH,
            "reference"    : "Emori & Brown (2005) GRL 32(17)",
        }
    )

    # Add variable attributes
    for v in ["dyn_mmday", "therm_mmday", "cov_mmday", "total_mmday", "actual_mmday",
              "climo_hist", "climo_futr"]:
        ds_out[v].attrs["units"] = "mm/day"
    for v in ["dyn_pct", "therm_pct", "cov_pct", "total_pct", "actual_pct"]:
        ds_out[v].attrs["units"] = "%"
        ds_out[v].attrs["long_name"] = f"Fractional change relative to historical climatology"

    ds_out["dyn_mmday"].attrs["long_name"]   = "Dynamic contribution to precipitation change"
    ds_out["therm_mmday"].attrs["long_name"] = "Thermodynamic contribution to precipitation change"
    ds_out["cov_mmday"].attrs["long_name"]   = "Covariance contribution to precipitation change"
    ds_out["total_mmday"].attrs["long_name"] = "Total EB decomposition (dyn + therm + cov)"
    ds_out["actual_mmday"].attrs["long_name"]= "Actual precipitation change (future - historical)"

    encoding = {v: {"zlib": True, "complevel": 4} for v in ds_out.data_vars}
    ds_out.to_netcdf(OUTPUT_FILE, encoding=encoding)
    print(f"Saved: {OUTPUT_FILE}")
    print("\nDone.")


# Optional command-line override: `python <script>.py 1001.001 [1021.002 ...]`
# runs only the listed members instead of ALL_MEMS. Handy for single-member tests.
import sys as _sys
if len(_sys.argv) > 1:
    ALL_MEMS = _sys.argv[1:]

if __name__ == "__main__":
    main()
