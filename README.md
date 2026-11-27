# Code for "Internal variability could obscure the end-of-century forced precipitation response over coastal western North America"

Varuolo-Clarke, A. M., Kay, J. E., Medeiros, B., Mayer, K. J., & Lenssen, N. (submitted to *Geophysical Research Letters*).

This archive contains all code needed to reproduce the figures and tables in the main text and Supporting Information, from the raw CESM2 and E3SM2 large-ensemble output and observational datasets. Analyses were run on NCAR's GLADE file system; paths at the top of each script point to GLADE locations and should be edited to run elsewhere.

---

## Directory structure

```
01_preprocess/      raw model output -> intermediate files (DJF omega500 PDFs, precipitation per omega bin, DJF precipitation)
02_decomposition/   Emori & Brown (2005) thermodynamic / dynamic / covariance decomposition
03_som/             self-organizing map (SOM) training, validation, and node assignments
04_aleutian_low/    Aleutian Low (AL) index
05_omega_nodes/     omega500 PDF changes by SOM node; Figure 4
figures/            scripts and notebooks for the remaining figures
data/               small input files included with the archive
output/             derived data and figures written by the code (figs/ holds all figures)
requirements_*.txt  Python environments used
```

---

## Figure and table map

| Item | Code | Output (in `output/figs/` unless noted) |
|---|---|---|
| Fig. 1 | `figures/plot_eb2005_fig1_CESM2.ipynb` | `Fig1_CESM.jpg` |
| Fig. 2 | `03_som/SOM_validation_clean_072026.ipynb` | `fig2_minisom_node_composites.png` **[CHECK]** |
| Fig. 3 | `figures/fig3_decomposition.ipynb` | `fig3_wet_vs_dry_decomposition_actualchange.png` |
| Fig. 4 | `05_omega_nodes/fig4_revised.py` | `fig4_revised.png` |
| Fig. S1 | `figures/fig_s1_precip_hist.py` | `figS1_norcal_swus_precip_hist.png` |
| Fig. S2 | `figures/toe_analysis_v2.ipynb` | `FigS2_toe_combined_map_sn_v2.png` |
| Fig. S3 | `figures/omega_precipitation_correlation.ipynb` | `FigS3_omega_pre_corr.jpg` |
| Fig. S4 | `03_som/SOM_validation_clean_072026.ipynb`, `03_som/SOM_validation_E3SM.ipynb`, then `figures/figS4_assembly.ipynb` | `figS4_grid_selection_CESM2_E3SM2.png` |
| Fig. S5 | `03_som/SOM_validation_clean_072026.ipynb` | `figR3_trustworthiness.png` **[CHECK]** |
| Fig. S6 | `figures/fig3_decomposition.ipynb` | `figS3_std_ratio_therm_dyn.png` |
| Fig. S7 | `figures/plot_eb2005_fig1_E3SM.ipynb` | `FigS7_E3SM.jpg` |
| Fig. S8 | `03_som/SOM_validation_E3SM.ipynb` | `figS8_E3SM_node_composites.png` |
| Figs. S9–S11 | `figures/fig3_decomposition.ipynb` | `fig9_thermodynamic_3x3.png`, `fig10_dynamic_3x3.png`, `fig11_unforced_3x3.png` |
| Fig. S12 | `figures/dpdf_lines_v2.py` | `dpdf_lines_som.png` |
| Fig. S13 | `figures/Zstar500_SOM_3x3_composite.ipynb` | `FigS13_Zstar500_SOM_EMtop_3x3_change_shading_climatology_contours.png` |
| Fig. S14 | `figures/fig_s14_slp_wetdry_map.py` | `figS14_slp_wetdry_map.png` |
| Fig. S15 | `04_aleutian_low/al_index_eof.py` | `figS15_al_eof.png` |
| Fig. S16 | `figures/fig_s16_al_precip_scatter.py` | `figS16_al_precip_scatter_swus.png` |
| Fig. S17 | `figures/CESM2vsOBS_precip_Zstar.ipynb` | `figS17_cesm2_vs_obs_precip_zstar.png` |
| Tables S1–S4 | `03_som/SOM_validation_clean_072026.ipynb` | printed in the notebook |

Other files in `output/figs/` are diagnostics written by the same code (e.g., `dpdf_som_grid_som.png`, `strong_ascent_by_node_som.png`, `toe_map_supplement_v2.png`).

---

## Run order

Steps 1–3 read raw model output and write intermediate files to `/glade/campaign/univ/udrt0019/` (too large to include here). Later steps write to `output/`.

1. **Preprocessing** (`01_preprocess/`)
   - CESM2: `eb2005_preprocess_CESM.py` (daily omega500 PDFs and precipitation per omega bin) and `make_precipitation_files_CESM.py` (DJF precipitation). Output: `.../EB2005decomp_R1_202607/CESM2/19-71N/`.
   - E3SM2: `E3SM2/eb2005_preprocess.py` and `E3SM2/make_precipitation_files.py`. Output: `.../EB2005decomp_R1_202607/19-71N/`.
   - E3SM2 DJF precipitation for the SOM: `E3SM2/E3SM_get_pr_data.ipynb` (historical) and `E3SM2/E3SM_get_pr_data_FUT.ipynb` (SSP3-7.0); PRECT = PRECC + PRECL from monthly output.
   - Time of emergence inputs: `get_CESM2_PRECT_ToE_R2R.ipynb` (monthly PRECT, 1850–2100, western North America).
2. **Decomposition** (`02_decomposition/`)
   - CESM2: `eb2005_decomposition_CESM.py` (submit with `run_eb2005_CESM.pbs`) -> `eb2005_decomposition_CESM.nc`.
   - E3SM2: `E3SM2/eb2005_decomposition.py` (`E3SM2/run_eb2005.pbs`) -> `eb2005_decomposition.nc`.
   - `check_binning_identity.ipynb`: checks that the binned precipitation reproduces the DJF mean (optional).
3. **SOM** (`03_som/`): `SOM_validation_clean_072026.ipynb` (CESM2; Fig. 2, Tables S1–S4, `output/grid_cesm2.csv`) and `SOM_validation_E3SM.ipynb` (E3SM2; Fig. S8, `output/grid_e3sm2.csv`). Node assignments are in `data/som_wetdry_members.json`.
4. **Aleutian Low** (`04_aleutian_low/al_index_eof.py`): writes `output/al_index_yearly.nc`, `output/al_index_period_means.nc`, and Fig. S15.
5. **omega500 by node** (`05_omega_nodes/omega500_pdf_by_node.py`, `REGION = 'som'`): writes `output/omega500_pdf_by_node_som.nc`. Then `05_omega_nodes/fig4_revised.py` (Fig. 4).
6. **Remaining figures** (`figures/`): any order, after steps 1–5. `figS4_assembly.ipynb` must run after both SOM notebooks.

---

## Methods notes

- **Decomposition:** Emori & Brown (2005), using daily DJF omega500 in 50 hPa day^-1 bins spanning -700 to +1500 hPa day^-1 (the full range of simulated values; positive = ascent). Periods: 1981–2000 and 2081–2100 (SSP3-7.0).
- **SOM:** MiniSom, 3 x 3, PCA initialization, random seed 1, 100,000 iterations, trained on DJF precipitation change over 24–56°N, 130–100°W (the "SOM domain"); cross-checked with somoclu.
- **Aleutian Low index:** standardized PC1 of DJF-mean SLP over 20–70°N, 120°E–120°W, computed per member over 1951–2100 (Lee & Polvani, 2024); positive = weaker AL.
- **Time of emergence:** baseline 1851–1900; 21-year centered running mean; noise pooled across members and baseline years; emergence when |S/N| >= 1 and stays >= 1 in at least 80% of the remaining years (see SI Text and Eqs. S1–S3).

---

## Data

**Model output (on NCAR GLADE)**
- CESM2 Large Ensemble (Rodgers et al., 2021): 50 members (CMIP6 historical + SSP3-7.0). Daily OMEGA500 and PRECT; monthly PRECT; monthly Z500 and SLP. Raw time series under `/glade/campaign/cgd/cesm/CESM2-LE/timeseries/atm/proc/tseries/`. [ADD DOI / Climate Data Gateway link]
- E3SM2 large ensemble (Fasullo et al., 2024): `/glade/campaign/cgd/ccr/E3SMv2/FV_regridded`. [ADD DOI / access point]

**Observations and reanalysis**
- CRU TS v4.09 precipitation (Harris et al., 2020). [ADD DOI]
- ERA5 500 hPa geopotential (Hersbach et al., 2020), file `ERA5_Z500_all_1979-2022.nc`. [CHECK: source (CDS or NCAR RDA d633000) and how the file was assembled]

**Intermediate files used as inputs (not regenerated by code in this archive)** [CHECK each]
- DJF-mean SLP for all members, 1951–2100: `/glade/campaign/univ/udrt0019/b.e21.BSSP370cmip6.f09_g17.LE2-50members.cam.h0.PSL.1951-2100_DJF_20N-90N_all-lons.nc` (used by `al_index_eof.py`, `fig_s14_slp_wetdry_map.py`). [CHECK: script that made it]
- Monthly Z500 (GPH500) for 1980–2000 and 2080–2100, 20–70°N, all members: `/glade/campaign/univ/udrt0019/unsb0038/...GPH500.daily.resampled.monthly.*.20-70N.nc` (used by `Zstar500_SOM_3x3_composite.ipynb`, `CESM2vsOBS_precip_Zstar.ipynb`). Daily Z500 resampled to monthly means. [CHECK: script that made it]

**Included in `data/`**
- `huc2_western_us.gpkg`: USGS Watershed Boundary Dataset HUC-2 polygons (retrieved with `pygeohydro`).
- `som_wetdry_members.json`: SOM node assignments.

---

## Software

Two Python environments were used; package versions are recorded in:
- `requirements_som_validation.txt` (pip): SOM, decomposition, and most figure scripts.
- `requirements_npl-2026a.txt` (conda; NCAR's `npl-2026a` environment): `Zstar500_SOM_3x3_composite.ipynb` and other notebooks. [CHECK which notebooks used which]

Key packages: numpy, scipy, xarray, dask, matplotlib, cartopy, geopandas, pygeohydro, scikit-learn, MiniSom, somoclu.

**Note:** if cartopy reports `PROJ: proj_create_from_database: Open of .../share/proj failed`, set `PROJ_DATA` to pyproj's data directory, e.g. `export PROJ_DATA=$(python -c "import pyproj; print(pyproj.datadir.get_data_dir())")`.

---

## Use of AI tools

Claude from Anthropic was used to assist in data processing, script development, and graphic generation. All generated code and analytical outputs were independently validated against standard methods by the Authors

---

## License

OPEN

## Citation

[ADD Zenodo DOI once reserved]
