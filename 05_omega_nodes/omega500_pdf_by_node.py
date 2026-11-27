'''
omega500_pdf_by_node.py
-----------------------
Reviewer request: compare future-minus-historical omega500 PDFs and the
frequency of strong ascent across SOM nodes (wet node (2,0) vs dry node (0,2)).

CESM2-LENS2, DJF, 50 members, 1981-2000 vs 2081-2100 (SSP3-7.0).
Uses the same per-member histogram files as eb2005_decomposition.py.

Analyses (all members, all 9 nodes, wet vs dry highlighted)
  1. Domain-mean (area-weighted) omega500 PDF change, dPDF = PDF_fut - PDF_hist
  2. Change in strong-ascent frequency for several thresholds (sensitivity)
  3. Bin-resolved EB dynamic term, P_w,hist * dPDF (links 1-2 to Eq. 1)
  Wet vs dry significance: two-sample permutation test (same as Fig. 4b)

Outputs
  omega500_pdf_by_node_<region>.nc
  figs/: dpdf_som_grid, dpdf_wet_vs_dry, strong_ascent_by_node (png, 300 dpi)
'''

import os
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Configuration ──────────────────────────────────────────────────────────────

# July (R1) pipeline: eb2005_preprocess_CESM.py + make_precipitation_files_CESM.py
# 50 hPa/day bins spanning -700 to +1500 hPa/day (full range of daily omega500)
DATA_DIR = '/glade/campaign/univ/udrt0019/EB2005decomp_R1_202607/CESM2/19-71N/'
BAND = '19-71N'
OUTPUT_DIR = '/glade/u/home/avclarke/precip_decomp_grl/output/'

BIN_WIDTH = 50.0                 # same as eb2005_decomposition.py
OMEGA_UNITS = 'hPa day$^{-1}$'   # VERIFY against printed bin centers

# Averaging regions (lon in 0-360). 'wna' matches the domain used for the
# omega-precip correlation in the R2 response (28-55N, 100-140W).
REGIONS = {
    'som': {'lat': (24.0, 56.0), 'lon': (230.0, 260.0)},   # SOM training domain, 24-56N, 130-100W
    'wna': {'lat': (28.0, 55.0), 'lon': (220.0, 260.0)},
    'california': {'lat': (32.5, 42.0), 'lon': (235.5, 246.0)},
}
REGION = 'som'

# CESM OMEGA is positive downward, so ascent = negative omega.
# The script checks this against P|omega and warns if it looks flipped.
ASCENT_IS_NEGATIVE = False

# Strong-ascent thresholds (magnitude, same units as bin centers).
# A bin counts as strong ascent only if the WHOLE bin lies beyond the threshold.
STRONG_ASCENT_THRESHOLDS = [100.0, 200.0, 300.0, 400.0]

N_PERM = 10000
SEED = 1

WET_NODE = (2, 0)
DRY_NODE = (0, 2)
WET_COLOR = '#01665E'
DRY_COLOR = '#8C510A'

ALL_MEMS = [
    '1001.001', '1021.002', '1041.003', '1061.004', '1081.005',
    '1101.006', '1121.007', '1141.008', '1161.009', '1181.010',
    '1231.001', '1231.002', '1231.003', '1231.004', '1231.005',
    '1231.006', '1231.007', '1231.008', '1231.009', '1231.010',
    '1251.001', '1251.002', '1251.003', '1251.004', '1251.005',
    '1251.006', '1251.007', '1251.008', '1251.009', '1251.010',
    '1281.001', '1281.002', '1281.003', '1281.004', '1281.005',
    '1281.006', '1281.007', '1281.008', '1281.009', '1281.010',
    '1301.001', '1301.002', '1301.003', '1301.004', '1301.005',
    '1301.006', '1301.007', '1301.008', '1301.009', '1301.010',
]

# Final MiniSom 3x3 BMU assignments (seed=1), indices into ALL_MEMS.
# From the SOM validation notebook -- NOT the placeholder in fig3_decomposition-3.ipynb.
WINMAP = {
    (0, 0): [21, 24, 33, 38, 41, 44],
    (0, 1): [11, 35, 46],
    (0, 2): [6, 7, 8, 13, 14, 22, 30, 47],
    (1, 0): [1, 3, 9, 16, 23, 26, 27, 37, 42],
    (1, 1): [0, 20, 29, 36, 40],
    (1, 2): [2, 12, 17, 45, 48],
    (2, 0): [4, 10, 18, 31, 32, 39],
    (2, 1): [25, 28, 34, 43],
    (2, 2): [5, 15, 19, 49],
}
SOM_KEYS = sorted(WINMAP.keys())

# ── File path helpers (July pipeline naming) ──────────────────

def hist_omega_file(m):
    return os.path.join(DATA_DIR,
        f'b.e21.BHISTcmip6.f09_g17.LE2-{m}.cam.DJF.1981-2000.{BAND}_omega_histogram.nc')

def futr_omega_file(m):
    return os.path.join(DATA_DIR,
        f'b.e21.BSSP370cmip6.f09_g17.LE2-{m}.cam.DJF.2081-2100.{BAND}_omega_histogram.nc')

def hist_pr_omega_file(m):
    return os.path.join(DATA_DIR,
        f'b.e21.BHISTcmip6.f09_g17.LE2-{m}.cam.DJF.1981-2000.{BAND}_Pr_omega_histogram.nc')

# ── Helpers ────────────────────────────────────────────────────────────────────

def check_partition(winmap, n):
    idx = sorted(i for v in winmap.values() for i in v)
    if idx != list(range(n)):
        raise ValueError('WINMAP is not a clean partition of the ensemble members')


def load_ens(files, var):
    da = xr.open_mfdataset(files, combine='nested', concat_dim='ensemble')[var]
    return da.assign_coords(ensemble=np.arange(len(files)),
                            member=('ensemble', ALL_MEMS))


def subset(da, region):
    return da.sel(lat=slice(*region['lat']), lon=slice(*region['lon']))


def area_mean(da):
    w = np.cos(np.deg2rad(da['lat']))
    return da.weighted(w).mean(dim=('lat', 'lon'), skipna=True)


def perm_test(a, b, n_perm=N_PERM, seed=SEED):
    '''Two-sided permutation test on difference of means along axis 0.
    a, b: arrays (members, ...). Returns (obs_diff, p).'''
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    obs = a.mean(0) - b.mean(0)
    pooled = np.concatenate([a, b], axis=0)
    na = a.shape[0]
    count = np.zeros_like(obs, dtype=float)
    for _ in range(n_perm):
        perm = rng.permutation(pooled.shape[0])
        d = pooled[perm[:na]].mean(0) - pooled[perm[na:]].mean(0)
        count += np.abs(d) >= np.abs(obs)
    return obs, (count + 1) / (n_perm + 1)


def node_label(key):
    return f'({key[0]}, {key[1]})'


def node_color(key):
    if key == WET_NODE:
        return WET_COLOR
    if key == DRY_NODE:
        return DRY_COLOR
    return 'C0'

# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print('=' * 60)
    print(f'omega500 PDF change by SOM node -- region: {REGION}')
    print('=' * 60)

    n = len(ALL_MEMS)
    check_partition(WINMAP, n)
    region = REGIONS[REGION]
    fig_dir = os.path.join(OUTPUT_DIR, 'figs')
    os.makedirs(fig_dir, exist_ok=True)

    # node lookup per member
    node_of = np.empty(n, dtype=object)
    for key, idx in WINMAP.items():
        for i in idx:
            node_of[i] = key
    wet_idx, dry_idx = WINMAP[WET_NODE], WINMAP[DRY_NODE]
    print(f'Wet node {WET_NODE}: n={len(wet_idx)} | Dry node {DRY_NODE}: n={len(dry_idx)}')

    # ── Load ───────────────────────────────────────────────────────────────────
    print('\nLoading and subsetting...')
    Hp = load_ens([hist_omega_file(m) for m in ALL_MEMS], 'histogram_OMEGA500')
    Hf = load_ens([futr_omega_file(m) for m in ALL_MEMS], 'histogram_OMEGA500')
    Hp = (subset(Hp.rename({'OMEGA500_bin': 'bins'}), region) * BIN_WIDTH).load()
    Hf = (subset(Hf.rename({'OMEGA500_bin': 'bins'}), region) * BIN_WIDTH).load()

    pr_files = [hist_pr_omega_file(m) for m in ALL_MEMS]
    pr_var = list(xr.open_dataset(pr_files[0]).data_vars)[0]      # unnamed DataArray
    PRw_p = load_ens(pr_files, pr_var)
    bdim = [d for d in PRw_p.dims if d not in ('ensemble', 'lat', 'lon')][0]
    if bdim != 'bins':
        PRw_p = PRw_p.rename({bdim: 'bins'})
    PRw_p = subset(PRw_p, region).load()
    if PRw_p.sizes['bins'] != Hp.sizes['bins']:
        raise ValueError(f'P|omega has {PRw_p.sizes["bins"]} bins, omega PDF has {Hp.sizes["bins"]}')
    PRw_p = PRw_p.assign_coords(bins=Hp['bins'].values)

    bins = Hp['bins'].values
    print(f'Region grid: {Hp.sizes["lat"]} lat x {Hp.sizes["lon"]} lon')
    print(f'Bin centers ({len(bins)}): {bins}')

    # ── Validation checks ──────────────────────────────────────────────────────
    tot = area_mean(Hp.sum('bins'))
    print(f'\nCheck: sum of PDF over bins (should be ~1): '
          f'min={float(tot.min()):.4f}, max={float(tot.max()):.4f}')

    pw = area_mean(PRw_p.mean('ensemble')).values
    ok = np.isfinite(pw)
    r_sign = np.corrcoef(bins[ok], pw[ok])[0, 1]
    print(f'Check: corr(bin center, P|omega) = {r_sign:+.2f}')
    if ASCENT_IS_NEGATIVE and r_sign > 0:
        print('  WARNING: precip increases with omega -> ascent may be POSITIVE. '
              'Set ASCENT_IS_NEGATIVE = False?')
    if not ASCENT_IS_NEGATIVE and r_sign < 0:
        print('  WARNING: precip decreases with omega -> ascent may be NEGATIVE.')

    # ── 1. Domain-mean PDFs and change ─────────────────────────────────────────
    pdf_h = area_mean(Hp)                # (ensemble, bins)
    pdf_f = area_mean(Hf)
    dpdf = pdf_f - pdf_h

    # ── 3. Bin-resolved EB dynamic term (empty bins contribute zero) ──────────
    dyn_b = area_mean((PRw_p * (Hf - Hp)).fillna(0.0))   # (ensemble, bins), mm/day

    # ── 2. Strong-ascent frequency ─────────────────────────────────────────────
    asc = -bins if ASCENT_IS_NEGATIVE else bins
    thr = np.array(STRONG_ASCENT_THRESHOLDS)
    masks = np.stack([(asc - BIN_WIDTH / 2) >= t - 1e-6 for t in thr])  # (thr, bins)
    mask_da = xr.DataArray(masks, dims=('threshold', 'bins'),
                           coords={'threshold': thr, 'bins': bins})
    freq_h = (pdf_h * mask_da).sum('bins')    # (ensemble, threshold)
    freq_f = (pdf_f * mask_da).sum('bins')
    dfreq = freq_f - freq_h
    dfreq_rel = 100 * dfreq / freq_h.where(freq_h > 0)

    print('\nStrong-ascent thresholds (ensemble-mean historical frequency):')
    for k, t in enumerate(thr):
        print(f'  |omega| >= {t:g}: hist freq = {100 * float(freq_h[:, k].mean()):.2f}% of days, '
              f'bins used = {bins[masks[k]]}')

    # ── Statistics: wet vs dry ─────────────────────────────────────────────────
    _, p_dpdf = perm_test(dpdf.values[wet_idx], dpdf.values[dry_idx])
    _, p_dyn = perm_test(dyn_b.values[wet_idx], dyn_b.values[dry_idx])
    d_freq, p_freq = perm_test(dfreq.values[wet_idx], dfreq.values[dry_idx])
    _, p_freq_h = perm_test(freq_h.values[wet_idx], freq_h.values[dry_idx])
    _, p_freq_f = perm_test(freq_f.values[wet_idx], freq_f.values[dry_idx])

    print('\nChange in strong-ascent frequency (percentage points of days):')
    header = '  node      n  ' + '  '.join(f'>={t:>4g}' for t in thr)
    print(header)
    rows = [('All', list(range(n)))] + [(node_label(k), WINMAP[k]) for k in SOM_KEYS]
    for lab, idx in rows:
        vals = '  '.join(f'{100 * float(dfreq[idx, k].mean()):+6.2f}' for k in range(len(thr)))
        print(f'  {lab:<8} {len(idx):>2}  {vals}')
    print('  Wet - dry: ' + '  '.join(f'{100 * d:+.2f} (p={p:.3f})'
                                      for d, p in zip(d_freq, p_freq)))
    print('  Hist freq wet vs dry p: ' + ', '.join(f'{p:.3f}' for p in p_freq_h))
    print('  Futr freq wet vs dry p: ' + ', '.join(f'{p:.3f}' for p in p_freq_f))
    print(f'  Bins with wet-dry dPDF p<0.05: {bins[p_dpdf < 0.05]}')
    print(f'  Bins with wet-dry dyn term p<0.05: {bins[p_dyn < 0.05]}')

    # ── Save ───────────────────────────────────────────────────────────────────
    ds = xr.Dataset(
        {
            'pdf_hist': pdf_h, 'pdf_futr': pdf_f, 'dpdf': dpdf,
            'dyn_by_bin': dyn_b,
            'freq_hist': freq_h, 'freq_futr': freq_f,
            'dfreq': dfreq, 'dfreq_rel': dfreq_rel,
            'node_row': ('ensemble', np.array([k[0] for k in node_of])),
            'node_col': ('ensemble', np.array([k[1] for k in node_of])),
            'p_dpdf_wet_dry': ('bins', p_dpdf),
            'p_dyn_wet_dry': ('bins', p_dyn),
            'p_dfreq_wet_dry': ('threshold', p_freq),
        },
        attrs={
            'description': 'Area-weighted omega500 PDFs, PDF change, strong-ascent '
                           'frequency, and bin-resolved EB dynamic term by member',
            'region': f'{REGION}: lat {region["lat"]}, lon {region["lon"]}',
            'hist_period': '1981-2000 DJF', 'futr_period': '2081-2100 DJF',
            'wet_node': str(WET_NODE), 'dry_node': str(DRY_NODE),
            'ascent_is_negative': int(ASCENT_IS_NEGATIVE),
            'bin_width': BIN_WIDTH,
            'significance': f'two-sample permutation test, n_perm={N_PERM}, seed={SEED}',
        },
    )
    ds['dyn_by_bin'].attrs['units'] = 'mm/day'
    ds['dfreq_rel'].attrs['units'] = '%'
    out_nc = os.path.join(OUTPUT_DIR, f'omega500_pdf_by_node_{REGION}.nc')
    ds.to_netcdf(out_nc)
    print(f'\nSaved: {out_nc}')

    # ── Figure A: dPDF for every node ──────────────────────────────────────────
    ens_mean = dpdf.mean('ensemble')
    letters = 'abcdefghi'
    fig, axes = plt.subplots(3, 3, figsize=(11, 9), sharex=True, sharey=True)
    for k, key in enumerate(SOM_KEYS):
        ax = axes[key]
        idx = WINMAP[key]
        for i in idx:
            ax.plot(bins, dpdf[i], color='0.75', lw=0.7)
        ax.plot(bins, dpdf[idx].mean('ensemble'), color=node_color(key), lw=2,
                label='Node mean')
        ax.plot(bins, ens_mean, 'k--', lw=1, label='Ensemble mean')
        ax.axhline(0, color='k', lw=0.5)
        ax.axvline(0, color='k', lw=0.5, ls=':')
        ax.set_title(f'{letters[k]}) Node {node_label(key)}; n = {len(idx)}', fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel(f'$\\omega_{{500}}$ ({OMEGA_UNITS})')
    for ax in axes[:, 0]:
        ax.set_ylabel('$\\Delta$PDF (fraction of days)')
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f'dpdf_som_grid_{REGION}.png'), dpi=300)
    plt.close(fig)

    # ── Figure B: wet vs dry dPDF and bin-resolved dynamic term ───────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    panels = [(dpdf, p_dpdf, '$\\Delta$PDF (fraction of days)', 'a'),
              (dyn_b, p_dyn, 'Dynamic term by bin (mm day$^{-1}$)', 'b')]
    for ax, (da, p, ylab, let) in zip(axes, panels):
        for key, col in [(WET_NODE, WET_COLOR), (DRY_NODE, DRY_COLOR)]:
            sub = da[WINMAP[key]]
            mu, sd = sub.mean('ensemble'), sub.std('ensemble')
            ax.plot(bins, mu, color=col, lw=2,
                    label=f'{"Wet" if key == WET_NODE else "Dry"} node {node_label(key)} '
                          f'(n={len(WINMAP[key])})')
            ax.fill_between(bins, mu - sd, mu + sd, color=col, alpha=0.2)
        ax.plot(bins, da.mean('ensemble'), 'k--', lw=1, label='All members (n=50)')
        sig = p < 0.05
        ax.plot(bins[sig], np.full(sig.sum(), ax.get_ylim()[1] * 0.95), 'k*', ms=6,
                label='Wet vs dry p<0.05')
        ax.axhline(0, color='k', lw=0.5)
        ax.axvline(0, color='k', lw=0.5, ls=':')
        ax.set_xlabel(f'$\\omega_{{500}}$ ({OMEGA_UNITS})')
        ax.set_ylabel(ylab)
        ax.set_title(f'{let})', loc='left')
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f'dpdf_wet_vs_dry_{REGION}.png'), dpi=300)
    plt.close(fig)

    # ── Figure C: change in strong-ascent frequency by node ────────────────────
    labels = ['All'] + [node_label(k) for k in SOM_KEYS]
    groups = [list(range(n))] + [WINMAP[k] for k in SOM_KEYS]
    colors = ['0.5'] + [node_color(k) for k in SOM_KEYS]
    fig, axes = plt.subplots(1, len(thr), figsize=(4.5 * len(thr), 4), sharey=True)
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(SEED)
    for k, ax in enumerate(axes):
        data = [100 * dfreq.values[g, k] for g in groups]
        ax.boxplot(data, positions=range(len(groups)), widths=0.6,
                   showfliers=False, medianprops={'color': 'k'})
        for j, (d, c) in enumerate(zip(data, colors)):
            ax.scatter(j + rng.uniform(-0.15, 0.15, len(d)), d, s=12, color=c, zorder=3)
        ax.axhline(0, color='k', lw=0.5)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(labels, rotation=45, fontsize=8)
        ax.set_title(f'{letters[k]}) |$\\omega$| $\\geq$ {thr[k]:g}; '
                     f'wet vs dry p={p_freq[k]:.3f}', fontsize=10)
    axes[0].set_ylabel('$\\Delta$ strong-ascent frequency (% of days)')
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f'strong_ascent_by_node_{REGION}.png'), dpi=300)
    plt.close(fig)

    print(f'Figures saved to {fig_dir}')
    print('\nDone.')


if __name__ == '__main__':
    main()
