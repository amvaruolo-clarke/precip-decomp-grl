'''
fig_s1_precip_hist.py
---------------------
Fig. S1: distribution across the 50 CESM2-LE members of the area-weighted mean
DJF precipitation change (2081-2100 minus 1981-2000) for
  a) Northern California (37-42N, 120-124W)
  b) Southwest US (32.5-42N, 102.5-125W; as in Kuo et al. 2025)
Wet node (2,0) and dry node (0,2) members are marked; dashed lines show
no change (black) and the ensemble mean (gray).

Extracted from AL_variability_combined_final-3.ipynb (cells 4, 7, 8, 23, 24).
'''

import os
import glob
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Configuration ──────────────────────────────────────────────────────────────

PR_DIR = '/glade/campaign/univ/udrt0019/EB2005decomp_R1_202607/CESM2/19-71N/'   # July pipeline DJF precipitation
OUT_FIG = '/glade/u/home/avclarke/precip_decomp_grl/output/figs/figS1_norcal_swus_precip_hist.png'

REGIONS = [
    ('Northern California (37–42°N, 120–124°W)', (37.0, 42.0), (236.0, 240.0)),
    ('Southwest US (32.5–42°N, 102.5–125°W)',     (32.5, 42.0), (235.0, 257.5)),
]

DRY_NODE, WET_NODE = (0, 2), (2, 0)
DRY_COLOR = '#8C510A'   # brown
WET_COLOR = '#01665E'   # dark teal

NODES = {
    (0, 2): ['1121.007', '1141.008', '1161.009', '1231.004', '1231.005',
             '1251.003', '1281.001', '1301.008'],
    (2, 0): ['1081.005', '1231.001', '1231.009', '1281.002', '1281.003', '1281.010'],
}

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

# ── Helpers ────────────────────────────────────────────────────────────────────

def member_file(prefix, m):
    '''One DJF precipitation file per member (July pipeline naming).'''
    files = glob.glob(os.path.join(PR_DIR, f'{prefix}.f09_g17.LE2-{m}.cam.DJF.*.19-71N_precipitation.nc'))
    if len(files) != 1:
        raise FileNotFoundError(f'{prefix} {m}: found {len(files)} files')
    return files[0]


def load_pr(prefix):
    das = [xr.open_dataset(member_file(prefix, m))['__xarray_dataarray_variable__']
           for m in ALL_MEMS]
    return xr.concat(das, dim='ensemble').assign_coords(ensemble=('ensemble', ALL_MEMS))


def region_mean(pr, lat, lon):
    '''Cosine-weighted area mean over a lat/lon box (as in the notebook).'''
    pr_r = pr.sel(lat=slice(*lat), lon=slice(*lon))
    w = xr.DataArray(np.cos(np.deg2rad(pr_r['lat'].values)),
                     coords={'lat': pr_r['lat']}, dims='lat')
    return (pr_r * w).sum(dim=['lat', 'lon']) / (w.sum() * pr_r.sizes['lon'])

# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    pr_hist = load_pr('b.e21.BHISTcmip6')
    pr_proj = load_pr('b.e21.BSSP370cmip6')

    dry_idx = [ALL_MEMS.index(m) for m in NODES[DRY_NODE]]
    wet_idx = [ALL_MEMS.index(m) for m in NODES[WET_NODE]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for k, (ax, (title, lat, lon)) in enumerate(zip(axes, REGIONS)):
        change = (region_mean(pr_proj, lat, lon).mean('time')
                  - region_mean(pr_hist, lat, lon).mean('time')).values
        print(f'{title}: ensemble mean {change.mean():+.2f} mm/day | '
              f'dry {change[dry_idx].mean():+.2f} | wet {change[wet_idx].mean():+.2f}')

        ax.hist(change, bins=15, color='0.6', alpha=0.7, edgecolor='k', zorder=1)
        ax.scatter(change[dry_idx], np.full(len(dry_idx), 0.3), color=DRY_COLOR, s=80,
                   marker='o', zorder=4, label=f'Dry node {DRY_NODE} (n={len(dry_idx)})')
        ax.scatter(change[wet_idx], np.full(len(wet_idx), 0.3), color=WET_COLOR, s=80,
                   marker='^', zorder=4, label=f'Wet node {WET_NODE} (n={len(wet_idx)})')
        ax.axvline(0, color='k', lw=2.5, ls='--', label='No change')
        ax.axvline(change.mean(), color='0.5', lw=2.5, ls='--', alpha=0.8, label='Ens. mean')
        ax.set_xlabel('Precipitation change (mm day$^{-1}$)', fontsize=14)
        ax.set_title(title, fontsize=14)
        ax.grid(alpha=0.3)
        ax.tick_params(axis='both', labelsize=13)
        ax.text(-0.08 if k == 0 else -0.05, 1.02, 'ab'[k] + ')', transform=ax.transAxes,
                fontsize=14, va='bottom')

    axes[0].set_ylabel('Count', fontsize=14)
    axes[0].legend(fontsize=12)

    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
    fig.savefig(OUT_FIG, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {OUT_FIG}')


if __name__ == '__main__':
    main()
