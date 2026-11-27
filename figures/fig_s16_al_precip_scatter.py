'''
al_precip_scatter.py
--------------------
SI figure: historical (1981-2000) relationship between the Aleutian Low (AL) index
and DJF precipitation over western North America (SOM domain, 24-56N, 130-100W).

  a) Interannual: DJF AL index vs DJF precipitation for every member and year,
     1981-2000, both as deviations from the ensemble mean of that year (removes
     the forced signal; 50 members x 20 years = 1000 points).
  b) Cross-member: 1981-2000 mean AL index vs 1981-2000 mean precipitation,
     one point per member, colored by node.

Pearson r with permutation p-values (10,000 shuffles, seed = 1).
Sign: AL index positive = weaker AL.

Inputs: al_index_yearly.nc (yearly AL index), per-member DJF precipitation files
        (historical files are labeled 2081-2100 in the filename but contain
        1981-2000), node labels from omega500_pdf_by_node_som.nc.
Output: figs/al_precip_scatter_hist.png
'''

import os
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Configuration ──────────────────────────────────────────────────────────────

R2_DIR = '/glade/u/home/avclarke/precip_decomp_grl/output/'
AL_YR_FILE = os.path.join(R2_DIR, 'al_index_yearly.nc')
NODE_FILE = os.path.join(R2_DIR, 'omega500_pdf_by_node_som.nc')
PR_DIR = '/glade/campaign/univ/udrt0019/EB2005decomp_R1_202607/CESM2/19-71N/'
OUT_FIG = os.path.join(R2_DIR, 'figs', 'figS16_al_precip_scatter_swus.png')

HIST = (1981, 2000)
# SW US box as in R1 and Kuo et al. (2025): 32.5-42N, 125-102.5W
REGION = {'lat': (32.5, 42.0), 'lon': (235.0, 257.5)}
REGION_NAME = 'southwestern US'
SINGLE_PANEL = True        # True: cross-member scatter only (as in R1)
N_PERM = 10000
SEED = 1

WET_NODE, DRY_NODE = (2, 0), (0, 2)
WET_COLOR, DRY_COLOR, OTHER_COLOR = '#01665E', '#8C510A', '0.7'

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

def hist_pr_file(m):
    # historical DJF precipitation (July pipeline naming)
    return os.path.join(PR_DIR,
        f'b.e21.BHISTcmip6.f09_g17.LE2-{m}.cam.DJF.1981-2000.19-71N_precipitation.nc')


def area_mean(da):
    w = np.cos(np.deg2rad(da['lat']))
    return da.weighted(w).mean(dim=('lat', 'lon'))


def perm_corr(x, y, n_perm=N_PERM, seed=SEED):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x), np.asarray(y)
    r_obs = np.corrcoef(x, y)[0, 1]
    null = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(n_perm)])
    return r_obs, (np.sum(np.abs(null) >= np.abs(r_obs)) + 1) / (n_perm + 1)


def fmt_p(p):
    return f'p={p:.3f}' if p >= 0.001 else 'p<0.001'

# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    # precipitation: area mean over the SOM domain, per member and year
    pr = xr.open_mfdataset([hist_pr_file(m) for m in ALL_MEMS], combine='nested',
                           concat_dim='ensemble')['__xarray_dataarray_variable__']
    tdim = [d for d in pr.dims if d not in ('ensemble', 'lat', 'lon')][0]
    pr = pr.sel(lat=slice(*REGION['lat']), lon=slice(*REGION['lon']))
    pr = area_mean(pr).load()                                       # (ensemble, time)
    if pr.sizes[tdim] != HIST[1] - HIST[0] + 1:
        raise ValueError(f'Expected {HIST[1] - HIST[0] + 1} years, got {pr.sizes[tdim]}')
    pr = pr.rename({tdim: 'year'}).assign_coords(year=np.arange(HIST[0], HIST[1] + 1))
    if float(pr.mean()) < 1e-3:                                     # m/s -> mm/day
        pr = pr * 1000 * 86400
        print('Converted precipitation from m/s to mm/day')
    print(f'{REGION_NAME} DJF precipitation, 1981-2000 mean: {float(pr.mean()):.2f} mm/day')

    # AL index, same members and years
    al = xr.open_dataset(AL_YR_FILE).al_index.sel(year=slice(*HIST))  # (ensemble, year)
    al_v, pr_v = al.values, pr.values

    # nodes
    om = xr.open_dataset(NODE_FILE)
    rows, cols = om.node_row.values, om.node_col.values
    wet = np.where((rows == WET_NODE[0]) & (cols == WET_NODE[1]))[0]
    dry = np.where((rows == DRY_NODE[0]) & (cols == DRY_NODE[1]))[0]

    # a) interannual, deviations from the ensemble mean of each year
    al_dev = (al_v - al_v.mean(0)).ravel()
    pr_dev = (pr_v - pr_v.mean(0)).ravel()
    r_a, p_a = perm_corr(al_dev, pr_dev)
    print(f'(a) interannual: r = {r_a:+.2f}, {fmt_p(p_a)}, n = {al_dev.size}')

    # b) cross-member 1981-2000 means
    al_m, pr_m = al_v.mean(1), pr_v.mean(1)
    r_b, p_b = perm_corr(al_m, pr_m)
    print(f'(b) cross-member: r = {r_b:+.2f}, {fmt_p(p_b)}, n = {al_m.size}')

    # ── figure ─────────────────────────────────────────────────────────────────
    if SINGLE_PANEL:
        fig, ax = plt.subplots(figsize=(5.6, 4.6))
        axes = [None, ax]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))

    ax = axes[0] if not SINGLE_PANEL else None
    if ax is not None:
      ax.scatter(al_dev, pr_dev, s=6, color='0.55', alpha=0.5, lw=0)
      m, b = np.polyfit(al_dev, pr_dev, 1)
      xx = np.linspace(al_dev.min(), al_dev.max(), 50)
      ax.plot(xx, m * xx + b, 'k-', lw=1)
      ax.axhline(0, color='k', lw=0.5)
      ax.axvline(0, color='k', lw=0.5)
      ax.text(0.04, 0.05, f'r={r_a:+.2f}, {fmt_p(p_a)}', transform=ax.transAxes, fontsize=9,
              bbox=dict(fc='white', ec='none', pad=1.5, alpha=0.9))
      ax.set_xlabel('DJF AL index, deviation from ensemble mean ($\\sigma$; + = weaker AL)')
      ax.set_ylabel('DJF precipitation, deviation\nfrom ensemble mean (mm day$^{-1}$)')
      ax.set_title('a) Interannual, 1981-2000 (all members and years)', loc='left', fontsize=10)

    ax = axes[1]
    others = np.setdiff1d(np.arange(len(al_m)), np.concatenate([wet, dry]))
    ax.scatter(al_m[others], pr_m[others], s=18, color=OTHER_COLOR, label='Other nodes')
    ax.scatter(al_m[dry], pr_m[dry], s=26, color=DRY_COLOR,
               label=f'Dry node {DRY_NODE} (n={len(dry)})')
    ax.scatter(al_m[wet], pr_m[wet], s=26, color=WET_COLOR,
               label=f'Wet node {WET_NODE} (n={len(wet)})')
    m, b = np.polyfit(al_m, pr_m, 1)
    xx = np.linspace(al_m.min(), al_m.max(), 50)
    ax.plot(xx, m * xx + b, 'k-', lw=1)
    ax.axvline(0, color='k', lw=0.5)
    ax.text(0.04, 0.05, f'r={r_b:+.2f}, {fmt_p(p_b)}', transform=ax.transAxes, fontsize=9,
            bbox=dict(fc='white', ec='none', pad=1.5, alpha=0.9))
    ax.set_xlabel('1981-2000 mean AL index ($\\sigma$; + = weaker AL)')
    ax.set_ylabel(f'1981-2000 mean DJF {REGION_NAME}\nprecipitation (mm day$^{{-1}}$)')
    if not SINGLE_PANEL:
        ax.set_title('b) Across members, 1981-2000 means', loc='left', fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.18),
              ncol=3, handletextpad=0.3, columnspacing=1.0)

    fig.tight_layout(rect=[0, 0.05, 1, 1], w_pad=2.5)
    os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
    fig.savefig(OUT_FIG, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {OUT_FIG}')


if __name__ == '__main__':
    main()
