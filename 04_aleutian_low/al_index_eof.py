'''
al_index_eof.py
---------------
Aleutian Low (AL) index from CESM2-LE DJF sea level pressure, and Fig. S15.

Method (as in AL_variability_combined_final.ipynb, cell 10; following Lee & Polvani 2024):
  - DJF-mean SLP over the North Pacific, 20-70N, 120E-120W (120-240E), hPa
  - anomalies, weighted by sqrt(cos(lat)); time mean removed per member
  - EOF via SVD, computed separately for each member over 1951-2100
  - sign: positive = weaker AL (EOF1 positive near 50N, 180)
  - index = PC1 standardized over 1951-2100 per member (ddof = 1)
  - regression map: unweighted anomalies regressed on the standardized PC1 (hPa per sigma)

Outputs (OUT_DIR):
  al_index_yearly.nc          al_index (ensemble, year)  -- read by fig4_revised.py etc.
  al_index_period_means.nc    al_hist, al_futr (ensemble) -- 1981-2000 and 2081-2100 means
  figs/figS15_al_eof.png      (a) ensemble-mean EOF1 regression pattern, (b) variance explained
'''

import os
import numpy as np
import xarray as xr
from scipy.linalg import svd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ── Configuration ──────────────────────────────────────────────────────────────

PSL_FILE = ('/glade/campaign/univ/udrt0019/b.e21.BSSP370cmip6.f09_g17.LE2-50members.'
            'cam.h0.PSL.1951-2100_DJF_20N-90N_all-lons.nc')
OUT_DIR = '/glade/u/home/avclarke/precip_decomp_grl/output/'
FIG_FILE = os.path.join(OUT_DIR, 'figs', 'figS15_al_eof.png')

AL_BOX = {'lat': (20, 70), 'lon': (120, 240)}
HIST, FUTR = (1981, 2000), (2081, 2100)
N_EOFS = 3
ERA5_EOF1 = 36.5            # Lee & Polvani (2024), ERA5 EOF1 variance (%)

DRY_NODE, WET_NODE = (0, 2), (2, 0)
DRY_COLOR, WET_COLOR = '#8C510A', '#01665E'
NODES = {
    (0, 2): ['1121.007', '1141.008', '1161.009', '1231.004', '1231.005',
             '1251.003', '1281.001', '1301.008'],
    (2, 0): ['1081.005', '1231.001', '1231.009', '1281.002', '1281.003', '1281.010'],
}

# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ds = xr.open_dataset(PSL_FILE)
    psl = ds[list(ds.data_vars)[0]]
    if float(psl.isel(ensemble=0, time=0).mean()) > 5000:
        psl = psl / 100.0                                   # Pa -> hPa
    mems = np.array([str(m) for m in psl.ensemble.values])
    years = psl['time'].values.astype(int)

    psl_np = psl.sel(lat=slice(*AL_BOX['lat']), lon=slice(*AL_BOX['lon']))
    anom = psl_np - psl_np.sel(time=slice(*HIST)).mean('time')
    nens, ntime, nlat, nlon = anom.shape
    lat, lon = anom.lat.values, anom.lon.values
    w = np.sqrt(np.cos(np.deg2rad(lat)))[None, :, None]
    ilat, ilon = np.argmin(np.abs(lat - 50)), np.argmin(np.abs(lon - 180))

    pc1std = np.full((nens, ntime), np.nan)
    expvar = np.full((nens, N_EOFS), np.nan)
    regr = np.full((nens, nlat, nlon), np.nan)
    A = anom.values
    for m in range(nens):
        X = (A[m] * w).reshape(ntime, -1)
        X = X - X.mean(axis=0, keepdims=True)
        U, s, Vt = svd(X, full_matrices=False)
        eof1, pc1 = Vt[0].reshape(nlat, nlon), U[:, 0] * s[0]
        if eof1[ilat, ilon] < 0:                            # positive = weaker AL
            pc1 = -pc1
        pc = pc1 / pc1.std(ddof=1)
        Xr = A[m].reshape(ntime, -1)
        Xr = Xr - Xr.mean(axis=0, keepdims=True)
        regr[m] = ((Xr.T @ pc) / (ntime - 1)).reshape(nlat, nlon)
        pc1std[m] = pc
        expvar[m] = s[:N_EOFS] ** 2 / np.sum(s ** 2)

    for k in range(N_EOFS):
        print(f'AL EOF{k + 1} variance explained: {100 * expvar[:, k].mean():.1f}% '
              f'+/- {100 * expvar[:, k].std():.1f}%')
    print(f'(Lee & Polvani 2024, ERA5 EOF1: {ERA5_EOF1}%)')

    # ── outputs used downstream ────────────────────────────────────────────────
    os.makedirs(os.path.join(OUT_DIR, 'figs'), exist_ok=True)
    al = xr.DataArray(pc1std, dims=('ensemble', 'year'),
                      coords={'ensemble': np.arange(nens), 'year': years}, name='al_index')
    out = al.to_dataset()
    out.attrs['sign'] = 'positive = weaker Aleutian Low; standardized over 1951-2100 per member'
    out.attrs['members'] = ', '.join(mems)
    out.to_netcdf(os.path.join(OUT_DIR, 'al_index_yearly.nc'))
    xr.Dataset({'al_hist': al.sel(year=slice(*HIST)).mean('year'),
                'al_futr': al.sel(year=slice(*FUTR)).mean('year')}
               ).to_netcdf(os.path.join(OUT_DIR, 'al_index_period_means.nc'))
    print(f'Saved AL index files to {OUT_DIR}')

    # ── Fig. S15 ───────────────────────────────────────────────────────────────
    dry_idx = [int(np.where(mems == m)[0][0]) for m in NODES[DRY_NODE]]
    wet_idx = [int(np.where(mems == m)[0][0]) for m in NODES[WET_NODE]]
    other_idx = np.setdiff1d(np.arange(nens), dry_idx + wet_idx)

    fig = plt.figure(figsize=(14, 5))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[2, 1], wspace=0.35)

    ax1 = fig.add_subplot(gs[0], projection=ccrs.PlateCarree(central_longitude=180))
    ax1.set_extent([-60, 60, 20, 70], crs=ccrs.PlateCarree(central_longitude=180))
    cf = ax1.contourf(lon, lat, regr.mean(0), levels=np.linspace(-8, 8, 25), cmap='RdBu_r',
                      transform=ccrs.PlateCarree(), extend='both')
    ax1.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax1.add_feature(cfeature.BORDERS, linewidth=0.5)
    ax1.gridlines(draw_labels=True, linestyle=':', alpha=0.4)
    plt.colorbar(cf, ax=ax1, orientation='horizontal', pad=0.07, shrink=0.8,
                 label='Regression of MSLP with North Pacific PC1 (hPa per $\\sigma$)')
    ax1.text(0.0, 1.08, 'a)', transform=ax1.transAxes, fontsize=13, va='bottom')

    ax2 = fig.add_subplot(gs[1])
    x = np.arange(1, N_EOFS + 1)
    ax2.bar(x, 100 * expvar.mean(0), color='#7570b3', alpha=0.7,
            yerr=100 * expvar.std(0), capsize=6, error_kw={'lw': 1.5})
    rng = np.random.default_rng(42)
    for k in range(N_EOFS):
        for idx, color in [(other_idx, 'grey'), (dry_idx, DRY_COLOR), (wet_idx, WET_COLOR)]:
            ax2.scatter(rng.uniform(x[k] - 0.2, x[k] + 0.2, len(idx)), 100 * expvar[idx, k],
                        color=color, s=15, alpha=0.5, zorder=3)
    ax2.axhline(ERA5_EOF1, color='k', lw=1.5, ls=':')
    ax2.legend(handles=[
        mpatches.Patch(facecolor='#7570b3', alpha=0.7, label='Ensemble mean $\\pm$1$\\sigma$'),
        mpatches.Patch(facecolor=DRY_COLOR, alpha=0.7, label=f'Dry node {DRY_NODE}'),
        mpatches.Patch(facecolor=WET_COLOR, alpha=0.7, label=f'Wet node {WET_NODE}'),
        mpatches.Patch(facecolor='grey', alpha=0.5, label='Other members'),
        Line2D([0], [0], color='k', lw=1.5, ls=':',
               label=f'ERA5 EOF1 {ERA5_EOF1}%\n(Lee & Polvani 2024)')],
        fontsize=8, loc='upper right')
    ax2.set_xlabel('EOF number', fontsize=11)
    ax2.set_ylabel('Variance explained (%)', fontsize=11)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f'EOF{k}' for k in x], fontsize=10)
    ax2.set_ylim(0, 70)
    ax2.grid(alpha=0.3, axis='y')
    ax2.text(-0.12, 1.02, 'b)', transform=ax2.transAxes, fontsize=13, va='bottom')

    fig.subplots_adjust(left=0.08)
    fig.savefig(FIG_FILE, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {FIG_FILE}')


if __name__ == '__main__':
    main()
