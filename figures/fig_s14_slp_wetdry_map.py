'''
slp_wetdry_map.py
-----------------
SI figure: how the Aleutian Low changes, forced and wet vs dry (2 x 2).

  a) Wet node (2,0) DJF SLP change      b) Dry node (0,2) DJF SLP change
  c) Ensemble-mean DJF SLP change       d) Wet minus dry DJF SLP change
  All changes are 2081-2100 minus 1981-2000. Contours in (a)-(c): each group's
  1981-2000 climatological SLP; markers: the AL center (SLP minimum) in each period.
  (d) stippled where wet - dry is significant (exact two-sample permutation test,
  all C(14,6) = 3003 relabelings, per grid cell; Benjamini-Hochberg FDR,
  alpha_FDR = 0.10; Wilks 2016). NPI box (solid) and SOM domain (dashed) outlined.

Inputs: DJF-mean PSL file (Pa or hPa; converted to hPa if needed), node labels
        from omega500_pdf_by_node_som.nc.
Output: figs/slp_wetdry_map.png ; prints summary numbers for the text.
'''

import os
from itertools import combinations
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import cartopy.crs as ccrs

# ── Configuration ──────────────────────────────────────────────────────────────

PSL_FILE = ('/glade/campaign/univ/udrt0019/b.e21.BSSP370cmip6.f09_g17.LE2-50members.'
            'cam.h0.PSL.1951-2100_DJF_20N-90N_all-lons.nc')
#R2_DIR = '/glade/u/home/avclarke/EB_paper/R2/'
R2_DIR = '/glade/u/home/avclarke/precip_decomp_grl/output/'
OUT_FIG = os.path.join(R2_DIR, 'figs', 'figS14_slp_wetdry_map.png')

NODE_FILE = os.path.join(R2_DIR, 'omega500_pdf_by_node_som.nc')
#OUT_FIG = os.path.join(R2_DIR, 'figs', 'slp_wetdry_map.png')

HIST, FUTR = (1981, 2000), (2081, 2100)
MAP = {'lat': (20.0, 75.0), 'lon': (120.0, 260.0)}
NPI_BOX = {'lat': (30.0, 65.0), 'lon': (160.0, 220.0)}
SOM_BOX = {'lat': (24.0, 56.0), 'lon': (230.0, 260.0)}
AL_SEARCH = {'lat': (30.0, 70.0), 'lon': (150.0, 230.0)}   # for the AL-center minimum
ALPHA_FDR = 0.10
SMOOTH = 10

WET_NODE, DRY_NODE = (2, 0), (0, 2)
WET_COLOR, DRY_COLOR = '#01665E', '#8C510A'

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

def area_mean(da):
    w = np.cos(np.deg2rad(da['lat']))
    return da.weighted(w).mean(dim=('lat', 'lon'))


def exact_perm_map(a, b):
    '''Exact two-sided permutation p-values for mean(a) - mean(b) at every cell.
    a: (na, ncell), b: (nb, ncell). Enumerates all relabelings of the pooled sample.'''
    pooled = np.concatenate([a, b], axis=0)
    n, na = pooled.shape[0], a.shape[0]
    combos = np.array(list(combinations(range(n), na)))            # (ncomb, na)
    sel = np.zeros((len(combos), n))
    sel[np.arange(len(combos))[:, None], combos] = 1.0
    sum_a = sel @ pooled                                            # (ncomb, ncell)
    d = sum_a / na - (pooled.sum(0) - sum_a) / (n - na)
    obs = a.mean(0) - b.mean(0)
    return np.mean(np.abs(d) >= np.abs(obs) - 1e-12, axis=0)


def fdr_mask(p, alpha=ALPHA_FDR):
    pv = np.asarray(p).ravel()
    ok = np.isfinite(pv)
    m = ok.sum()
    order = np.argsort(pv[ok])
    below = pv[ok][order] <= alpha * np.arange(1, m + 1) / m
    sig = np.zeros(m, dtype=bool)
    if below.any():
        sig[order[:np.max(np.where(below)[0]) + 1]] = True
    out = np.zeros(pv.size, dtype=bool)
    out[np.where(ok)[0]] = sig
    return out.reshape(np.shape(p))


def al_center(clim):
    box = clim.sel(lat=slice(*AL_SEARCH['lat']), lon=slice(*AL_SEARCH['lon']))
    i = np.unravel_index(int(box.argmin()), box.shape)
    return float(box.lon[i[1]]), float(box.lat[i[0]]), float(box.min())


def add_box(ax, b, **kw):
    ax.add_patch(mpatches.Rectangle((b['lon'][0], b['lat'][0]),
                                    b['lon'][1] - b['lon'][0], b['lat'][1] - b['lat'][0],
                                    fill=False, transform=ccrs.PlateCarree(), zorder=6, **kw))

# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    psl = xr.open_dataset(PSL_FILE)['__xarray_dataarray_variable__']
    if 'time' in psl.dims:
        psl = psl.rename({'time': 'year'})
    if float(psl.isel(ensemble=0, year=0).mean()) > 5000:
        psl = psl / 100.0
        print('Converted PSL from Pa to hPa')
    if [str(e) for e in psl.ensemble.values] != ALL_MEMS:
        raise ValueError('PSL ensemble order differs from ALL_MEMS')

    om = xr.open_dataset(NODE_FILE)
    rows, cols = om.node_row.values, om.node_col.values
    wet = np.where((rows == WET_NODE[0]) & (cols == WET_NODE[1]))[0]
    dry = np.where((rows == DRY_NODE[0]) & (cols == DRY_NODE[1]))[0]

    reg = psl.sel(lat=slice(*MAP['lat']), lon=slice(*MAP['lon'])).load()
    clim_h = reg.sel(year=slice(*HIST)).mean('year')                  # (ensemble, lat, lon)
    clim_f = reg.sel(year=slice(*FUTR)).mean('year')
    dslp = clim_f - clim_h

    # a) forced change and AL centers
    dslp_em = dslp.mean('ensemble')
    ch, cf_ = clim_h.mean('ensemble'), clim_f.mean('ensemble')
    lon_h, lat_h, p_h = al_center(ch)
    lon_f, lat_f, p_f = al_center(cf_)
    print(f'AL center 1981-2000: {lat_h:.1f}N, {lon_h:.1f}E, {p_h:.1f} hPa')
    print(f'AL center 2081-2100: {lat_f:.1f}N, {lon_f:.1f}E, {p_f:.1f} hPa')

    # b) wet minus dry, exact permutation test per cell
    dw = dslp.isel(ensemble=wet).values.reshape(len(wet), -1)
    dd = dslp.isel(ensemble=dry).values.reshape(len(dry), -1)
    diff = (dw.mean(0) - dd.mean(0)).reshape(dslp.shape[1:])
    print('Running exact permutation test at each grid cell...')
    pmap = exact_perm_map(dw, dd).reshape(dslp.shape[1:])
    sig = fdr_mask(pmap)
    print(f'FDR-significant cells (wet - dry): {int(sig.sum())} / {sig.size}')

    # NPI-box summaries for the text
    npi_box = lambda da: area_mean(da.sel(lat=slice(*NPI_BOX['lat']), lon=slice(*NPI_BOX['lon'])))
    dnpi = npi_box(dslp).values
    print(f'dNPI: all {dnpi.mean():+.2f}, wet {dnpi[wet].mean():+.2f}, '
          f'dry {dnpi[dry].mean():+.2f} hPa')
    diff_da = xr.DataArray(diff, dims=('lat', 'lon'), coords={'lat': reg.lat, 'lon': reg.lon})
    print(f'Wet - dry dSLP, NPI-box mean: {float(npi_box(diff_da)):+.2f} hPa; '
          f'min {diff.min():+.2f}, max {diff.max():+.2f} hPa over map domain')

    # group climatologies and AL centers
    groups = {'all': np.arange(clim_h.sizes['ensemble']), 'wet': wet, 'dry': dry}
    clims, centers = {}, {}
    for g, idx in groups.items():
        h = clim_h.isel(ensemble=idx).mean('ensemble')
        f = clim_f.isel(ensemble=idx).mean('ensemble')
        clims[g] = h
        centers[g] = (al_center(h), al_center(f))
        (lo1, la1, p1), (lo2, la2, p2) = centers[g]
        print(f'{g:<4} AL center: {la1:.1f}N {lo1:.1f}E {p1:.1f} hPa -> '
              f'{la2:.1f}N {lo2:.1f}E {p2:.1f} hPa')

    panels = [
        ('a) Wet node (2, 0) $\\Delta$SLP, n=' + str(len(wet)),
         dslp.isel(ensemble=wet).mean('ensemble').values, 'wet'),
        ('b) Dry node (0, 2) $\\Delta$SLP, n=' + str(len(dry)),
         dslp.isel(ensemble=dry).mean('ensemble').values, 'dry'),
        ('c) Ensemble mean $\\Delta$SLP, n=50', dslp_em.values, 'all'),
        ('d) Wet minus dry $\\Delta$SLP', diff, None),
    ]

    # ── figure ─────────────────────────────────────────────────────────────────
    pc = ccrs.PlateCarree()
    proj = ccrs.PlateCarree(central_longitude=190)
    fig, axes = plt.subplots(2, 2, figsize=(13, 6.4), subplot_kw={'projection': proj})
    LON, LAT = np.meshgrid(reg.lon.values, reg.lat.values)
    levels = np.linspace(-6, 6, 13)
    for ax, (title, field, g) in zip(axes.ravel(), panels):
        ax.set_extent([MAP['lon'][0], MAP['lon'][1], MAP['lat'][0], MAP['lat'][1]], crs=pc)
        cf = ax.contourf(LON, LAT, field, levels=levels, cmap='RdBu_r', extend='both',
                         transform=pc)
        ax.coastlines(lw=0.5)
        gl = ax.gridlines(crs=pc, draw_labels=True, lw=0.3, color='gray', alpha=0.4, ls='--')
        gl.top_labels = gl.right_labels = False
        gl.xlocator = mticker.FixedLocator([120, 150, 180, -150, -120])
        gl.ylocator = mticker.FixedLocator([30, 40, 50, 60, 70])
        gl.xlabel_style = gl.ylabel_style = {'size': 7, 'color': 'gray'}
        if g is not None:
            cs = ax.contour(LON, LAT, clims[g].values, levels=np.arange(996, 1032, 4),
                            colors='k', linewidths=0.4, transform=pc)
            ax.clabel(cs, levels=cs.levels[::2], fontsize=6, fmt='%d')
            (lo1, la1, _), (lo2, la2, _) = centers[g]
            ax.plot(lo1, la1, 'kx', ms=5, mew=2, transform=pc, zorder=7)
            ax.plot(lo2, la2, 'ko', ms=4, mfc='none', mew=1.8, transform=pc, zorder=7)
        else:
            ax.scatter(LON[sig][::2], LAT[sig][::2], s=0.5, c='k', transform=pc, zorder=5)
            add_box(ax, SOM_BOX, ec='k', lw=0.8)
        ax.set_title(title, loc='left', fontsize=10)

    fig.subplots_adjust(bottom=0.16, hspace=0.25, wspace=0.08)
    cax = fig.add_axes([0.25, 0.07, 0.5, 0.025])
    cb = fig.colorbar(cf, cax=cax, orientation='horizontal')
    cb.set_label('$\\Delta$SLP (hPa)', fontsize=9)
    cb.ax.tick_params(labelsize=8)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker='x', color='k', ls='none', ms=5, mew=2,
                      label=f'AL center {HIST[0]}-{HIST[1]}'),
               Line2D([], [], marker='o', color='k', mfc='none', ls='none', ms=4, mew=1.8,
                      label=f'AL center {FUTR[0]}-{FUTR[1]}')]
    fig.canvas.draw()                                    # finalize map positions first
    x_right = axes[1, 1].get_position().x1               # right edge of panel (d)
    fig.legend(handles=handles, loc='lower right', bbox_to_anchor=(x_right, 0.04),
               fontsize=8, frameon=False, borderaxespad=0)

    os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
    fig.savefig(OUT_FIG, dpi=250, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {OUT_FIG}')


if __name__ == '__main__':
    main()
