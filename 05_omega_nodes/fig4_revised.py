'''
fig4_revised.py
---------------
Revised Figure 4: Aleutian Low evolution + link to omega500 strong-ascent changes.

  a) DJF AL index 1951-2100, 10-yr running mean (ensemble, dry node, wet node)
  b) Mean AL index by period (1981-2000, 2081-2100, delta)          [as current 4b]
  c) dAL vs SOM-domain-mean change in the dynamic term, all 50 members (scatter),
     OLS fit, Pearson r with permutation p-value

Strong-ascent frequency (omega >= 200) is printed for the text, SOM domain (24-56N, 130-100W).

Inputs (all in R2_DIR):
  al_index_yearly.nc            (from AL_variability_combined_final-2.ipynb)
  al_index_period_means.nc      (cross-check only)
  omega500_pdf_by_node_som.nc   (from omega500_pdf_by_node.py, REGION = 'som')
  al_ascent_corr_map.nc         (from al_ascent_corr_map.py)

Sign conventions: AL positive = weaker AL; omega positive = ascent.
'''

import os
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from itertools import combinations
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# ── Configuration ──────────────────────────────────────────────────────────────

#R2_DIR = '/glade/u/home/avclarke/EB_paper/R2/'
R2_DIR = '/glade/u/home/avclarke/precip_decomp_grl/output/'
AL_YR_FILE = os.path.join(R2_DIR, 'al_index_yearly.nc')
AL_PM_FILE = os.path.join(R2_DIR, 'al_index_period_means.nc')
OMEGA_FILE = os.path.join(R2_DIR, 'omega500_pdf_by_node_som.nc')   # SOM domain
CORR_FILE = os.path.join(R2_DIR, 'al_ascent_corr_map.nc')           # from al_ascent_corr_map.py
SOM_BOX = {'lat': (24.0, 56.0), 'lon': (230.0, 260.0)}              # 24-56N, 130-100W
MAP_EXTENT = [-160, -98, 20, 60]
ALPHA_FDR = 0.10
OUT_FIG = os.path.join(R2_DIR, 'figs', 'fig4_revised.png')

THR = 200.0
SMOOTH = 10                 # running-mean window (years)
HIST = (1981, 2000)
FUTR = (2081, 2100)
N_PERM = 10000
SEED = 1

WET_NODE = (2, 0)
DRY_NODE = (0, 2)
WET_COLOR = '#01665E'
DRY_COLOR = '#8C510A'
ALL_COLOR = '0.55'
OTHER_COLOR = '0.75'

# ── Helpers ────────────────────────────────────────────────────────────────────

def fmt_p(p):
    return f'p={p:.3f}' if p >= 0.001 else 'p<0.001'


def perm_test(a, b):
    '''Exact two-sided permutation test on the difference of means.
    Enumerates every relabeling of the pooled sample (wet n=6, dry n=8 ->
    C(14,6) = 3003), so the p-value is deterministic (no random seed).'''
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    pooled = np.concatenate([a, b])
    n, na = len(pooled), len(a)
    combos = np.array(list(combinations(range(n), na)))
    sum_a = pooled[combos].sum(axis=1)
    d = sum_a / na - (pooled.sum() - sum_a) / (n - na)
    obs = a.mean() - b.mean()
    return float(np.mean(np.abs(d) >= abs(obs) - 1e-12))


def fdr_mask(p, alpha=None):
    '''Benjamini-Hochberg FDR across all finite grid cells (alpha_FDR = 0.10; Wilks 2016).'''
    alpha = ALPHA_FDR if alpha is None else alpha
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


def perm_corr(x, y, n_perm=N_PERM, seed=SEED):
    rng = np.random.default_rng(seed)
    r_obs = np.corrcoef(x, y)[0, 1]
    null = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for _ in range(n_perm)])
    return r_obs, (np.sum(np.abs(null) >= np.abs(r_obs)) + 1) / (n_perm + 1)


def period_bars(ax, data, groups, ylabel, title):
    '''data: dict period_label -> array (ensemble,). groups: [(label, idx, color)].'''
    offsets = [-0.25, 0.0, 0.25]
    labels = list(data.keys())
    for j, per in enumerate(labels):
        vals = data[per]
        tops = []
        for (lab, idx, col), off in zip(groups, offsets):
            mu, sd = vals[idx].mean(), vals[idx].std(ddof=1)
            ax.bar(j + off, mu, width=0.25, color=col, yerr=sd, capsize=3,
                   error_kw={'lw': 0.8}, label=lab if j == 0 else None)
            tops.append(max(mu + sd, mu - sd, 0))
        p = perm_test(vals[groups[2][1]], vals[groups[1][1]])   # wet vs dry
        print(f'  {title:<28} {per.replace(chr(10), ""):<12} wet vs dry p = {p:.4f}')
        ax.annotate(fmt_p(p) + ('*' if p < 0.05 else ''), xy=(j, max(tops)),
                    xytext=(0, 4), textcoords='offset points', ha='center', va='bottom',
                    fontsize=8, color='tab:red' if p < 0.05 else 'k')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, loc='left', fontsize=10)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.15 * (hi - lo))   # room for p-value labels inside axes

# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    al = xr.open_dataset(AL_YR_FILE).al_index          # (ensemble, year)
    al_pm = xr.open_dataset(AL_PM_FILE)
    om = xr.open_dataset(OMEGA_FILE)

    rows, cols = om.node_row.values, om.node_col.values
    wet = np.where((rows == WET_NODE[0]) & (cols == WET_NODE[1]))[0]
    dry = np.where((rows == DRY_NODE[0]) & (cols == DRY_NODE[1]))[0]
    n = al.sizes['ensemble']
    allm = np.arange(n)
    groups = [('All members (n=50)', allm, ALL_COLOR),
              (f'Dry node {DRY_NODE} (n={len(dry)})', dry, DRY_COLOR),
              (f'Wet node {WET_NODE} (n={len(wet)})', wet, WET_COLOR)]

    # period means of AL from yearly file + cross-check
    al_h = al.sel(year=slice(*HIST)).mean('year').values
    al_f = al.sel(year=slice(*FUTR)).mean('year').values
    print(f'AL period-mean check (should be ~0): '
          f'{np.abs(al_h - al_pm.al_hist.values).max():.2e}, '
          f'{np.abs(al_f - al_pm.al_futr.values).max():.2e}')
    dal = al_f - al_h

    # strong-ascent frequency at THR, % of days
    k = int(np.argmin(np.abs(om.threshold.values - THR)))
    fh = 100 * om.freq_hist.values[:, k]
    ff = 100 * om.freq_futr.values[:, k]
    base = fh.mean()                                    # 1981-2000 all-member mean
    print(f'Strong-ascent (omega >= {THR:g}) 1981-2000 all-member mean: {base:.2f}% of days')

    # running means
    from scipy.ndimage import uniform_filter1d
    def roll(da):
        return xr.DataArray(uniform_filter1d(da.values, size=SMOOTH, mode='reflect'),
                            coords=da.coords, dims=da.dims)
    ens_s = roll(al.mean('ensemble'))
    dry_s = roll(al.isel(ensemble=dry).mean('ensemble'))
    wet_s = roll(al.isel(ensemble=wet).mean('ensemble'))
    print('Compare with notebook wet_smooth[:12]:')
    print('  ', np.round(wet_s.values[:12], 4))

    # ── Figure ─────────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(9.5, 8.5))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[0.8, 1.0], width_ratios=[1, 1],
                  hspace=0.4, wspace=0.4)

    # a) time series
    ax = fig.add_subplot(gs[0, :])
    yrs = al.year.values
    for per in (HIST, FUTR):
        ax.axvspan(per[0], per[1], color='0.9', zorder=0)
        ax.text(np.mean(per), 0.97, f'{per[0]}-{per[1]}', transform=ax.get_xaxis_transform(),
                ha='center', va='top', fontsize=8, color='0.4')
    ax.plot(yrs, ens_s, 'k--', lw=1.5, label='Ensemble mean (10-yr smooth)')
    ax.plot(yrs, dry_s, color=DRY_COLOR, lw=2, label=groups[1][0])
    ax.plot(yrs, wet_s, color=WET_COLOR, lw=2, label=groups[2][0])
    ax.axhline(0, color='k', lw=0.5, ls=':')
    ax.set_xlim(yrs[0], yrs[-1])
    ax.set_xlabel('Year')
    ax.set_ylabel('AL index\n($\\sigma$; + = weaker AL)')
    ax.set_title('a)', loc='left')
    ax.legend(fontsize=8, frameon=False, ncol=3, loc='lower right',
              bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2)

    # b) AL by period
    ax = fig.add_subplot(gs[1, 0])
    period_bars(ax, {'1981-\n2000': al_h, '2081-\n2100': al_f, '$\\Delta$': dal},
                groups, 'Mean AL index\n($\\sigma$; + = weaker AL)', 'b) Aleutian Low')
    bar_handles, bar_labels = ax.get_legend_handles_labels()   # legend drawn under panel d

    # strong-ascent frequency: printed for the text (not plotted)
    print(f'Strong-ascent (omega >= {THR:g}) change, % of days (relative change):')
    for lab, idx, _ in groups:
        d, h = (ff - fh)[idx].mean(), fh[idx].mean()
        print(f'  {lab:<24} {d:+.2f} pp ({100 * d / h:+.0f}%)')
    for name, v in [('1981-2000', fh), ('2081-2100', ff), ('delta', ff - fh)]:
        print(f'  wet vs dry p ({name}) = {perm_test(v[wet], v[dry]):.4f}')

    # c) scatter: dAL vs domain-mean change in the dynamic term, all 50 members
    dyn_box = om.dyn_by_bin.sum('bins').values           # SOM-domain mean, mm/day
    r_box, p_box = perm_corr(dal, dyn_box)
    print(f'SOM-domain mean: r(dAL, d dynamic term) = {r_box:+.2f}, {fmt_p(p_box)}')

    ax = fig.add_subplot(gs[1, 1])
    others = np.setdiff1d(allm, np.concatenate([wet, dry]))
    ax.scatter(dal[others], dyn_box[others], s=22, color=OTHER_COLOR, zorder=3)
    ax.scatter(dal[dry], dyn_box[dry], s=30, color=DRY_COLOR, zorder=4)
    ax.scatter(dal[wet], dyn_box[wet], s=30, color=WET_COLOR, zorder=4)
    m, b = np.polyfit(dal, dyn_box, 1)
    xx = np.linspace(dal.min(), dal.max(), 50)
    ax.plot(xx, m * xx + b, 'k-', lw=1, zorder=2)
    ax.axhline(0, color='k', lw=0.5)
    ax.axvline(0, color='k', lw=0.5)
    ax.text(0.04, 0.05, f'r={r_box:+.2f}, {fmt_p(p_box)}', transform=ax.transAxes,
            fontsize=9, bbox=dict(fc='white', ec='none', pad=1.5, alpha=0.9))
    ax.set_xlabel('$\\Delta$ AL index ($\\sigma$; + = weaker AL)', fontsize=9)
    #ax.set_ylabel('Dynamic term (mm day$^{-1}$)', fontsize=9)
    ax.set_ylabel('$\\Delta P_{\\mathrm{dynamic}}$ (mm day$^{-1}$)', fontsize=9)
    ax.set_title('c) AL vs. dynamic term', loc='left', fontsize=10)

    # shared legend for (b)-(d), under panel (d)
    from matplotlib.lines import Line2D
    handles = list(bar_handles) + [Line2D([], [], marker='o', ls='none', color=OTHER_COLOR,
                                          ms=5, label='Other members')]
    labels = list(bar_labels) + ['Other members']
    fig.canvas.draw()
    pos = ax.get_position()
    fig.legend(handles, labels, loc='upper center', fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, pos.y0 - 0.07), ncol=4)

    os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
    fig.savefig(OUT_FIG, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {OUT_FIG}')


if __name__ == '__main__':
    main()
