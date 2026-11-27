'''
dpdf_lines_v2.py
----------------
Supplementary omega500 figure, wet vs dry node, one row per region:
  a) dPDF (2081-2100 minus 1981-2000)
  b) dynamic term by bin (P_w,hist * dPDF), the integrand of the first term in Eq. 1

Lines = node mean (markers at bin centers), shading = +/-1 sd across node members,
dashed black = all-member mean. Stars = wet vs dry significant after
Benjamini-Hochberg FDR (alpha=0.05).

Reads omega500_pdf_by_node_<region>.nc (from omega500_pdf_by_node.py).
'''

import os
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Configuration ──────────────────────────────────────────────────────────────

R2_DIR = '/glade/u/home/avclarke/precip_decomp_grl/output/'   # July-pipeline node file
XLIM = (-700, 1000)   # bins span -675..1475 hPa/day; beyond ~1000 values are ~0. Use (-700, 1500) for all bins
REGIONS = [('som', 'Western North America')]
# REGIONS = [('wna', 'Western North America'), ('california', 'California')]
OUT_FIG = os.path.join(R2_DIR, 'figs', 'dpdf_lines_som.png')

BIN_WIDTH = 50.0
ALPHA_FDR = 0.05
OMEGA_UNITS = 'hPa day$^{-1}$'

WET_NODE = (2, 0)
DRY_NODE = (0, 2)
WET_COLOR = '#01665E'   # dark teal (matches ToE figures and Fig. 4)
DRY_COLOR = '#8C510A'   # brown

# ── Helpers ────────────────────────────────────────────────────────────────────

def fdr_bh(p, alpha=ALPHA_FDR):
    p = np.asarray(p)
    m = len(p)
    order = np.argsort(p)
    below = p[order] <= alpha * np.arange(1, m + 1) / m
    mask = np.zeros(m, dtype=bool)
    if below.any():
        mask[order[:np.max(np.where(below)[0]) + 1]] = True
    return mask


def node_lines(ax, var, bins, wet, dry, floor=None):
    '''Node means with +/-1 sd shading, plus all-member mean. floor: clip for log axes.'''
    for idx, col, lab in [(dry, DRY_COLOR, f'Dry node {DRY_NODE} (n={len(dry)})'),
                          (wet, WET_COLOR, f'Wet node {WET_NODE} (n={len(wet)})')]:
        sub = var.isel(ensemble=idx)
        mu, sd = sub.mean('ensemble').values, sub.std('ensemble', ddof=1).values
        lo, hi = mu - sd, mu + sd
        if floor is not None:
            lo = np.maximum(lo, floor)
        ax.fill_between(bins, lo, hi, color=col, alpha=0.2, lw=0)
        ax.plot(bins, mu, color=col, lw=1.8, marker='o', ms=3.5, label=lab)
    ax.plot(bins, var.mean('ensemble'), 'k--', lw=1, marker='o', ms=2,
            label='All members (n=50)')
    ax.axvline(0, color='k', lw=0.5, ls=':')
    ax.set_xlim(*XLIM)


def add_stars(ax, bins, sig):
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.08 * (hi - lo))
    ax.plot(bins[sig], np.full(sig.sum(), hi + 0.03 * (hi - lo)), 'k*', ms=3,
            label='Wet vs dry, FDR-significant')

# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    fig, axes = plt.subplots(len(REGIONS), 2, figsize=(11, 3.8 * len(REGIONS)),
                             sharex=True, squeeze=False)
    letters = 'abcdefgh'
    k = 0
    for row, (reg, reg_name) in enumerate(REGIONS):
        om = xr.open_dataset(os.path.join(R2_DIR, f'omega500_pdf_by_node_{reg}.nc'))
        rows, cols = om.node_row.values, om.node_col.values
        wet = np.where((rows == WET_NODE[0]) & (cols == WET_NODE[1]))[0]
        dry = np.where((rows == DRY_NODE[0]) & (cols == DRY_NODE[1]))[0]
        bins = om.bins.values
        sig_pdf = fdr_bh(om.p_dpdf_wet_dry.values)
        sig_dyn = fdr_bh(om.p_dyn_wet_dry.values)
        print(f'{reg}: FDR bins dPDF={bins[sig_pdf]}, dyn={bins[sig_dyn]}')
        dyn = om.dyn_by_bin.values                                    # (member, bin)
        tail = bins > 600
        for lab, idx in [('all', slice(None)), ('wet', wet), ('dry', dry)]:
            tot, ext = dyn[idx].sum(1).mean(), dyn[idx][:, tail].sum(1).mean()
            print(f'  {lab:<4} dP_dynamic total {tot:+.3f} mm/day, from omega>600 bins {ext:+.3f}')

        # a) dPDF
        ax = axes[row, 0]
        node_lines(ax, om.dpdf, bins, wet, dry)
        ax.axhline(0, color='k', lw=0.5)
        add_stars(ax, bins, sig_pdf)
        ax.set_ylabel('$\\Delta$PDF (fraction of days)', fontsize=9)
        ax.set_title(f'{letters[k]}) $\\Delta$PDF', loc='left', fontsize=10)

        # b) dynamic term by bin
        ax = axes[row, 1]
        node_lines(ax, om.dyn_by_bin, bins, wet, dry)
        ax.axhline(0, color='k', lw=0.5)
        add_stars(ax, bins, sig_dyn)
        ax.set_ylabel('$\\Delta P_{\\mathrm{dynamic}}$ by $\\omega_{500}$ bin\n(mm day$^{-1}$)', fontsize=9)
        ax.set_title(f'{letters[k + 1]}) Contribution to $\\Delta P_{{\\mathrm{{dynamic}}}}$ by '
                     f'$\\omega_{{500}}$ bin', loc='left', fontsize=10)
        k += 2

    for ax in axes[-1]:
        ax.set_xlabel(f'$\\omega_{{500}}$ ({OMEGA_UNITS}; positive = ascent)')
    axes[0, 0].legend(fontsize=7, frameon=False, loc='lower right')

    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)
    print(f'Saved: {OUT_FIG}')


if __name__ == '__main__':
    main()
