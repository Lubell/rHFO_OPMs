"""Figures 4 and 5: ITPC per sensor, grand average (A) above group statistic (B).

  Figure 4  A  grand-average ITPC, 110-145 Hz     B  group statistic, 110-145 Hz
  Figure 5  A  grand-average ITPC, 110-300 Hz     B  group statistic, 110-170 Hz

A: ITPC averaged over participants with the Fisher transform, tanh(mean(arctanh(ITPC))),
   then z-scored to -50-0 ms, as the Methods state (and as for the MI grand average in
   matlab/mi_itc_over_time.m). The published Figures 4A and 5A used the plain mean;
   --plain-mean reproduces them.
B: Mann-Whitney U of the group test in itc_stats.py minus its -50-0 ms mean; points that are
   not significant (FDR .05) are faded towards white. The statistics are not changed here.
OPMs share one colour scale per panel set, the two ERG electrodes another (the box).

Usage (from python/): python fig_itpc_panels.py [--out results] [--plain-mean]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

import config as cfg
from itc_stats import ALPHA, BASELINE, T_TEST_END, group_test, load_itc
from loading import read_tfr
from plotting import FRAME_COLORS

CMAP = plt.get_cmap("RdBu_r")
FADE = 0.35                     # weight of the colour where not significant (rest is white)
FADED = ListedColormap(1 - FADE * (1 - CMAP(np.linspace(0, 1, 256))[:, :3]))
VMAX = {"z": (15, 30), "u": (1500, 2000)}            # (OPM, ERG) colour limits, as before
CBAR_LABEL = {"z": "ITPC, z", "u": "U \N{MINUS SIGN} baseline mean"}
ERG_TITLES = {cfg.ERG_UPPER: "EOG (above eye)", cfg.ERG_UNDER: "ERG"}
N_YTICKS = 6

# layout, in inches; every panel set is WIDTH x SET_H
WIDTH, SET_H = 15.0, 10.6
LEFT, TOP, BOTTOM = 1.35, 0.65, 0.95                 # margins of a set
PANEL_W, PANEL_H = 1.85, 1.75
GAP_X, GAP_Y = 0.72, 0.62
ERG_GAP = 1.25                                       # extra room right of column 1: the ERG colorbar


def itc_mean(itc, fisher=True):
    """Mean over participants (axis 0): Fisher, tanh(mean(arctanh(ITPC))), or plain."""
    return np.tanh(np.mean(np.arctanh(itc), axis=0)) if fisher else np.mean(itc, axis=0)


def grand_average(names, fisher=True):
    tfrs = [read_tfr(cfg.fname(pid, "itc", **names)) for pid in cfg.INCLUDED]
    ga = mne.time_frequency.AverageTFRArray(info=tfrs[0].info, data=itc_mean(np.stack([t.data for t in tfrs]), fisher),
                                            times=tfrs[0].times, freqs=tfrs[0].freqs, nave=len(tfrs))
    ga.apply_baseline(BASELINE, mode="zscore").crop(BASELINE[0], T_TEST_END)
    return ga.times, ga.freqs, ga.data, None


def group_statistic(names):
    template, itc = load_itc(names)
    test, stat, p_fdr = group_test(itc, template.times)
    times = template.times[test]
    base = times <= BASELINE[1] + 1e-9
    return times, template.freqs, stat - stat[..., base].mean(-1, keepdims=True), p_fdr < ALPHA


def edges(x):
    d = np.diff(x) / 2
    return np.r_[x[0] - d[0], x[:-1] + d, x[-1] + d[-1]]


def draw_set(fig, y0, letter, kind, times, freqs, data, sig):
    """One 16-sensor panel set; y0 is its lower edge (inches)."""
    fig_w, fig_h = fig.get_size_inches()

    def rect(x, y, w, h):
        return [x / fig_w, (y0 + y) / fig_h, w / fig_w, h / fig_h]

    def panel_xy(ch):
        row, col = divmod(cfg.GRID_POS[ch] - 1, 5)
        x = LEFT + col * (PANEL_W + GAP_X) + (ERG_GAP if col else 0)
        return x, SET_H - TOP - PANEL_H - row * (PANEL_H + GAP_Y)

    t_edges, f_edges = edges(times * 1e3), np.exp(edges(np.log(freqs)))
    yticks = freqs[np.unique(np.linspace(0, len(freqs) - 1, N_YTICKS).round().astype(int))]
    mappable = {}
    for ch in range(16):
        is_erg = ch >= cfg.N_OPM
        norm = Normalize(-VMAX[kind][is_erg], VMAX[kind][is_erg])
        ax = fig.add_axes(rect(*panel_xy(ch), PANEL_W, PANEL_H))
        shown = data[ch]
        if sig is not None:
            ax.pcolormesh(t_edges, f_edges, shown, cmap=FADED, norm=norm, rasterized=True)
            shown = np.ma.masked_where(~sig[ch], shown)
        ax.pcolormesh(t_edges, f_edges, shown, cmap=CMAP, norm=norm, rasterized=True)
        mappable[is_erg] = plt.cm.ScalarMappable(norm=norm, cmap=CMAP)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator(yticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_yticklabels([f"{f:.1f}" for f in yticks])
        ax.set_ylim(f_edges[0], f_edges[-1])
        ax.set_xlim(BASELINE[0] * 1e3, T_TEST_END * 1e3)
        ax.set_xticks([-50, 0, 50, 100])
        ax.set_xticks([-25, 25, 75], minor=True)
        ax.tick_params(labelsize=10)
        ax.set_title(ERG_TITLES.get(ch, f"OPM {cfg.SENSOR_LABELS[ch]}"), fontsize=12, pad=4)
        if is_erg:
            for spine in ax.spines.values():
                spine.set(color=FRAME_COLORS[ch], linewidth=3, zorder=10)

    def colorbar(is_erg, x, y, h):
        cb = fig.colorbar(mappable[is_erg], cax=fig.add_axes(rect(x, y, 0.16, h)), extend="both")
        v = VMAX[kind][is_erg]
        cb.set_ticks([-v, -v / 2, 0, v / 2, v])
        cb.ax.tick_params(labelsize=10)
        cb.set_label(CBAR_LABEL[kind], fontsize=12, labelpad=2)

    # ERG box: both panels with tick labels and titles, and their colorbar
    x_erg, y_under = panel_xy(cfg.ERG_UNDER)
    y_top = panel_xy(cfg.ERG_UPPER)[1] + PANEL_H
    colorbar(True, x_erg + PANEL_W + 0.16, y_under + 0.25, y_top - y_under - 0.5)
    bx, by = x_erg - 0.62, y_under - 0.32
    x, y, w, h = rect(bx, by, PANEL_W + 0.62 + 1.12, y_top + 0.29 - by)
    fig.add_artist(Rectangle((x, y), w, h, transform=fig.transFigure, fill=False, edgecolor="k", linewidth=1.5))
    # shared OPM colorbar, next to OPM 14
    x14, y14 = panel_xy(cfg.SENSOR_LABELS.index(14))
    colorbar(False, x14 + PANEL_W + 0.35, y14, PANEL_H)

    grid_mid_x = (LEFT + fig_w - 0.2) / 2
    grid_mid_y = (y_under + SET_H - TOP) / 2
    fig.text(grid_mid_x / fig_w, (y0 + 0.3) / fig_h, "Time (ms)", fontsize=16, ha="center", va="center")
    fig.text(0.3 / fig_w, (y0 + grid_mid_y) / fig_h, "Frequency (Hz)", fontsize=16, rotation=90,
             ha="center", va="center")
    fig.text(0.15 / fig_w, (y0 + SET_H - 0.1) / fig_h, letter, fontsize=26, fontweight="bold", va="top", ha="left")


def figure(set_a, set_b, path):
    fig = plt.figure(figsize=(WIDTH, 2 * SET_H))
    draw_set(fig, SET_H, "A", "z", *set_a)
    draw_set(fig, 0, "B", "u", *set_b)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=300)
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--plain-mean", action="store_true", help="plain mean of ITPC (the published Figures 4A, 5A)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    fisher = not args.plain_mean

    low = dict(lo="110", hi="145", tag="9cycles")
    figure(grand_average(low, fisher), group_statistic(low), out / "Fig4_ITPC_110-145Hz")
    figure(grand_average(dict(lo="110", hi="300", tag="15cycles6"), fisher),
           group_statistic(dict(lo="110", hi="170", tag="10_perBand")), out / "Fig5_ITPC_above145Hz")
