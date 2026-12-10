"""Figure 2 with the standard deviation across trials shaded (Paper III revision, reviewer ID 23).

For the co-author only, not for the paper. Two variants:
  a  the revised Figure 2 (fig2_evoked_low_revised.py) with each participant's SD
     across trials shaded around their evoked trace in panels A and B
     (panels C-F unchanged)
  b  small multiples: one panel per participant, under-eye ERG and OPM 13, each with
     its SD across trials shaded

Single trials: as for Figure 2, merged_epochs() with the 0.5-45 Hz band, then the
Figure 2 baseline (-100 to 0 ms). SD across trials uses ddof = 1. The trial means are
checked against the stored evoked files (they must agree up to the baseline).
The mean and SD time courses are cached (--cache, default <out>/fig2_sd_courses.npz).

Usage (from python/): python fig2_sd_shading.py [--out results] [--cache file.npz] [--recompute]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np

import config as cfg
import fig2_evoked_low_revised as f2
import topography as topo
from loading import merged_epochs, read_evoked

CHANNELS = {"erg": cfg.ERG_UNDER, "opm": cfg.BEST_OPM}
SCALE = {"erg": 1e6, "opm": 1e12}


def courses(cache, recompute=False):
    if cache.exists() and not recompute:
        z = np.load(cache)
        return z["times"], {k: z[k] for k in z.files if k != "times"}
    res, times = {}, None
    for pid in cfg.INCLUDED:
        ep = merged_epochs(pid, *cfg.LOW_BAND, baseline=f2.BASELINE)
        x = ep.get_data(picks=list(CHANNELS.values()))            # trials x 2 x time, V / T
        ev = read_evoked(cfg.fname(pid, "low_evoked")).apply_baseline(f2.BASELINE)
        dev = np.abs(x.mean(0) - ev.data[list(CHANNELS.values())]).max(axis=1)
        print(f"{pid}: {len(ep)} trials; max |trial mean - stored evoked|: ERG {dev[0]*1e6:.2g} uV, "
              f"OPM 13 {dev[1]*1e12:.2g} pT")
        for k, (name, ch) in enumerate(CHANNELS.items()):
            res[f"{pid}_{name}_mean"] = x[:, k].mean(0) * SCALE[name]
            res[f"{pid}_{name}_sd"] = x[:, k].std(0, ddof=1) * SCALE[name]
            res[f"{pid}_n"] = np.array(len(ep))
        times = ep.times
    np.savez(cache, times=times, **res)
    return times, res


def variant_a(times, c, out):
    evokeds = {pid: read_evoked(cfg.fname(pid, "low_evoked")).apply_baseline(f2.BASELINE) for pid in cfg.INCLUDED}
    ga = mne.grand_average(list(evokeds.values()))
    erg = [c[f"{p}_erg_mean"] for p in cfg.INCLUDED]
    opm = [c[f"{p}_opm_mean"] for p in cfg.INCLUDED]
    erg_sd = [c[f"{p}_erg_sd"] for p in cfg.INCLUDED]
    opm_sd = [c[f"{p}_opm_sd"] for p in cfg.INCLUDED]
    ga_erg, ga_opm = ga.data[cfg.ERG_UNDER] * 1e6, ga.data[cfg.BEST_OPM] * 1e12
    n = len(cfg.INCLUDED)

    fig = plt.figure(figsize=(f2.FIG_W, 7.4))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.25], hspace=0.38, left=0.085, right=0.985, top=0.95, bottom=0.03)
    tr = gs[0:2].subgridspec(2, 2, hspace=0.38, wspace=0.32)
    axes = np.array([[fig.add_subplot(tr[i, j]) for j in range(2)] for i in range(2)])
    f2.draw(axes[0, 0], times, erg, None, f2.ERG_COLOR, "Amplitude (µV)", "A",
            f"Under-eye ERG ± SD across trials (N = {n})", sd=erg_sd)
    f2.draw(axes[0, 1], times, opm, None, f2.OPM_COLOR, "Field strength (pT)", "B",
            f"OPM 13 ± SD across trials (N = {n})", inset=True, sd=opm_sd)
    f2.draw(axes[1, 0], times, [], ga_erg, f2.ERG_COLOR, "Amplitude (µV)", "C", "Under-eye ERG, grand average")
    f2.draw(axes[1, 1], times, [], ga_opm, f2.OPM_COLOR, "Field strength (pT)", "D", "OPM 13, grand average", inset=True)
    for ax in axes.flat:
        ax.set_xlabel("Time (ms)", labelpad=1)
    f2.topo_panels(fig, gs[2], topo.group_values(topo.participant_values()))
    fig.suptitle("Draft for review, not for the paper: shading = ±1 SD across trials", fontsize=f2.FS, x=0.5, y=0.995)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"ID23_Fig2_SD_shading_a_overlaid.{ext}", dpi=600 if ext == "png" else None)


def variant_b(times, c, out):
    pids = cfg.INCLUDED
    fig = plt.figure(figsize=(f2.FIG_W, 7.6))
    outer = fig.add_gridspec(1, 2, wspace=0.22, left=0.075, right=0.99, top=0.9, bottom=0.06)
    m = f2.in_window(times, f2.XLIM)
    t = times[m] * 1e3
    for col, (name, color, unit, title) in enumerate((("erg", f2.ERG_COLOR, "µV", "Under-eye ERG"),
                                                      ("opm", f2.OPM_COLOR, "pT", "OPM 13"))):
        g = outer[col].subgridspec(3, 3, hspace=0.55, wspace=0.42)
        for k, pid in enumerate(pids):
            ax = fig.add_subplot(g[k // 3, k % 3])
            mu, sd = c[f"{pid}_{name}_mean"][m], c[f"{pid}_{name}_sd"][m]
            ax.fill_between(t, mu - sd, mu + sd, color=color, alpha=0.25, linewidth=0)
            ax.plot(t, mu, color=color, linewidth=f2.LW_GA)
            ax.axvline(0, color=f2.INK, linestyle="--", linewidth=0.5)
            ax.axhline(0, color=f2.INK, linestyle="--", linewidth=0.5)
            ax.set_xlim(f2.XLIM[0] * 1e3, f2.XLIM[1] * 1e3)
            ax.set_xticks([-100, 0, 100])
            ax.set_title(f"{pid} (n = {int(c[f'{pid}_n'])})", fontsize=f2.FS, pad=2)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if k % 3 == 0:
                ax.set_ylabel(unit, labelpad=1)
            if k // 3 == 2:
                ax.set_xlabel("Time (ms)", labelpad=1)
        fig.text(0.075 + col * 0.49, 0.95, f"{'AB'[col]}  {title}, mean ± SD across trials",
                 fontsize=f2.FS + 1, ha="left")
    fig.suptitle("Draft for review, not for the paper. Each panel has its own y-axis.", fontsize=f2.FS, y=0.995)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"ID23_Fig2_SD_shading_b_per_participant.{ext}", dpi=600 if ext == "png" else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", default=None, help="cache file (default: <out>/fig2_sd_courses.npz)")
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    times, c = courses(Path(args.cache) if args.cache else out / "fig2_sd_courses.npz", args.recompute)
    variant_a(times, c, out)
    variant_b(times, c, out)
