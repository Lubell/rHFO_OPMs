"""Figure 2 (revised): low-frequency (0.5-45 Hz) flash-evoked responses, N = 9.

Replaces fig_evoked_low.py for the Paper III revision. Differences from the
published figure:
  - only the 9 included participants (PO12 is no longer in panels A and B)
  - the same sensor, OPM 13 (channel index 12), in every OPM panel
    (the published panel C plotted channel index 13, which is OPM 12)
  - 2 x 2 layout of traces without a second y-axis: ERG on the left, OPM 13 on the
    right, individual participants on top, grand average below
  - the grand-average baseline (-100 to 0 ms) is applied to every trace panel
  - (part 2 revision, reviewer ID 9) traces shown from -100 to 150 ms, each y-axis
    scaled to the data inside that window; a-wave inset (0-30 ms) in panels B and D,
    placed over the flat baseline; drawn at the printed width (180 mm) with all text
    at least 7 pt, grand averages 1 pt and single participants 0.75 pt
  - (part 2 revision, reviewer IDs 25, 39) panels E and F: group a-wave (15-21 ms)
    and b-wave (70-90 ms) mean signed amplitude at the array positions (topography.py),
    also written on their own as Fig2EF_aBwave_topographies, with the values in
    fig2EF_topography_values.csv

It also prints, and writes to fig2_values.csv, the numbers the Results text needs:
  - a- and b-wave peak latency and amplitude of the grand averages
  - every OPM ranked by grand-average b-wave amplitude (checks "largest response")
  - the OPM with the largest b-wave in each participant (checks the published
    statement that each participant's best sensor was used)

Peak definitions: the a-wave is the minimum (most negative sample) 10-30 ms;
the b-wave is the sample with the largest absolute amplitude 40-120 ms, reported
with its sign (OPM b-waves can be negative).

Usage (from python/): python fig2_evoked_low_revised.py [--channel 12] [--out results]
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np

import config as cfg
import topography as topo
from loading import read_evoked

ERG_COLOR = "#eb6834"
OPM_COLOR = "#2a78d6"
INK = "#52514e"
BASELINE = (-0.1, 0.0)
A_WIN = (0.010, 0.030)
B_WIN = (0.040, 0.120)
INSET = (0.0, 0.030)
INSET_BOX = [0.19, 0.52, 0.205, 0.32]      # axes fraction: x0, y0, width, height (over the flat baseline)
XLIM = (-0.1, 0.15)
FIG_W = 7.09                            # inches: 180 mm, the printed width; all sizes below are final
FS = 7                                  # pt, smallest text
LW_GA, LW_IND = 1.0, 0.75               # pt

plt.rcParams.update({"font.size": FS, "axes.titlesize": FS + 1, "axes.labelsize": FS,
                     "xtick.labelsize": FS, "ytick.labelsize": FS, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "pdf.fonttype": 42, "ps.fonttype": 42})


def in_window(times, win):
    """Samples within win (inclusive). MNE stores times in single precision
    (10 ms is 9.9999998 ms), so compare whole milliseconds."""
    t = np.round(times * 1e3)
    return (t >= round(win[0] * 1e3)) & (t <= round(win[1] * 1e3))


def peak(times, x, win):
    """Largest absolute amplitude in the window (b-wave)."""
    m = in_window(times, win)
    i = np.flatnonzero(m)[np.argmax(np.abs(x[m]))]
    return times[i], x[i]


def trough(times, x, win):
    """Most negative sample in the window (a-wave)."""
    m = in_window(times, win)
    i = np.flatnonzero(m)[np.argmin(x[m])]
    return times[i], x[i]


def fit_ylim(ax, times, curves, inset=False, box=INSET_BOX, pad=0.06):
    """y-limits from the data inside the shown window only (Task 8: the late negative
    deflection after 150 ms no longer sets the scale). With an inset, raise the upper
    limit until the data under the inset, and the zero line, stay below it."""
    m = in_window(times, XLIM)
    data = np.concatenate([c[m] for c in curves])
    lo, hi = data.min(), data.max()
    lo, hi = lo - pad * (hi - lo), hi + pad * (hi - lo)
    if inset:
        t0 = XLIM[0] + box[0] * (XLIM[1] - XLIM[0]) - 0.01
        t1 = XLIM[0] + (box[0] + box[2]) * (XLIM[1] - XLIM[0]) + 0.01
        under = max(0.0, max(c[(times >= t0) & (times <= t1)].max() for c in curves))
        room = box[1] - 0.15                       # inset x tick labels and "ms" sit below the box
        hi = max(hi, lo + (under - lo) / room)
    ax.set_ylim(lo, hi)


def draw(ax, times, traces, ga, color, ylabel, letter, title, inset=False, sd=None):
    """Traces in the -100 to 150 ms window. sd: optional list of SD-across-trials curves,
    one per trace, drawn as shading (for the SD variant of the figure, Task 14)."""
    m = in_window(times, (XLIM[0] - 0.005, XLIM[1] + 0.005))
    t = times[m] * 1e3
    for k, tr in enumerate(traces):
        if sd is not None:
            ax.fill_between(t, (tr - sd[k])[m], (tr + sd[k])[m], color=color, alpha=0.08, linewidth=0)
        ax.plot(t, tr[m], color=color, linewidth=LW_IND, alpha=0.55)
    if ga is not None:
        ax.plot(t, ga[m], color=color, linewidth=LW_GA)
    ax.axvline(0, color=INK, linestyle="--", linewidth=0.5)
    ax.axhline(0, color=INK, linestyle="--", linewidth=0.5)
    ax.set_xlim(XLIM[0] * 1e3, XLIM[1] * 1e3)
    ax.set_xticks([-100, -50, 0, 50, 100, 150])
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", pad=3)
    ax.text(-0.16, 1.0, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    curves = list(traces) + ([ga] if ga is not None else [])
    if sd is not None:
        curves += [tr + s for tr, s in zip(traces, sd)] + [tr - s for tr, s in zip(traces, sd)]
    fit_ylim(ax, times, curves, inset=inset)
    if inset:
        mi = in_window(times, INSET)
        ins = ax.inset_axes(INSET_BOX)
        for k, tr in enumerate(traces):
            if sd is not None:
                ins.fill_between(times[mi] * 1e3, (tr - sd[k])[mi], (tr + sd[k])[mi], color=color, alpha=0.08, linewidth=0)
            ins.plot(times[mi] * 1e3, tr[mi], color=color, linewidth=LW_IND, alpha=0.55)
        if ga is not None:
            ins.plot(times[mi] * 1e3, ga[mi], color=color, linewidth=LW_GA)
        ins.axhline(0, color=INK, linestyle="--", linewidth=0.5)
        ins.set_xlim(INSET[0] * 1e3, INSET[1] * 1e3)
        ins.set_xticks([0, 10, 20, 30])
        ins.set_xlabel("ms", labelpad=0)
        ins.set_ylabel("pT", labelpad=1)
        ins.tick_params(labelsize=FS, pad=1, length=2, width=0.5)
        for sp in ins.spines.values():
            sp.set_linewidth(0.5)
        ins.set_title("a-wave", fontsize=FS, pad=2)
        ins.set_zorder(5)


def topo_panels(fig, cell, values, letters=("E", "F")):
    """Figure 2E-F into a gridspec cell: group a-wave and b-wave sensor maps (topography.py)."""
    sub = cell.subgridspec(1, 2, wspace=0.08)
    for k, wave in enumerate(topo.WAVES):
        g = sub[k].subgridspec(3, 1, height_ratios=[1, 0.055, 0.07], hspace=0.05)
        ax = fig.add_subplot(g[0])
        v = values[wave]
        opm_norm = topo.sym_norm(v[:cfg.N_OPM])
        el_norm = topo.sym_norm(v[list(topo.ELECTRODES)])
        topo.draw_map(ax, v, opm_norm, el_norm, fontsize=FS)
        lo, hi = topo.WAVES[wave]
        ax.set_title(f"{wave}, {lo}\N{EN DASH}{hi} ms, group mean (N = {N})", loc="left", x=0.045, fontsize=FS + 1, pad=3)
        ax.text(0.0, 1.0, letters[k], transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")
        bars = g[1].subgridspec(1, 2, wspace=0.35)
        topo.colorbar(fig, fig.add_subplot(bars[0]), opm_norm, "OPMs (pT)", fontsize=FS)
        topo.colorbar(fig, fig.add_subplot(bars[1]), el_norm, "Electrodes (µV)", fontsize=FS)


N = len(cfg.INCLUDED)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", type=int, default=cfg.BEST_OPM, help="OPM channel index (12 = OPM 13)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    ch = args.channel
    opm_name = f"OPM {cfg.SENSOR_LABELS[ch]}"

    evokeds = {pid: read_evoked(cfg.fname(pid, "low_evoked")).apply_baseline(BASELINE)
               for pid in cfg.INCLUDED}
    times = next(iter(evokeds.values())).times
    ga = mne.grand_average(list(evokeds.values()))
    erg = np.array([ev.data[cfg.ERG_UNDER] for ev in evokeds.values()]) * 1e6   # uV
    opm = np.array([ev.data[ch] for ev in evokeds.values()]) * 1e12             # pT
    ga_erg, ga_opm = ga.data[cfg.ERG_UNDER] * 1e6, ga.data[ch] * 1e12

    per_pid = topo.participant_values()
    topo_ga = topo.group_values(per_pid)

    fig = plt.figure(figsize=(FIG_W, 7.4))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.25], hspace=0.38, left=0.085, right=0.985, top=0.965, bottom=0.03)
    tr = gs[0:2].subgridspec(2, 2, hspace=0.38, wspace=0.32)
    axes = np.array([[fig.add_subplot(tr[i, j]) for j in range(2)] for i in range(2)])
    n = len(evokeds)
    draw(axes[0, 0], times, erg, None, ERG_COLOR, "Amplitude (µV)", "A", f"Under-eye ERG, each participant (N = {n})")
    draw(axes[0, 1], times, opm, None, OPM_COLOR, "Field strength (pT)", "B", f"{opm_name}, each participant (N = {n})", inset=True)
    draw(axes[1, 0], times, [], ga_erg, ERG_COLOR, "Amplitude (µV)", "C", "Under-eye ERG, grand average")
    draw(axes[1, 1], times, [], ga_opm, OPM_COLOR, "Field strength (pT)", "D", f"{opm_name}, grand average", inset=True)
    for ax in axes.flat:
        ax.set_xlabel("Time (ms)", labelpad=1)
    topo_panels(fig, gs[2], topo_ga)
    stem = f"Fig2_low_frequency_ERG_aBwave_{opm_name.replace(' ', '')}"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{ext}", dpi=600 if ext == "png" else None)

    # panels E and F on their own
    fig_ef = plt.figure(figsize=(FIG_W, 3.0))
    gs_ef = fig_ef.add_gridspec(1, 1, left=0.03, right=0.97, top=0.92, bottom=0.03)
    topo_panels(fig_ef, gs_ef[0], topo_ga)
    for ext in ("pdf", "png"):
        fig_ef.savefig(out / f"Fig2EF_aBwave_topographies.{ext}", dpi=600 if ext == "png" else None)

    with open(out / "fig2EF_topography_values.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sensor", "channel_index", "unit"] + [f"{wv}_{a}-{b}ms_group_mean" for wv, (a, b) in topo.WAVES.items()]
                   + [f"{wv}_{pid}" for wv in topo.WAVES for pid in per_pid])
        for ch in range(cfg.N_OPM + 2):
            name = f"OPM {cfg.SENSOR_LABELS[ch]}" if ch < cfg.N_OPM else topo.MAP_LABELS[ch].replace("\n", " ")
            unit = "pT" if ch < cfg.N_OPM else "uV"
            w.writerow([name, ch, unit] + [f"{topo_ga[wv][ch]:.6g}" for wv in topo.WAVES]
                       + [f"{per_pid[pid][wv][ch]:.6g}" for wv in topo.WAVES for pid in per_pid])

    # ---------------------------------------------------------------- numbers for the text
    rows = []
    for name, x, unit in (("Under-eye ERG", ga_erg, "uV"), (opm_name, ga_opm, "pT")):
        for wave, find, win in (("a-wave", trough, A_WIN), ("b-wave", peak, B_WIN)):
            t, a = find(times, x, win)
            rows.append(["grand-average peak", name, wave, f"{t*1e3:.0f} ms", f"{a:.3g} {unit}"])
    opm_b = [(c, peak(times, ga.data[c] * 1e12, B_WIN)) for c in range(cfg.N_OPM)]
    for rank, (c, (t, a)) in enumerate(sorted(opm_b, key=lambda r: -abs(r[1][1])), 1):
        rows.append(["GA b-wave rank", f"OPM {cfg.SENSOR_LABELS[c]} (index {c})", rank, f"{t*1e3:.0f} ms", f"{a:.3g} pT"])
    for pid, ev in evokeds.items():
        best = max(range(cfg.N_OPM), key=lambda c: abs(peak(times, ev.data[c], B_WIN)[1]))
        t, a = peak(times, ev.data[best] * 1e12, B_WIN)
        rows.append(["best b-wave OPM per participant", pid, f"OPM {cfg.SENSOR_LABELS[best]} (index {best})",
                     f"{t*1e3:.0f} ms", f"{a:.3g} pT"])
    with open(out / "fig2_values.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "what", "detail", "latency", "amplitude"])
        w.writerows(rows)
    for r in rows:
        print("  ".join(str(v) for v in r))
