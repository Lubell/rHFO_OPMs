"""Trial-to-trial variability at every sensor (Paper III revision; extends trial_variability.py).

Same data, windows and measure as trial_variability.py (author approval
2026-11-20), applied to all 14 OPMs and both ERG electrodes, to see whether the
a-wave (and b-wave) is captured better at sensors other than OPM 13. The
results also feed the a- and b-wave topographies (reviewer IDs 25, 39).

Per participant, window and sensor:
  signed amplitude  mean over trials of the per-trial window mean (keeps polarity)
  SD                SD over trials (ddof = 1)
  d                 |amplitude| / SD   (single-trial SNR, unit-free)
  trials needed     (TARGET_SNR / d)^2 to reach an averaged SNR of 3
  ratio             trials needed / trials needed by the under-eye ERG
The a-wave window (15-21 ms) is the one fixed for OPM 13 and the ERG; the
a-wave may peak slightly earlier or later at other sensors.

Outputs (in --out):
  trial_variability_sensors.csv          one row per participant, window and sensor
  trial_variability_sensors_summary.txt  per sensor: medians, polarity consistency,
                                         participants whose average reaches SNR 3,
                                         and the best sensor per participant
  trial_variability_sensors.pdf/png      median trials needed per sensor, drawn at the
                                         array positions (one grid per window)

Usage (from python/): python trial_variability_sensors.py [--out results]
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

import config as cfg
from trial_variability import TARGET_SNR, WINDOWS, get_epochs, window_mask

CHANNELS = list(range(cfg.N_OPM)) + [cfg.ERG_UPPER, cfg.ERG_UNDER]
INK = "#52514e"


def label(ch):
    if ch < cfg.N_OPM:
        return f"OPM {cfg.SENSOR_LABELS[ch]}"
    return "ERG upper" if ch == cfg.ERG_UPPER else "ERG under"


def order():
    return sorted(range(cfg.N_OPM), key=lambda ch: cfg.SENSOR_LABELS[ch]) + [cfg.ERG_UPPER, cfg.ERG_UNDER]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    out = Path(ap.parse_args().out)
    out.mkdir(exist_ok=True)

    pids = list(cfg.INCLUDED)
    # res[window][ch] -> list over participants of (signed amplitude, sd, d, need, n)
    res = {w: {ch: [] for ch in CHANNELS} for w in WINDOWS}
    for pid in pids:
        ep = get_epochs(pid)
        data = ep.get_data()
        n = data.shape[0]
        for w, win in WINDOWS.items():
            m = window_mask(ep.times, win)
            for ch in CHANNELS:
                tm = data[:, ch][:, m].mean(axis=1)
                amp, sd = tm.mean(), tm.std(ddof=1)
                d = abs(amp) / sd
                res[w][ch].append((amp, sd, d, (TARGET_SNR / d) ** 2, n))

    rows = []
    for w in WINDOWS:
        erg_need = np.array([r[3] for r in res[w][cfg.ERG_UNDER]])
        for ch in order():
            for j, pid in enumerate(pids):
                amp, sd, d, need, n = res[w][ch][j]
                scale, unit = (1e12, "pT") if ch < cfg.N_OPM else (1e6, "uV")
                rows.append(dict(participant=pid, window=w, sensor=label(ch), channel_index=ch, n_trials=n,
                                 unit=unit, signed_amplitude=f"{amp * scale:.4g}", sd=f"{sd * scale:.4g}",
                                 single_trial_snr=f"{d:.3f}", trials_needed_snr3=f"{need:.1f}",
                                 ratio_vs_erg_under=f"{need / erg_need[j]:.2f}"))
    with open(out / "trial_variability_sensors.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    lines = [f"Trial-to-trial variability at every sensor, Figure 2 single trials (0.5-45 Hz), N = {len(pids)}; "
             f"trials needed for an averaged SNR of {TARGET_SNR:g}; 'reach' = participants whose own average "
             f"reaches SNR {TARGET_SNR:g} with the trials recorded"]
    medians = {}
    for w, win in WINDOWS.items():
        erg_need = np.array([r[3] for r in res[w][cfg.ERG_UNDER]])
        lines.append(f"\n{w} ({win[0]}-{win[1]} ms), sensors sorted by median trials needed:")
        lines.append(f"  {'sensor':10s} {'median d':>9s} {'median need':>12s} {'range':>17s} {'x ERG under':>12s} "
                     f"{'reach':>6s} {'positive':>9s}")
        stats = []
        for ch in order():
            d = np.array([r[2] for r in res[w][ch]])
            need = np.array([r[3] for r in res[w][ch]])
            n = np.array([r[4] for r in res[w][ch]])
            pos = int(sum(r[0] > 0 for r in res[w][ch]))
            stats.append((np.median(need), ch, np.median(d), need, np.median(need / erg_need), int((need <= n).sum()), pos))
        medians[w] = {ch: s[0] for s in stats for ch in [s[1]]}
        for med, ch, md, need, ratio, reach, pos in sorted(stats):
            lines.append(f"  {label(ch):10s} {md:9.3f} {med:12.1f} {need.min():8.1f}-{need.max():<8.1f} "
                         f"{ratio:12.1f} {reach:>4d}/{len(pids)} {pos:>6d}/{len(pids)}")
        lines.append(f"  best OPM per participant ({w}, fewest trials needed):")
        for j, pid in enumerate(pids):
            best = min(range(cfg.N_OPM), key=lambda ch: res[w][ch][j][3])
            lines.append(f"    {pid}: {label(best)} ({res[w][best][j][3]:.1f} trials; OPM 13: "
                         f"{res[w][cfg.BEST_OPM][j][3]:.1f}; ERG under: {res[w][cfg.ERG_UNDER][j][3]:.1f})")
    print("\n".join(lines))
    (out / "trial_variability_sensors_summary.txt").write_text("\n".join(lines) + "\n")

    # figure: median trials needed per sensor at its array position, one grid per window
    cmap = LinearSegmentedColormap.from_list("need", ["#0d3a73", "#2a78d6", "#c7dbf3", "#f1f0ec"])
    allv = [v for w in WINDOWS for v in medians[w].values()]
    norm = LogNorm(vmin=max(min(allv), 0.1), vmax=max(allv))
    fig, axes = plt.subplots(1, len(WINDOWS), figsize=(11, 4.6))
    for ax, (w, win) in zip(axes, WINDOWS.items()):
        for ch in CHANNELS:
            pos = cfg.GRID_POS[ch] - 1
            r, c = divmod(pos, 5)
            v = medians[w][ch]
            ax.add_patch(plt.Rectangle((c, -r), 0.92, 0.92, color=cmap(norm(v))))
            dark = norm(v) < 0.45
            ax.text(c + 0.46, -r + 0.62, label(ch).replace("OPM ", ""), ha="center", fontsize=9,
                    color="white" if dark else INK)
            ax.text(c + 0.46, -r + 0.28, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", fontsize=10,
                    color="white" if dark else INK, fontweight="bold")
        ax.set_xlim(-0.1, 5)
        ax.set_ylim(-3.1, 1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{w}, {win[0]}-{win[1]} ms", fontsize=10, loc="left")
    fig.suptitle(f"Median trials needed for an averaged SNR of {TARGET_SNR:g}, at each sensor position "
                 f"(N = {len(pids)}; darker = fewer trials)", fontsize=11, x=0.02, ha="left")
    fig.tight_layout()
    fig.subplots_adjust(top=0.84)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"trial_variability_sensors.{ext}", dpi=200)
