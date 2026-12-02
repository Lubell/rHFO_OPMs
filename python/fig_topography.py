"""a-wave, b-wave and oscillatory-potential topographies (Paper III revision; reviewer IDs 25, 39).

Plots values that earlier scripts already computed; no new analysis.
  a-wave  mean over participants of the signed amplitude, 15-21 ms
  b-wave  mean over participants of the signed amplitude, 70-90 ms
          (both from trial_variability_sensors.csv; 0.5-45 Hz, baseline -50 to 0 ms;
          the mean of the per-participant window means equals the grand-average
          amplitude in the window)
  OP      median over participants of the RMS ratio of the 75-145 Hz evoked response,
          20-50 ms vs -200 to -100 ms (from evoked_high_stats.csv)

Each sensor is drawn at its array position (config.GRID_POS), labeled with its
sensor number and value. The a- and b-wave panels use a diverging blue-gray-red
scale, symmetric about zero and scaled to each panel's own maximum (the a-wave is
about ten times smaller). The OP panel uses a sequential scale from a ratio of 1
(no change, gray) upward. The ERG electrodes are a different unit (uV) and are
drawn as outlined squares with their value as text, not colored.
Display polarity is as recorded (no inversion).

Inputs (in --res): trial_variability_sensors.csv (trial_variability_sensors.py),
                   evoked_high_stats.csv (stats_evoked_high.py)
Outputs (in --out): fig_topography.pdf/png, fig_topography_values.csv

Usage (from python/): python fig_topography.py [--res results] [--out results] [--mark-sig]
  --mark-sig  outline the sensors with an FDR-significant OP increase (off by default)
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize

import config as cfg

INK = "#52514e"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#185fa5", "#2a78d6", "#f0efec", "#e34948", "#a32d2d"])
SEQUENTIAL = LinearSegmentedColormap.from_list("seq", ["#f0efec", "#85b7eb", "#2a78d6", "#0c447c"])
WINDOWS = {"a-wave": "15-21 ms", "b-wave": "70-90 ms"}


def label(ch):
    if ch < cfg.N_OPM:
        return f"OPM {cfg.SENSOR_LABELS[ch]}"
    return "ERG upper" if ch == cfg.ERG_UPPER else "ERG under"


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def is_dark(rgba):
    r, g, b = rgba[:3]
    return 0.299 * r + 0.587 * g + 0.114 * b < 0.5


def draw(ax, values, cmap, norm, title, fmt, sig=()):
    for ch in list(range(cfg.N_OPM)) + [cfg.ERG_UPPER, cfg.ERG_UNDER]:
        name = label(ch)
        if name not in values:
            continue
        r, c = divmod(cfg.GRID_POS[ch] - 1, 5)
        v = values[name]
        if ch < cfg.N_OPM:
            col = cmap(norm(v))
            ax.add_patch(plt.Rectangle((c, -r), 0.92, 0.92, color=col))
            if name in sig:
                ax.add_patch(plt.Rectangle((c + 0.03, -r + 0.03), 0.86, 0.86, fill=False, lw=2, ec="#2c2c2a"))
            ink = "white" if is_dark(col) else INK
            ax.text(c + 0.46, -r + 0.62, name.replace("OPM ", ""), ha="center", fontsize=9, color=ink)
        else:
            ax.add_patch(plt.Rectangle((c, -r), 0.92, 0.92, fill=False, ls="--", lw=1, ec="#888780"))
            ink = INK
            ax.text(c + 0.46, -r + 0.62, "ERG", ha="center", fontsize=8, color=ink)
        ax.text(c + 0.46, -r + 0.26, fmt(v, ch), ha="center", fontsize=8.5, color=ink, fontweight="bold")
    ax.set_xlim(-0.1, 5)
    ax.set_ylim(-3.1, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=10, loc="left")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--out", default="results")
    ap.add_argument("--mark-sig", action="store_true")
    a = ap.parse_args()
    res, out = Path(a.res), Path(a.out)
    out.mkdir(exist_ok=True)

    tv = read_csv(res / "trial_variability_sensors.csv")
    amp = {w: defaultdict(list) for w in WINDOWS}
    for row in tv:
        if row["window"] in WINDOWS:
            amp[row["window"]][row["sensor"]].append(float(row["signed_amplitude"]))
    n_part = {w: {s: len(v) for s, v in d.items()} for w, d in amp.items()}
    mean_amp = {w: {s: float(np.mean(v)) for s, v in d.items()} for w, d in amp.items()}

    op = read_csv(res / "evoked_high_stats.csv")
    op_ratio = {r["sensor"]: float(r["median_ratio"]) for r in op}
    op_sig = {r["sensor"] for r in op if r["significant_fdr"] == "True"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, w in zip(axes[:2], WINDOWS):
        vals = mean_amp[w]
        vmax = max(abs(v) for s, v in vals.items() if s.startswith("OPM"))
        norm = Normalize(-vmax, vmax)
        draw(ax, vals, DIVERGING, norm, f"{w}, {WINDOWS[w]}, mean signed amplitude",
             lambda v, ch: f"{v:.3f} pT" if ch < cfg.N_OPM else f"{v:.2f} uV")
        sm = plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING)
        cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02)
        cb.set_label("pT (OPMs)", fontsize=9)
        cb.ax.tick_params(labelsize=8)

    opm_ratios = [v for s, v in op_ratio.items() if s.startswith("OPM")]
    norm = Normalize(1.0, max(max(opm_ratios), 1.01))
    draw(axes[2], op_ratio, SEQUENTIAL, norm, "OP, 75-145 Hz, median RMS ratio 20-50 ms / baseline",
         lambda v, ch: f"{v:.2f}", sig=op_sig if a.mark_sig else ())
    sm = plt.cm.ScalarMappable(norm=norm, cmap=SEQUENTIAL)
    cb = fig.colorbar(sm, ax=axes[2], orientation="horizontal", fraction=0.05, pad=0.02)
    cb.set_label("RMS ratio (OPMs; 1 = no change, values below 1 drawn as 1)", fontsize=9)
    cb.ax.tick_params(labelsize=8)

    fig.subplots_adjust(top=0.9, wspace=0.08)
    fig.suptitle(f"Topographies at the array positions (N = {max(n_part['b-wave'].values())}); "
                 "polarity as recorded", fontsize=11, x=0.02, ha="left")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_topography.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")

    with open(out / "fig_topography_values.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["sensor", "a_wave_mean_signed_amplitude", "b_wave_mean_signed_amplitude", "unit",
                     "op_median_rms_ratio", "op_significant_fdr", "n_participants"])
        for ch in sorted(range(cfg.N_OPM), key=lambda c: cfg.SENSOR_LABELS[c]) + [cfg.ERG_UPPER, cfg.ERG_UNDER]:
            s = label(ch)
            wr.writerow([s, f"{mean_amp['a-wave'][s]:.4g}", f"{mean_amp['b-wave'][s]:.4g}",
                         "pT" if ch < cfg.N_OPM else "uV",
                         f"{op_ratio[s]:.3f}" if s in op_ratio else "", s in op_sig if s in op_ratio else "",
                         n_part["b-wave"][s]])
    print(f"Wrote {out / 'fig_topography.pdf'}, .png and fig_topography_values.csv")
