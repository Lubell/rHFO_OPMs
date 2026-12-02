"""Trial-to-trial variability of OPM 13 vs the under-eye ERG (Paper III revision, reviewer ID 23).

Reviewer 1 asked for the standard deviation across trials in Figure 2, to show
whether OPMs need more trials than the ERG. This script answers that with a
unit-free number per participant and sensor.

All choices fixed before running (author approval 2026-11-20):
  data      the Figure 2 single trials: 0.5-45 Hz, baseline -50 to 0 ms,
            artifact-rejected, 9 included participants
  sensors   OPM 13 (channel index 12) and the under-eye ERG
  windows   b-wave 70-90 ms (main), a-wave 15-21 ms (secondary), both inclusive
  measure   per trial, the mean amplitude in the window; then
              A  = |mean over trials|            (the averaged response)
              SD = SD over trials (ddof = 1)     (trial-to-trial variability)
              d  = A / SD                         (single-trial SNR, unit-free)
            averaging N trials gives an SNR of d * sqrt(N), so the trials needed
            to reach an SNR of TARGET are (TARGET / d)^2, and the ratio of trials
            needed, OPM / ERG, is (d_ERG / d_OPM)^2 whatever the target
  report    per participant: n trials, A, SD, SD / A, d, trials needed, ratio;
            median and range across participants; two-sided exact Wilcoxon
            signed-rank on d (OPM vs ERG), descriptive support only

Outputs (in --out):
  trial_variability.csv         one row per participant, window and sensor
  trial_variability_summary.txt the printed summary
  trial_variability_courses.npz mean and SD across trials over time, per
                                participant and sensor (for a shaded Figure 2,
                                if the author decides to draw one)
  trial_variability.pdf/png     trials needed per participant, ERG vs OPM 13

Usage (from python/): python trial_variability.py [--out results]
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

import config as cfg
from loading import merged_epochs

WINDOWS = {"b-wave": (70, 90), "a-wave": (15, 21)}   # ms, inclusive; b-wave is the main measure
TARGET_SNR = 3.0
SENSORS = {"OPM 13": cfg.BEST_OPM, "ERG under": cfg.ERG_UNDER}
UNITS = {"OPM 13": ("pT", 1e12), "ERG under": ("uV", 1e6)}

INK = "#52514e"
OPM_COLOR = "#2a78d6"
ERG_COLOR = "#a8a7a2"


def get_epochs(pid):
    """The Figure 2 single trials (same band and baseline as preprocess.py's low-frequency evoked)."""
    return merged_epochs(pid, *cfg.LOW_BAND, baseline=(-0.05, 0))


def window_mask(times, win):
    # MNE stores times in single precision, so compare whole milliseconds
    t = np.round(times * 1e3)
    return (t >= win[0]) & (t <= win[1])


def measures(trial_means):
    a = abs(trial_means.mean())
    sd = trial_means.std(ddof=1)
    d = a / sd
    return a, sd, d, (TARGET_SNR / d) ** 2


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    out = Path(ap.parse_args().out)
    out.mkdir(exist_ok=True)

    rows, d_vals, courses = [], {w: {s: [] for s in SENSORS} for w in WINDOWS}, {}
    for pid in cfg.INCLUDED:
        ep = get_epochs(pid)
        data = ep.get_data()                                # trial x channel x time
        n = data.shape[0]
        for s, ch in SENSORS.items():
            courses[f"{pid}_{s.replace(' ', '_')}_mean"] = data[:, ch].mean(axis=0)
            courses[f"{pid}_{s.replace(' ', '_')}_sd"] = data[:, ch].std(axis=0, ddof=1)
        for w, win in WINDOWS.items():
            m = window_mask(ep.times, win)
            res = {s: measures(data[:, ch][:, m].mean(axis=1)) for s, ch in SENSORS.items()}
            ratio = (res["ERG under"][2] / res["OPM 13"][2]) ** 2
            for s in SENSORS:
                a, sd, d, need = res[s]
                unit, scale = UNITS[s]
                d_vals[w][s].append(d)
                rows.append(dict(participant=pid, window=w, sensor=s, n_trials=n, unit=unit,
                                 amplitude=f"{a * scale:.4g}", sd=f"{sd * scale:.4g}", sd_over_amplitude=f"{sd / a:.2f}",
                                 single_trial_snr=f"{d:.3f}", trials_needed_snr3=f"{need:.1f}",
                                 ratio_trials_opm_over_erg=f"{ratio:.2f}"))
    courses["times"] = ep.times
    np.savez(out / "trial_variability_courses.npz", **courses)
    with open(out / "trial_variability.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    lines = [f"Trial-to-trial variability, Figure 2 single trials (0.5-45 Hz), N = {len(cfg.INCLUDED)}; "
             f"trials needed for an averaged SNR of {TARGET_SNR:g}"]
    for w, win in WINDOWS.items():
        d_opm, d_erg = np.array(d_vals[w]["OPM 13"]), np.array(d_vals[w]["ERG under"])
        ratio = (d_erg / d_opm) ** 2
        need_opm, need_erg = (TARGET_SNR / d_opm) ** 2, (TARGET_SNR / d_erg) ** 2
        p = wilcoxon(d_opm, d_erg, alternative="two-sided", method="exact").pvalue
        lines.append(f"\n{w} ({win[0]}-{win[1]} ms):")
        for s, dv, need in (("OPM 13", d_opm, need_opm), ("ERG under", d_erg, need_erg)):
            lines.append(f"  {s:9s} single-trial SNR median {np.median(dv):.3f} (range {dv.min():.3f}-{dv.max():.3f}); "
                         f"SD/amplitude median {np.median(1 / dv):.1f}; trials needed median {np.median(need):.1f} "
                         f"(range {need.min():.1f}-{need.max():.1f})")
        lines.append(f"  ratio of trials needed, OPM 13 / ERG: median {np.median(ratio):.1f} "
                     f"(range {ratio.min():.1f}-{ratio.max():.1f}); OPM needs more in {(ratio > 1).sum()} of {ratio.size}")
        lines.append(f"  two-sided Wilcoxon signed-rank on single-trial SNR, OPM 13 vs ERG: p = {p:.4f}")
    print("\n".join(lines))
    (out / "trial_variability_summary.txt").write_text("\n".join(lines) + "\n")

    # figure: trials needed per participant, ERG vs OPM 13, one panel per window
    fig, axes = plt.subplots(1, len(WINDOWS), figsize=(9, 4.2), sharey=True)
    for ax, (w, win) in zip(axes, WINDOWS.items()):
        need_opm = (TARGET_SNR / np.array(d_vals[w]["OPM 13"])) ** 2
        need_erg = (TARGET_SNR / np.array(d_vals[w]["ERG under"])) ** 2
        for e, o in zip(need_erg, need_opm):
            ax.plot([0, 1], [e, o], color=INK, linewidth=0.7, alpha=0.6)
        ax.scatter(np.zeros_like(need_erg), need_erg, color=ERG_COLOR, zorder=3, s=26)
        ax.scatter(np.ones_like(need_opm), need_opm, color=OPM_COLOR, zorder=3, s=26)
        ax.set_yscale("log")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["ERG under", "OPM 13"])
        ax.set_xlim(-0.4, 1.4)
        ax.set_title(f"{w}, {win[0]}-{win[1]} ms", fontsize=10, loc="left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel(f"Trials needed for an averaged SNR of {TARGET_SNR:g} (log)")
    fig.suptitle(f"Trials needed per participant (N = {len(cfg.INCLUDED)})", fontsize=11, x=0.02, ha="left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"trial_variability.{ext}", dpi=200)
