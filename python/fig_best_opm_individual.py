"""Figure 3A: OPM 13 oscillatory potentials (75-145 Hz), -100 to 100 ms, N = 9.

Each included participant as a thin gray line, the grand average on top. The gray
band is the 20-50 ms window tested in stats_evoked_high.py (Figure 3C).
Until the Paper III revision this was Figure 4B: 110-145 Hz, PO12 included.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np

import config as cfg
from loading import read_evoked
from stats_evoked_high import POST

OPM_COLOR = "#2a78d6"
XLIM = (-100, 100)              # ms

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    out = Path(ap.parse_args().out)
    out.mkdir(exist_ok=True)

    band = cfg.band_kw(cfg.HIGH_BAND)
    evokeds = [read_evoked(cfg.fname(pid, "high_evoked", **band)) for pid in cfg.INCLUDED]
    ga = mne.grand_average(evokeds)
    t = np.round(ga.times * 1e3)           # MNE stores times in single precision
    m = (t >= XLIM[0]) & (t <= XLIM[1])

    fig, ax = plt.subplots()
    ax.axvspan(POST[0] * 1e3, POST[1] * 1e3, color="0.92", linewidth=0, zorder=0)
    ax.axvline(0, color="k", linestyle="--", linewidth=0.5, zorder=1)
    ax.axhline(0, color="k", linestyle="--", linewidth=0.5, zorder=1)
    for i, ev in enumerate(evokeds):
        ax.plot(t[m], ev.data[cfg.BEST_OPM, m] * 1e15, color="0.6", linewidth=0.7, zorder=2,
                label=f"Participants (N = {len(evokeds)})" if i == 0 else None)
    ax.plot(t[m], ga.data[cfg.BEST_OPM, m] * 1e15, color=OPM_COLOR, linewidth=2.5, zorder=3,
            label="Grand average")
    ax.set(xlim=XLIM, xlabel="Time (ms)", ylabel="Field strength (fT)",
           title=f"OPM {cfg.SENSOR_LABELS[cfg.BEST_OPM]}")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig3a_opm13_individual.{ext}", dpi=300)
    plt.show()
