"""Figure 3B: grand-average oscillatory potentials (75-145 Hz), every OPM with the ERG overlaid.

Each OPM is drawn at its position in the mounted array (config.GRID_POS, as in the
ITC figures) and titled with its sensor label. The published figure filled the
panels in channel order, so 13 of the 14 OPMs appeared at another sensor's position.

Inversion (part 2 revision): an OPM is shown with reversed polarity, and marked
"(inverted)", if its group-mean b-wave is opposite in sign to that of the under-eye ERG.
The b-wave is the mean of the low-frequency (0.5-45 Hz) evoked response 70-90 ms with the
-100 to 0 ms baseline, i.e. the values of Figure 2F (topography.py). With the current data
this inverts OPMs 1-7. (The published figure used a fixed set of channels, sensor labels
1-7 and 9-11.) The inverted set is printed and written to fig3b_inverted_sensors.txt.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np

import config as cfg
import topography as topo
from loading import read_evoked

# Subplot slot (0-based, 4 x 5 grid) of each OPM channel: its position in the mounted array.
# Same set of slots as the published figure (which used [1, 2, 3, 5, ..., 18] in channel order).
SLOTS = [cfg.GRID_POS[ch] - 1 for ch in range(cfg.N_OPM)]
WINDOW = slice(100, 300)        # -100 to 99 ms
ERG_SCALE = 1e7                 # V -> axis units: 1 axis unit = 0.1 uV, so the ERG shares the axis


def inverted_channels():
    """OPM channel indices whose group-mean b-wave (Figure 2F) is opposite in sign to the
    under-eye ERG's, and the b-wave values (pT for OPMs, uV for the ERG)."""
    b = topo.group_values(topo.participant_values())["b-wave"]
    erg_sign = np.sign(b[cfg.ERG_UNDER])
    return [ch for ch in range(cfg.N_OPM) if np.sign(b[ch]) == -erg_sign], b


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    out = Path(ap.parse_args().out)
    out.mkdir(exist_ok=True)

    flipped, bwave = inverted_channels()
    lines = [f"Under-eye ERG group-mean b-wave (70-90 ms, -100 to 0 ms baseline): {bwave[cfg.ERG_UNDER]:+.3f} uV"]
    lines += [f"OPM {cfg.SENSOR_LABELS[ch]:>2} (channel {ch:>2}): {bwave[ch]:+.4f} pT"
              + ("  inverted" if ch in flipped else "") for ch in range(cfg.N_OPM)]
    lines.append("Inverted: OPMs " + ", ".join(str(l) for l in sorted(cfg.SENSOR_LABELS[ch] for ch in flipped)))
    print("\n".join(lines))
    (out / "fig3b_inverted_sensors.txt").write_text("\n".join(lines) + "\n")

    band = cfg.band_kw(cfg.HIGH_BAND)
    ga = mne.grand_average([read_evoked(cfg.fname(pid, "high_evoked", **band)) for pid in cfg.INCLUDED])
    t = ga.times[WINDOW] * 1e3
    erg = ga.data[cfg.ERG_UNDER, WINDOW] * ERG_SCALE

    fig, axs = plt.subplots(4, 5, figsize=(15, 10))
    for ax in axs.flat:
        ax.axis("off")
    for opm, slot in enumerate(SLOTS):
        ax = axs.flat[slot]
        ax.axis("on")
        sign = -1 if opm in flipped else 1
        ax.set_title(f"OPM {cfg.SENSOR_LABELS[opm]}" + (" (inverted)" if sign < 0 else ""), fontsize=10)
        ax.plot(t, erg, color="blue", linewidth=0.8, zorder=4, label="Under-eye ERG")
        ax.plot(t, sign * ga.data[opm, WINDOW] * 1e15, color="orange", label="OPM", zorder=3)
        ax.set_ylabel("fT", labelpad=1)
        ax.axvline(0, color="k", linestyle="--", linewidth=0.5)
        ax.axhline(0, color="k", linestyle="--", linewidth=0.5)
    fig.tight_layout()
    fig.text(0.01, 0.99, "B", fontsize=24, fontweight="bold", va="top", ha="left")
    handles, labels = axs.flat[SLOTS[0]].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.05, 0.955), frameon=False, fontsize=11)
    fig.text(0.055, 0.885, f"ERG rescaled to share\nthe axis (1 axis unit = {1e6 / ERG_SCALE:g} µV)", fontsize=9, va="top", ha="left")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"Fig3B_oscillatory_potentials_all_sensors.{ext}", dpi=300)
