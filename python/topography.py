"""a- and b-wave sensor maps at the array positions (Figure 2E-F; per-participant response figure).

Values: the mean signed amplitude of the low-frequency (0.5-45 Hz) evoked response in
the a-wave (15-21 ms) and b-wave (70-90 ms) windows, both inclusive. The evoked files
written by preprocess.py carry a -50 to 0 ms baseline; it is replaced here by the -100 to
0 ms baseline of Figure 2A-D (TOPO_BASELINE; part 2 revision), so the whole of Figure 2
uses one baseline. (The first-round reviewer figure, fig_topography.py, kept -50 to 0 ms.)
Because every evoked
is the mean of its trials, the mean over participants of the evoked window means equals
the mean over participants of the per-trial window means in trial_variability_sensors.py
(for the same baseline).

Drawing follows Figure 6 (plot_mi_sensitivity_map.m): one marker per sensor at its
position in the mounted array (config.GRID_POS), the sensor number under it, a colorbar
to the right. OPMs are circles on a diverging scale in pT; the two electrodes are squares
on their own diverging scale in uV. Both scales are centred on zero and symmetric, and
scaled to the panel's own largest absolute value. Polarity as recorded.
"""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

import config as cfg
from loading import read_evoked

WAVES = {"a-wave": (15, 21), "b-wave": (70, 90)}     # ms, inclusive
TOPO_BASELINE = (-0.1, 0.0)                           # as Figure 2A-D (fig2_evoked_low_revised.BASELINE)
DIVERGING = LinearSegmentedColormap.from_list("div", ["#185fa5", "#2a78d6", "#f0efec", "#e34948", "#a32d2d"])
INK = "#52514e"
ELECTRODES = (cfg.ERG_UPPER, cfg.ERG_UNDER)
UNIT_SCALE = {"opm": ("pT", 1e12), "electrode": ("µV", 1e6)}
MAP_LABELS = {cfg.ERG_UPPER: "EOG\n(above eye)", cfg.ERG_UNDER: "Under-eye\nERG"}


def window_mask(times, win):
    # MNE stores times in single precision, so compare whole milliseconds
    t = np.round(times * 1e3)
    return (t >= win[0]) & (t <= win[1])


def wave_values(evoked):
    """{wave: array of 16 window means} in display units (pT for OPMs, uV for electrodes)."""
    out = {}
    for wave, win in WAVES.items():
        v = evoked.data[:, window_mask(evoked.times, win)].mean(axis=1)
        scale = np.where(np.arange(len(v)) < cfg.N_OPM, UNIT_SCALE["opm"][1], UNIT_SCALE["electrode"][1])
        out[wave] = v * scale
    return out


def participant_values(pids=cfg.INCLUDED, baseline=TOPO_BASELINE):
    """{pid: {wave: 16 values}} from each participant's low-frequency evoked."""
    return {pid: wave_values(read_evoked(cfg.fname(pid, "low_evoked")).apply_baseline(baseline)) for pid in pids}


def group_values(per_pid):
    """Mean over participants: {wave: 16 values}."""
    return {w: np.mean([v[w] for v in per_pid.values()], axis=0) for w in WAVES}


def xy(ch):
    """Marker position of a channel: column 0-4, row 3 (top) to 0."""
    slot = cfg.GRID_POS[ch] - 1
    return slot % 5, 3 - slot // 5


def sym_norm(values):
    m = float(np.max(np.abs(values)))
    return Normalize(-m, m)


def draw_map(ax, values, opm_norm, el_norm, marker_area=230, fontsize=7, show_labels=True):
    """Draw one sensor map into ax. values: 16 numbers (pT for OPMs, uV for the electrodes)."""
    for ch in range(cfg.N_OPM):
        x, y = xy(ch)
        ax.scatter(x, y, s=marker_area, c=[DIVERGING(opm_norm(values[ch]))], marker="o",
                   edgecolors=INK, linewidths=0.3, zorder=3)
        if show_labels:
            ax.text(x, y - 0.42, str(cfg.SENSOR_LABELS[ch]), ha="center", va="center", fontsize=fontsize)
    for ch in ELECTRODES:
        x, y = xy(ch)
        ax.scatter(x, y, s=marker_area * 0.8, c=[DIVERGING(el_norm(values[ch]))], marker="s",
                   edgecolors=INK, linewidths=0.6, zorder=3)
        if show_labels:
            ax.text(x - 0.32, y, MAP_LABELS[ch], ha="right", va="center", fontsize=fontsize, linespacing=1.0)
    ax.set_xlim(-1.75, 4.4)
    ax.set_ylim(-0.65, 3.4)
    ax.set_aspect("equal")
    ax.axis("off")


def colorbar(fig, cax, norm, label, fontsize=7, orientation="horizontal"):
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=DIVERGING), cax=cax, orientation=orientation)
    cb.set_label(label, fontsize=fontsize, labelpad=2)
    cb.ax.tick_params(labelsize=fontsize, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)
    return cb
