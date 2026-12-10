"""Per-participant a- and b-wave sensor maps (Paper III revision, reviewer ID 39; response letter only).

Same values and drawing as Figure 2E-F (topography.py), one small map per participant.
One colour scale per wave, shared by all nine participants: OPMs (pT) and electrodes (uV)
each symmetric about zero and scaled to the largest absolute value over participants.

It also prints, and writes to topography_participants_consistency.txt, how many
participants show the group pattern: the sign of the mean over OPMs 12-14 (below the eye)
and over OPMs 1-3 and 5-7 (above the eye), and the sign at each of these sensors.

Usage (from python/): python fig_topography_participants.py [--out results]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import config as cfg
import fig2_evoked_low_revised as f2       # print sizes and rcParams
import topography as topo

BELOW = [12, 13, 14]
ABOVE = [1, 2, 3, 5, 6, 7]
GROUP_SIGN = {"a-wave": {"below": -1, "above": +1}, "b-wave": {"below": +1, "above": -1}}


def consistency(per_pid):
    idx = lambda labels: [cfg.SENSOR_LABELS.index(l) for l in labels]
    lines = []
    for wave, want in GROUP_SIGN.items():
        v = np.array([per_pid[p][wave] for p in per_pid])
        lines.append(f"{wave}")
        for name, labels in (("below", BELOW), ("above", ABOVE)):
            chs = idx(labels)
            s = want[name]
            n_mean = int((np.sign(v[:, chs].mean(1)) == s).sum())
            n_all = int((np.sign(v[:, chs]) == s).all(1).sum())
            per = ", ".join(f"OPM {l}: {int((np.sign(v[:, c]) == s).sum())}/{len(v)}" for l, c in zip(labels, chs))
            lines.append(f"  OPMs {'12-14' if name == 'below' else '1-3, 5-7'} expected {'+' if s > 0 else '-'}: "
                         f"mean has expected sign in {n_mean}/{len(v)}, every sensor in {n_all}/{len(v)}; {per}")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    out = Path(ap.parse_args().out)
    out.mkdir(exist_ok=True)

    per_pid = topo.participant_values()
    fig = plt.figure(figsize=(f2.FIG_W, 9.3))
    outer = fig.add_gridspec(2, 1, hspace=0.1, left=0.01, right=0.99, top=0.985, bottom=0.045)
    for r, wave in enumerate(topo.WAVES):
        v = np.array([per_pid[p][wave] for p in per_pid])
        opm_norm = topo.sym_norm(v[:, :cfg.N_OPM])
        el_norm = topo.sym_norm(v[:, list(topo.ELECTRODES)])
        g = outer[r].subgridspec(3, 1, height_ratios=[0.035, 1, 0.035], hspace=0.1)
        maps = g[1].subgridspec(3, 3, hspace=0.18, wspace=0.02)
        for k, pid in enumerate(per_pid):
            ax = fig.add_subplot(maps[k // 3, k % 3])
            topo.draw_map(ax, per_pid[pid][wave], opm_norm, el_norm, marker_area=90, fontsize=6)
            ax.set_title(pid, fontsize=f2.FS, pad=1)
        lo, hi = topo.WAVES[wave]
        fig.text(0.01, g[0].get_position(fig).y1,
                 f"{'AB'[r]}  {wave}, {lo}\N{EN DASH}{hi} ms, each participant (one scale for all nine)",
                 fontsize=f2.FS + 1, fontweight="bold", va="top")
        bars = g[2].subgridspec(1, 5, width_ratios=[0.6, 1, 0.3, 1, 0.6], wspace=0.0)
        topo.colorbar(fig, fig.add_subplot(bars[1]), opm_norm, "OPMs (pT)", fontsize=f2.FS)
        topo.colorbar(fig, fig.add_subplot(bars[3]), el_norm, "Electrodes (µV)", fontsize=f2.FS)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"ID39_topographies_aBwave_per_participant.{ext}", dpi=600 if ext == "png" else None)

    text = consistency(per_pid)
    print(text)
    (out / "topography_participants_consistency.txt").write_text(text + "\n")
