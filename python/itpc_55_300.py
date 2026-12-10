"""ITPC and group statistics over one continuous range, 55-300 Hz (reviewer ID 37).

Part 2 revision. Answers "why start at 110 Hz rather than 55 Hz" by running the primary
ITPC analysis (Figure 4) over 55-300 Hz in one pass, with nothing else changed:

  - Morlet decomposition of the unfiltered merged epochs, as compute_itc.py.
  - Frequencies: log-spaced with the step of the primary grid, (145/110)^(1/9) (about 3.1 %),
    anchored so that the 10 primary frequencies (110, 113.4, ..., 145 Hz) are grid points;
    from the first point at or below 55 Hz to the first at or above 300 Hz:
    110 * step^k, k = -23 ... 33, i.e. 57 frequencies, 54.3 to 302.9 Hz.
  - n_cycles = f / 9 throughout, so the temporal SD of every wavelet is 1 / (18 pi) = 17.7 ms,
    as in the primary analysis.
  - Group test of itc_stats.py unchanged (FDR over -50 to 100 ms per channel and frequency,
    so the 10 primary frequencies reproduce the 110-145 Hz analysis).

Steps (all by default):
  compute  <pid>_itc_55_300_9cycles.hdf5 and <pid>_power_55_300_9cycles.hdf5 per participant
  stats    group test; itpc_55_300_stats.npz in --out
  report   checks and numbers; itpc_55_300_report.txt in --out
  figures  in --out: ITPC_55-300Hz_group_statistic, ITPC_55-300Hz_grand_average (Figure 5B
           and 4A layouts, thin lines at 110 and 145 Hz) and ITPC_55-300Hz_band_profile_OPM13
           (itc_stats.band_profile), PDF and PNG

Significance criteria used in the report:
  sustained  p_FDR < .05, ITPC increase, at least 10 consecutive ms, 0 < t <= 50 ms
             (the Results' "sustained significant responses"; criterion F of
             itc_significance_explorer.py). The group-level 145 Hz bound is the highest
             frequency at which any OPM passes it in the 110-145 Hz analysis.
  any        p_FDR < .05, ITPC increase, 0 < t <= 50 ms, no minimum duration (criterion C).
             OPM 13's 158 Hz (110-170 Hz analysis) is its highest frequency under this one;
             under "sustained" that analysis gives 155.1 Hz.
  profile    any p_FDR < .05 from the first significant point after 0 ms to 70 ms
             (itc_stats.band_profile; the ID 37 band profile, 30-110 Hz).

Usage (from python/): python itpc_55_300.py [--steps compute stats report figures] [--out results]
"""

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import config as cfg
import fig_itpc_panels as panels
import itc_significance_explorer as ex
from itc_stats import ALPHA, BASELINE, T_TEST_END, band_profile, group_test, load_itc
from loading import merged_epochs, read_tfr

STEP = (145 / 110) ** (1 / 9)
K = np.arange(-23, 34)                      # 110 * STEP**K: 54.3 ... 302.9 Hz
FREQS = 110 * STEP ** K
PRIMARY = slice(23, 33)                     # indices of the 10 primary frequencies
DIVISOR = 9
NAMES = dict(lo="55", hi="300", tag="9cycles")
PRIMARY_NAMES = dict(lo="110", hi="145", tag="9cycles")
LOW_RUN_NAMES = dict(lo="30", hi="110", tag="9cycles_low")   # ID 37 run, 2026-11-20
HARMONICS = (100, 150, 200, 250, 300)
SPECTRUM_DIP = (113.8, 123.5)               # Figure 8, OPM 13 at baseline (Task 11)
CRIT = {"sustained": (ALPHA, 0, 50, True, 10), "any": (ALPHA, 0, 50, True, 1)}
CHUNK = 8                                   # frequencies per group-test call (memory)


def label(ch):
    return ex.label(ch)


def compute(participants):
    lines = []
    for pid in participants:
        epochs = merged_epochs(pid)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            power, itc = epochs.compute_tfr("morlet", FREQS, n_cycles=FREQS / DIVISOR,
                                            return_itc=True, average=True)
        msgs = sorted({str(w.message) for w in caught})
        lines.append(f"{pid}: {len(epochs)} epochs; MNE warnings: {msgs if msgs else 'none'}")
        itc.save(cfg.fname(pid, "itc", **NAMES), overwrite=False)
        power.save(cfg.fname(pid, "power", **NAMES), overwrite=False)
        print(lines[-1])
    return lines


def stats(names=NAMES):
    """group_test of itc_stats.py, run in frequency chunks (it is independent per frequency)."""
    template, itc = load_itc(names)
    parts = [group_test(itc[:, :, i:i + CHUNK], template.times) for i in range(0, itc.shape[2], CHUNK)]
    test = parts[0][0]
    stat = np.concatenate([p[1] for p in parts], axis=1)
    p_fdr = np.concatenate([p[2] for p in parts], axis=1)
    return template, itc, test, stat, p_fdr


def as_result(template, itc, test, stat, p_fdr):
    """The dict itc_significance_explorer.sig_mask expects (as its compute())."""
    t_ms = np.round(template.times[test] * 1e3).astype(int)
    n_part = itc.shape[0]
    n_base = n_part * int(np.sum((t_ms >= BASELINE[0] * 1e3) & (t_ms <= BASELINE[1] * 1e3)))
    return dict(freqs=template.freqs, t_ms=t_ms, stat=stat, p=p_fdr,
                inc=stat > n_part * n_base / 2, n_part=n_part, n_base=n_base)


def runs(idx):
    """Consecutive runs of integer indices -> list of (first, last)."""
    out = []
    for i in idx:
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [tuple(r) for r in out]


def regions(r, mask, ch):
    """Contiguous frequency ranges where mask[ch] has any point, with first/last ms."""
    f_idx = np.flatnonzero(mask[ch].any(axis=1))
    out = []
    for a, b in runs(f_idx):
        tt = r["t_ms"][mask[ch, a:b + 1].any(axis=0)]
        out.append((a, b, r["freqs"][a], r["freqs"][b], int(tt.min()), int(tt.max())))
    return out


def fmt_regions(regs):
    return "; ".join(f"{fa:.1f}-{fb:.1f} Hz ({b - a + 1} freq, {t0}-{t1} ms)" for a, b, fa, fb, t0, t1 in regs) or "none"


def profile_freqs(r, ch, t_end=0.07):
    """Significant frequencies by the itc_stats.band_profile rule; also returns the window."""
    t = r["t_ms"] / 1e3
    sig_any = (r["p"][ch] < ALPHA).any(axis=0) & (t >= 0)
    if not sig_any.any():
        return np.zeros(len(r["freqs"]), bool), None
    window = (t >= t[sig_any][0]) & (t <= t_end + 1e-9)
    return (r["p"][ch][:, window] < ALPHA).any(axis=1), (r["t_ms"][window][0], r["t_ms"][window][-1])


def report(out, compute_log):
    lines = []
    log = lambda s="": (lines.append(s), print(s))
    log("ITPC 55-300 Hz (reviewer ID 37): checks and numbers")
    log()
    log(f"Frequency grid: 110 * {STEP:.6f}^k, k = {K[0]} ... {K[-1]}; {len(FREQS)} frequencies")
    log("  " + ", ".join(f"{f:.2f}" for f in FREQS))
    log(f"  primary frequencies on the grid: " + ", ".join(f"{f:.4f}" for f in FREQS[PRIMARY]))
    log(f"n_cycles = f/{DIVISOR}: {FREQS[0] / DIVISOR:.2f} cycles at {FREQS[0]:.1f} Hz to "
        f"{FREQS[-1] / DIVISOR:.2f} at {FREQS[-1]:.1f} Hz")
    from mne.time_frequency import morlet
    w = morlet(cfg.SFREQ, FREQS, n_cycles=FREQS / DIVISOR)
    half = np.array([(len(x) - 1) / 2 / cfg.SFREQ * 1e3 for x in w])
    sigma_t = 1 / (2 * np.pi * DIVISOR) * 1e3
    log(f"Wavelet temporal SD {sigma_t:.1f} ms at every frequency; MNE wavelet half-length "
        f"{half.min():.0f}-{half.max():.0f} ms (5 SD).")
    log(f"Edge zones (epoch -200 to 300 ms): -200 to {-200 + half.max():.0f} ms and {300 - half.max():.0f} to 300 ms; "
        f"the test window -50 to 100 ms and the group baseline -50 to 0 ms are outside them. The within-participant "
        f"reference (-120 to -1 ms) starts {-200 + half.max() - (-120):.0f} ms inside the early edge zone, as in the "
        f"primary analysis (same wavelets).")
    log("Computation log:")
    for s in compute_log:
        log("  " + s)

    template, itc, test, stat, p_fdr = stats()
    np.savez(out / "itpc_55_300_stats.npz", times=template.times[test], freqs=template.freqs, stat=stat,
             p_fdr=p_fdr, channels=np.array(template.ch_names))
    r = as_result(template, itc, test, stat, p_fdr)

    # ---------------------------------------------------------------- reproduction
    log()
    log("Reproduction of the 110-145 Hz analysis at the 10 primary frequencies")
    p_tmpl, p_itc, p_test, p_stat, p_p = stats(PRIMARY_NAMES)
    log(f"  grid vs primary frequencies: max |diff| {np.abs(template.freqs[PRIMARY] - p_tmpl.freqs).max():.2g} Hz")
    d = np.abs(itc[:, :, PRIMARY] - p_itc)
    log(f"  per-participant ITPC (9 included, -120 to 236 ms): max |diff| {d.max():.3g}, median {np.median(d):.2g}")
    for pid in cfg.EXCLUDED:
        try:
            a = read_tfr(cfg.fname(pid, "itc", **NAMES)).data[:, PRIMARY]
            b = read_tfr(cfg.fname(pid, "itc", **PRIMARY_NAMES)).data
            log(f"  {pid} (excluded from the group): max |diff| {np.abs(a - b).max():.3g}")
        except FileNotFoundError:
            pass
    ds = np.abs(stat[:, PRIMARY] - p_stat)
    dp = np.abs(p_fdr[:, PRIMARY] - p_p)
    mask_new, mask_old = p_fdr[:, PRIMARY] < ALPHA, p_p < ALPHA
    log(f"  group statistic U: max |diff| {ds.max():.3g}; p_FDR: max |diff| {dp.max():.3g}")
    log(f"  significance mask (p_FDR < .05): {int((mask_new != mask_old).sum())} of {mask_new.size} points differ")

    # ---------------------------------------------------------------- per sensor numbers
    masks = {k: ex.sig_mask(r, *v) for k, v in CRIT.items()}
    log()
    log("Per sensor: frequency ranges with significant phase-locking (contiguous grid frequencies), with latencies")
    log("  sustained = p_FDR < .05, increase, >= 10 consecutive ms, 0-50 ms (Results criterion)")
    log("  any       = p_FDR < .05, increase, 0-50 ms, any duration")
    top = {}
    for ch in ex.sensor_order():
        log(f"  {label(ch)}")
        for k in ("sustained", "any"):
            regs = regions(r, masks[k], ch)
            top[k, ch] = regs[-1][3] if regs else None
            hi = f"highest {regs[-1][3]:.1f} Hz" if regs else "highest: none"
            log(f"    {k:9s}: {fmt_regions(regs)}  | {hi}")
    log()
    for k in ("sustained", "any"):
        opm_tops = {ch: top[k, ch] for ch in range(cfg.N_OPM) if top[k, ch] is not None}
        if opm_tops:
            best = max(opm_tops, key=opm_tops.get)
            log(f"Group-level upper bound ({k}: highest frequency at which any OPM is significant): "
                f"{opm_tops[best]:.1f} Hz ({label(best)})")
    log(f"  (current value: 145 Hz, the top of the 110-145 Hz band, from the sustained criterion)")
    for k in ("sustained", "any"):
        log(f"OPM 13 highest significant frequency ({k}): "
            f"{top[k, cfg.BEST_OPM]:.1f} Hz" if top[k, cfg.BEST_OPM] else f"OPM 13 ({k}): none")
    log("  (current value 158 Hz = 158.7 Hz of the 110-170 Hz grid, criterion 'any'; 'sustained' there gives 155.1 Hz)")

    # ---------------------------------------------------------------- OPM 13 gap
    ch = cfg.BEST_OPM
    log()
    log("OPM 13: gap between the low- and high-frequency significant regions")
    prof, win = profile_freqs(r, ch)
    for name, sig_f in (("profile (band_profile rule, ID 37)", prof),
                        ("any", masks["any"][ch].any(1)), ("sustained", masks["sustained"][ch].any(1))):
        idx = np.flatnonzero(sig_f)
        gaps = [(a, b) for (a, b) in runs(np.flatnonzero(~sig_f)) if idx.size and a > idx.min() and b < idx.max()]
        desc = "; ".join(f"{FREQS[a]:.1f}-{FREQS[b]:.1f} Hz not significant (between {FREQS[a - 1]:.1f} and "
                         f"{FREQS[b + 1]:.1f} Hz)" for a, b in gaps) or "no interior gap"
        log(f"  {name}: {desc}")
    log(f"  band_profile window: {win[0]}-{win[1]} ms" if win else "  band_profile: no significant point after 0 ms")
    log(f"  Figure 8 amplitude spectrum, OPM 13 at baseline: about {SPECTRUM_DIP[0]}-{SPECTRUM_DIP[1]} Hz (Task 11)")

    # ---------------------------------------------------------------- overlap with the 30-110 Hz run
    log()
    log("Overlap with the 30-110 Hz run (ID 37, 2026-11-20; n_cycles f/9), 55-110 Hz")
    l_tmpl, l_itc, l_test, l_stat, l_p = stats(LOW_RUN_NAMES)
    lr = as_result(l_tmpl, l_itc, l_test, l_stat, l_p)
    in_new = FREQS <= 110 + 1e-9
    in_low = (lr["freqs"] >= FREQS[0] - 1e-9)
    log(f"  30-110 Hz grid in this range: {', '.join(f'{f:.1f}' for f in lr['freqs'][in_low])}")
    for rule in ("profile", "sustained", "any"):
        log(f"  rule '{rule}':")
        for ch in ex.sensor_order():
            if rule == "profile":
                a, b = profile_freqs(r, ch)[0], profile_freqs(lr, ch)[0]
            else:
                a = ex.sig_mask(r, *CRIT[rule])[ch].any(1)
                b = ex.sig_mask(lr, *CRIT[rule])[ch].any(1)
            fa, fb = FREQS[in_new & a], lr["freqs"][in_low & b]
            # disagreement: a significant frequency in one run with no significant frequency of the
            # other run within one grid step (3.4 %) of it
            near = lambda f, others: others.size and np.min(np.abs(np.log(others / f))) <= np.log(1.035)
            only_new = [f for f in fa if not near(f, fb)]
            only_low = [f for f in fb if not near(f, fa)]
            if fa.size or fb.size:
                rng = lambda x: ", ".join(f"{FREQS[i0]:.1f}-{FREQS[i1]:.1f}" for i0, i1 in runs(np.flatnonzero(in_new & a))) if x is fa else \
                    ", ".join(f"{lr['freqs'][i0]:.1f}-{lr['freqs'][i1]:.1f}" for i0, i1 in runs(np.flatnonzero(in_low & b)))
                flag = "" if not (only_new or only_low) else \
                    f"  DISAGREE: only 55-300 {np.round(only_new, 1).tolist()}, only 30-110 {np.round(only_low, 1).tolist()}"
                log(f"    {label(ch):16s} 55-300: {rng(fa) or 'none':28s} 30-110: {rng(fb) or 'none':28s}{flag}")

    # ---------------------------------------------------------------- line noise
    log()
    log("Line noise: significant regions ('any' rule, all sensors) containing the grid point nearest a 50 Hz harmonic")
    found = False
    for ch in ex.sensor_order():
        for a, b, fa, fb, t0, t1 in regions(r, masks["any"], ch):
            for h in HARMONICS:
                i = int(np.argmin(np.abs(np.log(FREQS / h))))
                if a <= i <= b:
                    found = True
                    width = b - a + 1
                    log(f"  {label(ch)}: {fa:.1f}-{fb:.1f} Hz ({width} freq, {t0}-{t1} ms) contains {FREQS[i]:.1f} Hz "
                        f"(nearest to {h} Hz)" + ("  NARROW (1-2 frequencies)" if width <= 2 else ""))
    if not found:
        log("  none")

    (out / "itpc_55_300_report.txt").write_text("\n".join(lines) + "\n")
    return template, itc, test, stat, p_fdr


def mark_bands(fig):
    for ax in fig.axes:
        if ax.get_yscale() == "log":
            for f in (110, 145):
                ax.axhline(f, color="k", linewidth=0.6, linestyle=(0, (4, 2)))


def figures(out, template, test, stat, p_fdr):
    times = template.times[test]
    base = times <= BASELINE[1] + 1e-9
    fig = plt.figure(figsize=(panels.WIDTH, panels.SET_H))
    panels.draw_set(fig, 0, "", "u", times, template.freqs, stat - stat[..., base].mean(-1, keepdims=True), p_fdr < ALPHA)
    mark_bands(fig)
    fig.suptitle("Group statistic, ITPC 55-300 Hz (n_cycles = f/9), N = 9; dashed: 110 and 145 Hz", y=0.995)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"ITPC_55-300Hz_group_statistic.{ext}", dpi=300)

    t, f, d, _ = panels.grand_average(NAMES, fisher=True)
    fig = plt.figure(figsize=(panels.WIDTH, panels.SET_H))
    panels.draw_set(fig, 0, "", "z", t, f, d, None)
    mark_bands(fig)
    fig.suptitle("Grand-average ITPC (Fisher), 55-300 Hz (n_cycles = f/9), z-scored to -50-0 ms, N = 9; "
                 "dashed: 110 and 145 Hz", y=0.995)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"ITPC_55-300Hz_grand_average.{ext}", dpi=300)

    fig = band_profile(template.times, template.freqs, test, stat, p_fdr)
    ax = fig.axes[0]
    ax.set_xscale("log")
    ticks = [55, 70, 90, 110, 145, 200, 250, 300]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(x) for x in ticks])
    ax.minorticks_off()
    for x in (110, 145):
        ax.axvline(x, color="k", linewidth=0.6, linestyle=(0, (4, 2)))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"ITPC_55-300Hz_band_profile_OPM13.{ext}", dpi=300)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["compute", "stats", "report", "figures"])
    ap.add_argument("--participants", nargs="+", default=cfg.PARTICIPANTS)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    compute_log = compute(args.participants) if "compute" in args.steps else ["(not run in this call)"]
    res = None
    if "report" in args.steps:
        res = report(out, compute_log)
    elif "stats" in args.steps or "figures" in args.steps:
        template, itc, test, stat, p_fdr = stats()
        np.savez(out / "itpc_55_300_stats.npz", times=template.times[test], freqs=template.freqs, stat=stat,
                 p_fdr=p_fdr, channels=np.array(template.ch_names))
        res = (template, itc, test, stat, p_fdr)
    if "figures" in args.steps:
        template, itc, test, stat, p_fdr = res
        figures(out, template, test, stat, p_fdr)
