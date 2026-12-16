"""
Business cycles of several runs on shared axes: the plot_business_cycles.py panels, one colour per run.

  a. employment in a 50-year window (one panel per run, same y axis)
  b. total inventory in the same window (one panel per run, same y axis)
  c. autocorrelation of employment over the whole post-burn-in run, all runs overlaid,
     with each run's first peak (a rough cycle length) marked

Labels and colours follow plot_sims.py, so each run looks the same in both figures.

Example:
  python scripts/compare_business_cycles.py diagnostics/sim/rule/rule_seed33_m7000 \
      diagnostics/sim/goal_state/gemma4_31b_q4_seed33_m7000_noband --start 1000 --months 600
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from plot_sims import RULE_COLOUR, run_info  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "benchmark"))
from analyse import MODEL_COLOURS, PALETTE, STYLE  # noqa: E402


def first_peak(acf):
    """Lag of the first positive hump after the ACF has dipped below zero: a rough cycle length.

    Looking for the first point higher than both neighbours is fooled by small wiggles
    (e.g. at the bottom of the first trough), so instead: find where the ACF first goes below
    zero, then where it comes back above, and take the highest point before it drops again.
    """
    acf = np.asarray(acf)
    below = np.where(acf < 0)[0]
    if len(below) == 0:
        return None
    above = np.where(acf[below[0]:] > 0)[0]
    if len(above) == 0:
        return None
    start = below[0] + above[0]
    after = np.where(acf[start:] < 0)[0]
    end = start + after[0] if len(after) else len(acf)
    return int(start + np.argmax(acf[start:end]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+")
    p.add_argument("--burn-in", type=int, default=1000)
    p.add_argument("--start", type=int, default=1000, help="first month of the time-series window")
    p.add_argument("--months", type=int, default=600, help="window length (600 = 50 years, as in the paper)")
    p.add_argument("--max-lag", type=int, default=300)
    p.add_argument("--out", default="diagnostics/sim/figures/business_cycles_compare.pdf")
    args = p.parse_args()

    runs, used = [], set()
    for folder in args.folders:
        model, _, label = run_info(folder)
        colour = RULE_COLOUR if model == "rule" else MODEL_COLOURS.get(model)
        if colour in used:   # same rule as plot_sims.py: repeated models get their own colour
            spare = [c for c in PALETTE if c not in used]
            colour = min(spare, key=lambda c: c in MODEL_COLOURS.values())
        used.add(colour)
        # run.csv has one row per day: keep the last day of each month, months numbered from 1
        run = pd.read_csv(os.path.join(folder, "run.csv"), index_col=0).iloc[20::21]
        run.index = range(1, len(run) + 1)
        post = run.loc[args.burn_in + 1:]
        emp = post.Employment - post.Employment.mean()
        acf = np.array([1.0] + [emp.autocorr(lag=k) for k in range(1, args.max_lag + 1)])
        window = run.loc[args.start + 1:args.start + args.months]
        runs.append((label, colour, window, acf))
        peak = first_peak(acf)
        print(f"{label}: first ACF peak at {peak} months" if peak else f"{label}: no ACF peak")

    n = len(runs)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(13, 2.0 * n + 3.5))
        grid = fig.add_gridspec(n + 1, 2, height_ratios=[1] * n + [1.6], hspace=0.45, wspace=0.12)
        emp_axes = [fig.add_subplot(grid[i, 0]) for i in range(n)]
        inv_axes = [fig.add_subplot(grid[i, 1]) for i in range(n)]
        ax_acf = fig.add_subplot(grid[n, :])

        for i, (label, colour, window, acf) in enumerate(runs):
            emp_axes[i].plot(window.index, window.Employment, color=colour, lw=1)
            inv_axes[i].plot(window.index, window.TotalInv, color=colour, lw=1)
            emp_axes[i].set_title(label, loc="left", fontsize=10, color=colour)
            ax_acf.plot(range(len(acf)), acf, color=colour, lw=1.4, label=label)
            peak = first_peak(acf)
            if peak:
                ax_acf.plot(peak, acf[peak], "o", color=colour, ms=6)
        for axes in (emp_axes, inv_axes):
            lo = min(a.get_ylim()[0] for a in axes)
            hi = max(a.get_ylim()[1] for a in axes)
            for a in axes:
                a.set_ylim(lo, hi)
                if a is not axes[-1]:
                    a.tick_params(labelbottom=False)
        emp_axes[0].text(0, 1.35, f"a. Employment, months {args.start + 1}–{args.start + args.months}",
                         transform=emp_axes[0].transAxes, fontweight="bold")
        inv_axes[0].text(0, 1.35, "b. Total inventory, same window",
                         transform=inv_axes[0].transAxes, fontweight="bold")
        emp_axes[-1].set_xlabel("Month")
        inv_axes[-1].set_xlabel("Month")
        ax_acf.axhline(0, color="#0b0b0b", lw=0.6)
        ax_acf.set_xlim(0, args.max_lag)
        ax_acf.set_xlabel("Lag (months)")
        ax_acf.set_ylabel("Autocorrelation")
        ax_acf.set_title("c. Autocorrelation of employment, whole post-burn-in run (dot = first peak)",
                         loc="left", fontweight="bold")
        ax_acf.legend(fontsize=8, ncol=2)

        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        fig.savefig(args.out, bbox_inches="tight")
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
