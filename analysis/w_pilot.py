"""Window-length pilot: window means and their spread across ABM seeds.

Reports only. It does NOT choose a burn-in B or a window length W.

Input layout (written by cluster/pilot_array.sh, one folder per run):
    <runs-dir>/<model>_seed<a>_m<months>_<...>_s<s>[_<suffix>]/run.csv
                                                              /timings.csv
run.csv has one row per DAY: row r = model state after day r (r = 0..21*months-1;
the collect at the start of step r+1). A month is 21 days, so month k ends on
day 21k. On row 21k:
  * Employment is month k's (it only changes at the start of a month), and
  * UnsatisfiedDemandPct is month k's (it is updated at the end of day 21k).
We therefore take rows 21k for k = 1 .. months-1. Month `months` is dropped
because day 21*months is never written (the final collect would happen at a
step that does not run). So T = months - 1 (999 for the pilot).

Definitions (months t are numbered 1..T):
    Ybar_{m,a,s}(W) = (1/W) * sum_{t=B+1}^{B+W} Y_{m,a,s,t}
    s_Y(W)          = sample SD (ddof=1) of Ybar_{m,a,1}(W) over ABM seeds a,
                      computed separately for each (model, output, B, W).
"""
import argparse
import fnmatch
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DAYS_PER_MONTH = 21
OUTPUTS = ["Unemployment", "UnsatisfiedDemandPct"]
RUN_COLUMNS = ["Employment", "AvgPrice", "AvgWage", "TotalInv", "PriceStd", "WageStd",
               "InvStd", "NumOpenPositions", "HHLiquidity", "FirmLiquidity",
               "UnsatisfiedDemandPct"]

# expected design of the pilot: every model has ABM seeds 1-5 and sampling seed 1
EXPECTED_ABM_SEEDS = {1, 2, 3, 4, 5}
EXPECTED_SAMP_SEEDS = {1}
EXPECTED_N_MODELS = 2

# e.g. gemma4_31b_q4_seed1_m1000_noband_both_info_s1_gh200
RUN_NAME_RE = re.compile(
    r"^(?P<model>.+?)_seed(?P<abm_seed>\d+)_m(?P<months>\d+)_(?:.+_)?s(?P<samp_seed>\d+)(?:_[A-Za-z0-9]+)?$")


class ValidationError(Exception):
    pass


# ---------------------------------------------------------------- 1. load + validate

def parse_run_name(name):
    """Folder name -> dict(model, abm_seed, samp_seed, months). Raises if it doesn't match."""
    m = RUN_NAME_RE.match(name)
    if m is None:
        raise ValidationError(
            f"run folder name {name!r} does not match "
            "'<model>_seed<a>_m<months>_..._s<s>[_suffix]'")
    return {"model": m["model"], "abm_seed": int(m["abm_seed"]),
            "samp_seed": int(m["samp_seed"]), "months": int(m["months"])}


def daily_to_monthly(daily, months, H, label=""):
    """Validate one daily run.csv frame and return the monthly frame (index = month 1..T).

    Adds Unemployment = H - Employment.
    """
    where = f"[{label}] " if label else ""
    missing = [c for c in RUN_COLUMNS if c not in daily.columns]
    if missing:
        raise ValidationError(f"{where}missing columns: {missing}")
    if daily[RUN_COLUMNS].isna().any().any():
        bad = daily[RUN_COLUMNS].isna().sum()
        raise ValidationError(f"{where}NaNs found: {bad[bad > 0].to_dict()}")
    idx = daily.index.to_numpy()
    if not np.issubdtype(idx.dtype, np.integer):
        raise ValidationError(f"{where}index is not integer (dtype {idx.dtype})")
    if not (np.diff(idx) == 1).all() or idx[0] != 0:
        gaps = np.flatnonzero(np.diff(idx) != 1)
        first = f"after day {idx[gaps[0]]}" if len(gaps) else f"first index is {idx[0]}"
        raise ValidationError(
            f"{where}day index is not 0,1,2,... without gaps ({first}); a day/month is missing")
    expected_rows = DAYS_PER_MONTH * months
    if len(daily) != expected_rows:
        raise ValidationError(
            f"{where}{len(daily)} daily rows, expected {DAYS_PER_MONTH} x {months} months = "
            f"{expected_rows} (run incomplete, or the index is not days)")
    if ((daily["Employment"] < 0) | (daily["Employment"] > H)).any():
        raise ValidationError(f"{where}Employment outside [0, H={H}]; is --H right?")

    T = months - 1
    rows = DAYS_PER_MONTH * np.arange(1, T + 1)          # row 21k = end of month k
    monthly = daily.iloc[rows].copy()
    monthly.index = pd.RangeIndex(1, T + 1, name="month")
    monthly["Unemployment"] = H - monthly["Employment"]  # 2. derive
    return monthly


def load_runs(runs_dir, pattern, H):
    """Return (runs, timings): runs is a list of dicts with keys model/abm_seed/samp_seed/monthly."""
    if not os.path.isdir(runs_dir):
        raise ValidationError(f"runs dir not found: {runs_dir}")
    names = sorted(n for n in os.listdir(runs_dir)
                   if fnmatch.fnmatch(n, pattern) and os.path.isdir(os.path.join(runs_dir, n)))
    if not names:
        raise ValidationError(f"no run folders in {runs_dir} match {pattern!r}")

    runs, timings = [], []
    for name in names:
        meta = parse_run_name(name)
        folder = os.path.join(runs_dir, name)
        run_csv = os.path.join(folder, "run.csv")
        if not os.path.isfile(run_csv):
            raise ValidationError(f"[{name}] no run.csv")
        daily = pd.read_csv(run_csv, index_col=0)
        meta["monthly"] = daily_to_monthly(daily, meta["months"], H, label=name)
        runs.append(meta)

        t_csv = os.path.join(folder, "timings.csv")
        if not os.path.isfile(t_csv):
            raise ValidationError(f"[{name}] no timings.csv")
        t = pd.read_csv(t_csv)
        if sorted(t["month"]) != list(range(1, meta["months"] + 1)):
            raise ValidationError(f"[{name}] timings.csv months are not 1..{meta['months']}")
        timings.append({k: meta[k] for k in ("model", "abm_seed", "samp_seed")} | {"t": t})

    check_design(runs)
    return runs, timings


def check_design(runs):
    """All expected (model, abm_seed, samp_seed) present exactly once; equal length T."""
    keys = [(r["model"], r["abm_seed"], r["samp_seed"]) for r in runs]
    dupes = {k for k in keys if keys.count(k) > 1}
    if dupes:
        raise ValidationError(f"duplicate runs: {sorted(dupes)}")
    models = sorted({k[0] for k in keys})
    if len(models) != EXPECTED_N_MODELS:
        raise ValidationError(f"expected {EXPECTED_N_MODELS} models, found {models}")
    for model in models:
        a = {k[1] for k in keys if k[0] == model}
        s = {k[2] for k in keys if k[0] == model}
        if a != EXPECTED_ABM_SEEDS or s != EXPECTED_SAMP_SEEDS:
            raise ValidationError(
                f"{model}: ABM seeds {sorted(a)} (expected {sorted(EXPECTED_ABM_SEEDS)}), "
                f"sampling seeds {sorted(s)} (expected {sorted(EXPECTED_SAMP_SEEDS)})")
    lengths = {len(r["monthly"]) for r in runs}
    if len(lengths) != 1:
        raise ValidationError(f"runs have unequal length T: {sorted(lengths)}")


# ---------------------------------------------------------------- 3. window means

def window_means(y, B, Ws):
    """Ybar(W) = mean of y over months B+1..B+W, for each W in Ws.

    y holds months 1..T as y[0..T-1]. Uses cumulative sums: c[t] = y_1 + ... + y_t.
    """
    y = np.asarray(y, dtype=float)
    Ws = np.asarray(Ws, dtype=int)
    if B < 0 or (Ws < 1).any() or (B + Ws > len(y)).any():
        raise ValueError(f"need 1 <= W and B + W <= T={len(y)} (B={B}, W max={Ws.max()})")
    c = np.concatenate([[0.0], np.cumsum(y)])
    return (c[B + Ws] - c[B]) / Ws


def w_grid(T, B, w_step):
    """W = w_step, 2*w_step, ..., up to T - B."""
    return np.arange(w_step, T - B + 1, w_step)


# ---------------------------------------------------------------- 4. spread

def spread(per_seed_means):
    """s_Y(W): rows = ABM seeds, columns = W. Sample SD over seeds (divisor n_A - 1)."""
    x = np.asarray(per_seed_means, dtype=float)
    n_A = x.shape[0]
    if n_A < 2:
        raise ValueError("need at least 2 seeds for s_Y")
    mean = x.mean(axis=0)
    return np.sqrt(((x - mean) ** 2).sum(axis=0) / (n_A - 1)), mean


def tidy_table(runs, burnins, w_step):
    """5. One row per (model, output, B, W)."""
    T = len(runs[0]["monthly"])
    rows = []
    for model in sorted({r["model"] for r in runs}):
        mruns = sorted((r for r in runs if r["model"] == model and r["samp_seed"] == 1),
                       key=lambda r: r["abm_seed"])
        for output in OUTPUTS:
            for B in burnins:
                Ws = w_grid(T, B, w_step)
                if len(Ws) == 0:
                    print(f"warning: B={B} leaves fewer than {w_step} months (T={T}); skipped",
                          file=sys.stderr)
                    continue
                per_seed = np.vstack([window_means(r["monthly"][output].to_numpy(), B, Ws)
                                      for r in mruns])
                s_Y, mean = spread(per_seed)
                for W, mu, s in zip(Ws, mean, s_Y):
                    rows.append({"model": model, "output": output, "B": B, "W": int(W),
                                 "n_seeds": len(mruns), "mean_of_window_means": mu, "s_Y": s})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 6. timings

def timings_table(timings):
    rows = []
    for t in timings:
        wall = t["t"]["month_wall_s"]
        rows.append({"model": t["model"], "abm_seed": t["abm_seed"], "samp_seed": t["samp_seed"],
                     "n_months": len(wall), "mean_s_per_month": wall.mean(),
                     "total_hours": wall.sum() / 3600})
    return pd.DataFrame(rows).sort_values(["model", "abm_seed", "samp_seed"]).reset_index(drop=True)


# ---------------------------------------------------------------- 7. figures

SEED_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # categorical slots 1-5
B_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
YLABEL = {"Unemployment": "unemployed households", "UnsatisfiedDemandPct": "unsatisfied demand (%)"}


def _style(ax):
    ax.grid(True, color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _save(fig, out_dir, stem):
    paths = []
    for ext in ("png", "pdf"):
        p = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(p, dpi=150, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def plot_raw(runs, burnins, out_dir):
    models = sorted({r["model"] for r in runs})
    fig, axes = plt.subplots(len(models), len(OUTPUTS), figsize=(12, 3.4 * len(models)),
                             sharex=True, squeeze=False)
    for i, model in enumerate(models):
        mruns = sorted((r for r in runs if r["model"] == model), key=lambda r: r["abm_seed"])
        for j, output in enumerate(OUTPUTS):
            ax = axes[i, j]
            for k, r in enumerate(mruns):
                y = r["monthly"][output]
                ax.plot(y.index, y.to_numpy(), color=SEED_COLORS[k % len(SEED_COLORS)],
                        linewidth=0.8, alpha=0.85, label=f"ABM seed {r['abm_seed']}")
            for B in burnins:
                ax.axvline(B, color="#555555", linestyle="--", linewidth=1)
                ax.annotate(f"B={B}", (B, 1), xycoords=("data", "axes fraction"),
                            xytext=(3, -3), textcoords="offset points", va="top",
                            fontsize=8, color="#555555")
            ax.set_title(f"{model}: {output}", fontsize=10)
            ax.set_ylabel(YLABEL[output])
            _style(ax)
            if i == len(models) - 1:
                ax.set_xlabel("month")
    axes[0, -1].legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    return _save(fig, out_dir, "raw_series")


def plot_sY(tidy, thresholds, out_dir):
    models = sorted(tidy["model"].unique())
    burnins = sorted(tidy["B"].unique())
    fig, axes = plt.subplots(len(models), len(OUTPUTS), figsize=(12, 3.4 * len(models)),
                             squeeze=False)
    for i, model in enumerate(models):
        for j, output in enumerate(OUTPUTS):
            ax = axes[i, j]
            for k, B in enumerate(burnins):
                d = tidy[(tidy.model == model) & (tidy.output == output) & (tidy.B == B)]
                ax.plot(d["W"], d["s_Y"], color=B_COLORS[k % len(B_COLORS)], linewidth=2,
                        marker="o", markersize=4, label=f"B={B}")
            if output in thresholds:
                ax.axhline(thresholds[output], color="#333333", linestyle=":", linewidth=1.2,
                           label=f"threshold {thresholds[output]:g}")
            ax.set_title(f"{model}: {output}", fontsize=10)
            ax.set_ylabel(f"s_Y ({YLABEL[output]})")
            ax.set_xlabel("window length W (months)")
            ax.set_ylim(bottom=0)
            _style(ax)
            ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return _save(fig, out_dir, "sY_vs_W")


def parse_thresholds(items):
    """['0.5'] -> same threshold on every output; ['Unemployment=10', ...] -> per output."""
    out = {}
    for item in items or []:
        if "=" in item:
            name, val = item.split("=", 1)
            if name not in OUTPUTS:
                raise SystemExit(f"--threshold: unknown output {name!r}; choose from {OUTPUTS}")
            out[name] = float(val)
        else:
            out.update({o: float(item) for o in OUTPUTS})
    return out


# ---------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", required=True, help="folder holding one subfolder per run")
    p.add_argument("--glob", default="*_m1000_noband_both_info_s1_gh200",
                   help="which run folders in --runs-dir to use (default: the w-pilot runs)")
    p.add_argument("--H", type=int, default=1000, help="number of households")
    p.add_argument("--burnins", type=int, nargs="+", default=[250, 500])
    p.add_argument("--w-step", type=int, default=50)
    p.add_argument("--threshold", nargs="*", default=None,
                   help="optional horizontal line on the s_Y plot: one number for all outputs, "
                        "or OUTPUT=value per output (outputs have different units)")
    p.add_argument("--out", required=True, help="output folder (created)")
    args = p.parse_args(argv)

    try:
        runs, timings = load_runs(args.runs_dir, args.glob, args.H)
    except ValidationError as e:
        sys.exit(f"VALIDATION FAILED: {e}")
    os.makedirs(args.out, exist_ok=True)

    T = len(runs[0]["monthly"])
    print(f"loaded {len(runs)} runs, T = {T} months each (daily rows 21k, k=1..{T}), H = {args.H}")

    tidy = tidy_table(runs, args.burnins, args.w_step)
    tidy_path = os.path.join(args.out, "window_spread.csv")
    tidy.to_csv(tidy_path, index=False)

    tt = timings_table(timings)
    tt_path = os.path.join(args.out, "timings_summary.csv")
    tt.to_csv(tt_path, index=False)

    figs = plot_raw(runs, args.burnins, args.out)
    figs += plot_sY(tidy, parse_thresholds(args.threshold), args.out)

    with pd.option_context("display.width", 120, "display.max_columns", 20):
        print("\ntimings:\n", tt.to_string(index=False, float_format="%.2f"))
        print(f"\n{tidy_path} (first rows):\n", tidy.head(12).to_string(index=False))
    print(f"\nwrote {tidy_path}\nwrote {tt_path}")
    for f in figs:
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
