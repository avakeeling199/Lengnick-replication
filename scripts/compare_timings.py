"""Compare LLM pricing speed across runs (e.g. Ollama vs vLLM at different concurrency).

For each run label it expects, in DIR:
    <label>_timings.csv   written by main.py --timings
    <label>_snap.csv      written by main.py --firm-snapshots (optional; adds per-call stats)

Usage:
    python scripts/compare_timings.py diagnostics/compare
    python scripts/compare_timings.py diagnostics/compare --baseline ollama_c12 --skip-months 1
    python scripts/compare_timings.py . --labels test_ollama test_v1 --skip-months 0
"""
import argparse
import glob
import os

import pandas as pd


def summarise(directory, label, skip_months):
    timings = pd.read_csv(os.path.join(directory, f"{label}_timings.csv"))
    # month 1 includes server warm-up / model loading, so it is dropped by default
    timings = timings[timings["month"] > skip_months]

    row = {
        "label": label,
        "months": len(timings),
        "pricing_s_per_month": timings["pricing_wall_s"].mean(),
        "other_s_per_month": timings["other_s"].mean(),
    }

    snap_path = os.path.join(directory, f"{label}_snap.csv")
    if os.path.exists(snap_path):
        snap = pd.read_csv(snap_path)
        OLD_PRICE_COLS = ("llm_ok", "llm_action", "llm_reasoning", "llm_elapsed",
                  "llm_input_inventory", "llm_input_demand")
        snap = snap.rename(columns={c: c.replace("llm_", "llm_pricing_", 1) for c in OLD_PRICE_COLS})
        snap = snap[snap["month"] > skip_months]
        if "llm_pricing_elapsed" in snap.columns:
            calls = snap["llm_pricing_elapsed"].dropna()
            row["calls"] = len(calls)
            row["call_s_median"] = calls.median()
            # the slowest call in a month holds up the whole month, so the tail matters
            row["call_s_p95"] = calls.quantile(0.95)
            row["call_s_max"] = calls.max()
            row["ok_rate"] = snap["llm_pricing_ok"].mean()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", help="folder containing the <label>_timings.csv files")
    parser.add_argument("--labels", nargs="+", default=None,
                        help="run labels to compare (default: every *_timings.csv in the folder)")
    parser.add_argument("--baseline", default=None,
                        help="label to compute speed-ups against (default: the first label)")
    parser.add_argument("--skip-months", type=int, default=1,
                        help="drop months <= this from the averages (default 1, i.e. skip warm-up month)")
    args = parser.parse_args()

    labels = args.labels
    if labels is None:
        files = sorted(glob.glob(os.path.join(args.directory, "*_timings.csv")))
        labels = [os.path.basename(f)[: -len("_timings.csv")] for f in files]
    if not labels:
        parser.error(f"no *_timings.csv files found in {args.directory}")

    table = pd.DataFrame([summarise(args.directory, l, args.skip_months) for l in labels])
    table = table.set_index("label")

    if (table["months"] == 0).any():
        empty = table.index[table["months"] == 0].tolist()
        print(f"warning: no months left after --skip-months {args.skip_months} for {empty}; "
              "try --skip-months 0\n")

    baseline = args.baseline or labels[0]
    if baseline not in table.index:
        parser.error(f"baseline {baseline!r} not among labels {labels}")
    table["speedup"] = table.loc[baseline, "pricing_s_per_month"] / table["pricing_s_per_month"]

    pd.set_option("display.width", 200)
    print(f"months skipped: <= {args.skip_months}   baseline: {baseline}\n")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
