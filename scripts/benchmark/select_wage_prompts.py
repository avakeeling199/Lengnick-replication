"""
Select the fixed wage prompt sets for the replay benchmark.

Reads a wage prompt log written by `main.py --wage-prompt-log` (recorded with the
'info' wage prompt) and writes the SAME situations in each wage prompt variant:
  <out-root>/wage_info/          the recorded prompts, unchanged
  <out-root>/wage_default/       the same situations rebuilt with the default wage prompt
  <out-root>/wage_rule_context/  ... with the rule_context wage prompt
  <out-root>/wage_strict/        ... with the strict wage prompt
Each folder gets quality_set.jsonl, throughput_set.jsonl, strata_counts.csv, selection_meta.json.

Why the info log: the default prompt needs only wage, vacancy and months without a
vacancy, which the log stores, so it can be rebuilt. The info prompt needs profit,
reserve etc., which the log does not store, so it cannot be rebuilt from a default log.

Example:
  python scripts/benchmark/select_wage_prompts.py \
      --input diagnostics/sim/goal_state/gemma4_31b_q4_seed33_m60_band_wage_info_gh200/wage_prompts.jsonl \
      --out-root diagnostics/benchmark/prompt_sets
"""
import argparse
import json
import os
import sys

import pandas as pd

# repo root, for src.*; this script's own folder is already on sys.path, for select_prompts
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)
from src.config import PARAMS
from src.llm.prompts import WAGE_PROMPT_BUILDERS
from select_prompts import STARTUP_LAST_MONTH, allocate, file_sha256, parse_month_range

GAMMA = PARAMS["gamma"]  # the rule cuts the wage after this many months without a vacancy (24)
# prompts that need only wage, vacancy and months without a vacancy, so can be rebuilt from the log
# (goal_state is the same prompt as default, so it is not written twice)
REBUILT_VARIANTS = ["default", "rule_context", "strict"]


def label_situations(df):
    """Add prompt_id, phase, the rule's answer ('expected') and the stratum."""
    df = df.copy()
    df["prompt_id"] = df.apply(lambda r: f"m{int(r.month):03d}_f{int(r.firm_id)}", axis=1)
    df["phase"] = df["month"].le(STARTUP_LAST_MONTH).map({True: "startup", False: "steady"})

    # what the Lengnick wage rule does (src/agents.py Firm.set_wages)
    df["expected"] = "hold"
    df.loc[df["months_full"] >= GAMMA, "expected"] = "lower"
    df.loc[df["open_position"], "expected"] = "raise"   # a vacancy wins, as in the rule

    df["stratum"] = df["phase"] + "|" + df["expected"]
    df["max_change_frac"] = 0.5   # what main.py --wage-max-change used; replay.py reads it
    return df


def with_prompt(df, builder, name):
    """Same rows, with the user message rebuilt from another wage prompt."""
    out = df.copy()
    def rebuild(r):
        msgs = [dict(m) for m in r["messages"]]
        msgs[-1]["content"] = builder(r["w_f"], r["open_position"], r["months_full"])
        return msgs
    out["messages"] = out.apply(rebuild, axis=1)
    out["prompt_variant"] = name
    return out


def write_set(folder, quality, throughput, counts, meta):
    os.makedirs(folder, exist_ok=True)
    quality.to_json(os.path.join(folder, "quality_set.jsonl"), orient="records", lines=True)
    throughput.to_json(os.path.join(folder, "throughput_set.jsonl"), orient="records", lines=True)
    counts.to_csv(os.path.join(folder, "strata_counts.csv"))
    with open(os.path.join(folder, "selection_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {folder}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="wage prompt log .jsonl recorded with the info prompt")
    p.add_argument("--out-root", required=True, help="writes <out-root>/wage_<variant> for info and each rebuilt variant")
    p.add_argument("--n-quality", type=int, default=200)
    p.add_argument("--throughput-months", default="30-39")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    df = pd.read_json(args.input, lines=True)
    if (df["prompt_variant"] != "info").any():
        sys.exit("input must be recorded with --wage-prompt-variant info (see docstring)")
    df = label_situations(df)
    n_firms = df["firm_id"].nunique()
    print(f"read {len(df)} prompts, months {df.month.min()}-{df.month.max()}, {n_firms} firms")

    # quality set: as even as possible across phase x rule answer
    available = df["stratum"].value_counts().sort_index()
    quota = allocate(available, args.n_quality)
    parts = [df[df["stratum"] == s].sample(n=int(k), random_state=args.seed)
             for s, k in quota.items() if k > 0]
    quality = pd.concat(parts).sort_values(["month", "firm_id"])
    counts = pd.DataFrame({"available": available, "selected": quota})
    counts.index.name = "stratum"
    print("\nprompts per situation (phase|rule answer):")
    print(counts.to_string())

    # throughput set: every prompt from a block of months, as the simulation sends them
    lo, hi = parse_month_range(args.throughput_months)
    throughput = df[df["month"].between(lo, hi)].sort_values(["month", "firm_id"])
    print(f"\nquality set: {len(quality)} prompts, throughput set: {len(throughput)} (months {lo}-{hi})\n")

    meta = {"input": os.path.abspath(args.input), "input_sha256": file_sha256(args.input),
            "args": vars(args), "startup_last_month": STARTUP_LAST_MONTH, "gamma": GAMMA,
            "n_quality": len(quality), "n_throughput": len(throughput)}
    write_set(os.path.join(args.out_root, "wage_info"), quality, throughput, counts,
              {**meta, "prompt_variant": "info"})
    for name in REBUILT_VARIANTS:
        b = WAGE_PROMPT_BUILDERS[name]
        write_set(os.path.join(args.out_root, f"wage_{name}"), with_prompt(quality, b, name),
                  with_prompt(throughput, b, name), counts, {**meta, "prompt_variant": name})


if __name__ == "__main__":
    main()
