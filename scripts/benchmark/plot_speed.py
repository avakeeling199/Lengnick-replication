"""
Time profiling figure: how long each model takes per simulated month.

  a. Prompt-replay benchmark: seconds per month (100 firms' requests, 100 at once, one A100 80GB)
     for every model and prompt variant, from analysis/prompts/prompt_comparison.csv.
  b. Full simulations: seconds per month measured by the model's own timings (--timings),
     including Llama 3.3 70B served by Ollama vs vLLM.

Example:
  python scripts/benchmark/plot_speed.py
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyse import PALETTE, STYLE

MODEL_NAMES = {"qwen3_30b_a3b": "Qwen3 30B-A3B (MoE, FP8)", "qwen35_9b": "Qwen3.5 9B",
               "qwen3_32b_awq": "Qwen3 32B (AWQ)", "gemma4_31b_q4": "Gemma 4 31B (int4)",
               "qwen38_27b-fp8": "Qwen3.8 27B (FP8)", "llama70b": "Llama 3.3 70B (AWQ)"}
PROMPTS = [("strict", "strict (~770 tokens)"), ("rule_context", "rule as context (~460)"),
           ("goal_state", "goal + state (~350)")]
PROMPT_COLOURS = {"strict": PALETTE[0], "rule_context": PALETTE[3], "goal_state": PALETTE[6]}

# full simulations: (label, timings.csv, months to skip as start-up)
SIM_RUNS = [
    ("Gemma 4 31B, vLLM, goal + state", "diagnostics/sim/goal_state/gemma4_31b_q4_seed33_m7000_noband/timings.csv"),
    ("Qwen3.8 27B, vLLM, goal + state", "diagnostics/sim/goal_state/qwen38_27b-fp8_seed33_m7000_noband/timings.csv"),
    ("Llama 3.3 70B, vLLM, strict", "diagnostics/compare/vllm_60m/vllm_60m_timings.csv"),
    ("Llama 3.3 70B, Ollama, strict", "diagnostics/compare/ollama_60m_timings.csv"),
]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--comparison", default="diagnostics/benchmark/analysis/prompts/prompt_comparison.csv")
    p.add_argument("--out", default="diagnostics/benchmark/analysis/speed_profile.pdf")
    args = p.parse_args()

    bench = pd.read_csv(args.comparison).pivot(index="model", columns="prompt", values="s_per_month")
    bench = bench.loc[[m for m in MODEL_NAMES if m in bench.index]]

    sims = []
    for label, path in SIM_RUNS:
        if os.path.exists(path):
            t = pd.read_csv(path)
            sims.append((label, t.month_wall_s.mean(), t.pricing_wall_s.mean(), len(t)))

    with plt.rc_context(STYLE):
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.4, 1]})

        # a. benchmark, grouped horizontal bars
        y = np.arange(len(bench))
        h = 0.27
        for i, (prompt, plabel) in enumerate(PROMPTS):
            vals = bench[prompt].values
            ax_a.barh(y + (i - 1) * h, vals, height=h, color=PROMPT_COLOURS[prompt], label=plabel)
            if prompt == "goal_state":   # label the prompt used for the long runs with 7,000-month hours
                for yi, v in zip(y, vals):
                    ax_a.text(v + 0.6, yi + h, f"{v:.1f} s  (~{v * 7000 / 3600:.0f} h / 7,000 m)",
                              va="center", fontsize=8, color="#52514e")
        ax_a.set_yticks(y, [MODEL_NAMES[m] for m in bench.index])
        ax_a.invert_yaxis()
        ax_a.set_xlabel("Seconds per simulated month (100 firms)")
        ax_a.set_title("a. Prompt-replay benchmark (1× A100 80GB)", loc="left")
        ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, title="Prompt")
        ax_a.set_xlim(0, bench.values.max() * 1.5)

        # b. full simulations; the share of each month spent waiting for the LLM goes in the label
        yb = np.arange(len(sims))
        total = [s[1] for s in sims]
        ax_b.barh(yb, total, height=0.6, color=PALETTE[6])
        for yi, (label, tot, llm, n) in zip(yb, sims):
            ax_b.text(tot + 2, yi, f"{tot:.0f} s  ({n:,} months, {100 * llm / tot:.0f}% LLM)",
                      va="center", fontsize=8, color="#52514e")
        ax_b.set_yticks(yb, [s[0] for s in sims])
        ax_b.invert_yaxis()
        ax_b.set_xlabel("Seconds per simulated month (mean over run)")
        ax_b.set_title("b. Full simulations (1× A100 80GB)", loc="left")
        ax_b.set_xlim(0, max(total) * 2.0)

        fig.tight_layout()
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        fig.savefig(args.out, bbox_inches="tight")
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
