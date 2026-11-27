"""
Concurrency test figure: how the time per month scales with the number of requests sent at once,
how much faster each GPU setup is, and where each request's time goes (vLLM's own measurements).

Reads diagnostics/benchmark/concurrency/[gh200_]<model>_kv<setting>/ written by
cluster/concurrency_test.sh (A100) and cluster/concurrency_test_GH200.sh; runs that are missing or
incomplete are skipped:
  c<N>.csv                  replay.py throughput results with N requests at once
  metrics_after_c<N>.txt    vLLM /metrics after that condition (counters add up over the job,
                            so each condition = this file minus the previous one)

  a. seconds per 100 requests (one simulated month) against requests at once, log scale
  b. seconds per month at 100 at once (the current setup), with the speed-up against the A100
  c. average time per request at 100 at once, split into queue / reading the prompt / writing the answer

Colour = GPU setting, marker = model.

Example:
  python scripts/benchmark/plot_concurrency.py
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyse import PALETTE, STYLE

LEVELS = [1, 10, 100, 200, 500]   # x-axis ticks; each run uses whichever of these it tested
SETTINGS = {"A100": "#52514e", "GH200": PALETTE[0], "GH200 + fp8 cache": PALETTE[6],
            "GH200, 2 API servers": PALETTE[3], "2× GH200": PALETTE[1]}
MODELS = {"gemma4_31b_q4": ("Gemma 4 31B", "o", "-"), "qwen38_27b-fp8": ("Qwen3.8 27B", "s", "--")}
# (folder, GPU setting, model key)
# (remove the # in front of a line to put that run back in the figure)
RUNS = [("gemma4_31b_q4_kvauto", "A100", "gemma4_31b_q4"),
        ("gh200_gemma4_31b_q4_kvauto", "GH200", "gemma4_31b_q4"),
        # ("gh200_gemma4_31b_q4_kvfp8", "GH200 + fp8 cache", "gemma4_31b_q4"),
        ("gh200_gemma4_31b_q4_kvauto_api2", "GH200, 2 API servers", "gemma4_31b_q4"),
        ("gh200x2_gemma4_31b_q4_kvauto", "2× GH200", "gemma4_31b_q4"),
        # ("qwen38_27b-fp8_kvauto", "A100", "qwen38_27b-fp8"),
        # ("gh200_qwen38_27b-fp8_kvauto", "GH200", "qwen38_27b-fp8"),
        # ("gh200_qwen38_27b-fp8_kvfp8", "GH200 + fp8 cache", "qwen38_27b-fp8"),
        ]
PHASES = [("request_queue_time_seconds_sum", "waiting in queue", "#b5b4ae"),
          ("request_prefill_time_seconds_sum", "reading the prompt", "#eda100"),
          ("request_decode_time_seconds_sum", "writing the answer", "#2a78d6")]
COUNT = "request_decode_time_seconds_count"


def read_metrics(path):
    """Sum each vLLM counter over its label sets: {'name': value}."""
    out = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"vllm:(\w+)(\{[^}]*\})?\s+([0-9.eE+-]+)$", line.strip())
            if m:
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
    return out


def load(folder):
    """One row per concurrency level: s per 100 requests and seconds per request in each phase."""
    rows, prev = [], {}
    tested = sorted(int(f[1:-4]) for f in os.listdir(folder) if re.fullmatch(r"c\d+\.csv", f))
    for c in tested:   # in the order the job ran them, so metric differences line up
        cur = read_metrics(os.path.join(folder, f"metrics_after_c{c}.txt"))
        diff = {k: cur.get(k, 0) - prev.get(k, 0) for k in cur}
        prev = cur
        t = pd.read_csv(os.path.join(folder, f"c{c}.csv"))
        # median month, so a one-off warm-up month (first batch on a fresh server) doesn't count
        months = t.groupby("month").agg(wall=("month_wall_s", "first"), n=("prompt_id", "size"))
        row = {"conc": c, "s_per_100": (months.wall / months.n).median() * 100}
        for key, label, _ in PHASES:
            row[label] = diff[key] / diff[COUNT]
        rows.append(row)
    return pd.DataFrame(rows).set_index("conc")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="diagnostics/benchmark/concurrency")
    p.add_argument("--out", default="diagnostics/benchmark/analysis/concurrency.pdf")
    args = p.parse_args()

    runs = []
    for folder, setting, model in RUNS:
        path = os.path.join(args.root, folder)
        if not os.path.exists(os.path.join(path, "metrics_after_c500.txt")):
            print(f"skipping {folder}: missing or incomplete")
            continue
        runs.append((setting, model, load(path)))
    a100 = {model: df.s_per_100[100] for setting, model, df in runs if setting == "A100"}

    with plt.rc_context(STYLE):
        fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(16, 5),
                                               gridspec_kw={"width_ratios": [1.1, 1, 1]})

        # a. scaling on a log scale: equal vertical gaps = equal speed-up factors
        for setting, model, df in runs:
            name, marker, style = MODELS[model]
            ax_a.plot(df.index, df.s_per_100, marker=marker, ls=style, color=SETTINGS[setting],
                      label=f"{name}, {setting}")
        ax_a.set_xscale("log")
        ax_a.set_yscale("log")
        ax_a.set_xticks(LEVELS, [str(c) for c in LEVELS])
        yt = [2, 5, 10, 20, 50, 100, 200]
        ax_a.set_yticks(yt, [str(y) for y in yt])
        ax_a.minorticks_off()
        ax_a.set_xlabel("Requests sent at once, log scale (100 = current, 500 = five simulations)")
        ax_a.set_ylabel("Seconds per month (100 requests), log scale")
        ax_a.set_title("a. Scaling with requests at once", loc="left")
        ax_a.legend(fontsize=8)

        # b. the headline: seconds per month at 100 at once, with speed-up against the A100
        labels = [f"{MODELS[m][0]}\n{s}" for s, m, _ in runs]
        vals = [df.s_per_100[100] for *_, df in runs]
        y = np.arange(len(runs))
        ax_b.barh(y, vals, color=[SETTINGS[s] for s, *_ in runs], height=0.65)
        for yi, (setting, model, df), v in zip(y, runs, vals):
            speedup = f"  ({a100[model] / v:.1f}× faster)" if setting != "A100" and model in a100 else ""
            ax_b.text(v + 0.3, yi, f"{v:.1f} s{speedup}", va="center", fontsize=8.5, color="#0b0b0b")
        ax_b.set_yticks(y, labels, fontsize=8.5)
        ax_b.invert_yaxis()
        ax_b.set_xlim(0, max(vals) * 1.7)
        ax_b.set_xlabel("Seconds per month at 100 requests at once")
        ax_b.set_title("b. Time per month, 100 requests at once", loc="left")

        # c. where each request's time goes at 100 at once
        left = np.zeros(len(runs))
        for _, label, colour in PHASES:
            v = np.array([df.loc[100, label] for *_, df in runs])
            ax_c.barh(y, v, left=left, color=colour, height=0.65, label=label)
            left += v
        ax_c.set_yticks(y, labels, fontsize=8.5)
        ax_c.invert_yaxis()
        ax_c.set_xlabel("Seconds per request (average), 100 at once")
        ax_c.set_title("c. Where each request's time goes", loc="left")
        ax_c.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)

        fig.tight_layout()
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        fig.savefig(args.out, bbox_inches="tight")
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
