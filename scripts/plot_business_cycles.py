#!/usr/bin/env python3
"""Visualize business cycles from a single seed run: zoomed time series + ACF.

Usage:
    python plot_business_cycles.py diagnostics/run_seed<SEED>.csv [window_start_month] [window_months]

window_months defaults to 600 (50 years, as in the paper); e.g. 6000 shows the whole post-burn-in run.
"""
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

path = sys.argv[1]
window_start = int(sys.argv[2]) if len(sys.argv) > 2 else 1000

df = pd.read_csv(path)
monthly = df.iloc[20::21].reset_index(drop=True)
BURN_IN = 1000
post = monthly.iloc[BURN_IN:].reset_index(drop=True)

# default 600 = 50 years, matching the paper's own subperiod length
window_len = int(sys.argv[3]) if len(sys.argv) > 3 else 600
rel_start = window_start - BURN_IN
window = post.iloc[rel_start:rel_start + window_len]
lw = 1.5 if window_len <= 600 else 0.4   # thin lines so long windows stay readable

fig, axes = plt.subplots(3, 1, figsize=(12, 10))

axes[0].plot(window.index + BURN_IN, window['Employment'], lw=lw)
axes[0].set_title(f'Employment, months {window_start}-{window_start + len(window)} '
                  f'({len(window) // 12}-year window)')
axes[0].set_ylabel('Employed households')

axes[1].plot(window.index + BURN_IN, window['TotalInv'], color='tab:orange', lw=lw)
axes[1].set_title('Total Inventory, same window')
axes[1].set_ylabel('Inventory units')
axes[1].set_xlabel('month')

emp = post['Employment'] - post['Employment'].mean()
max_lag = 300
acf = [1.0] + [emp.autocorr(lag=k) for k in range(1, max_lag + 1)]
axes[2].stem(range(max_lag + 1), acf, markerfmt=' ')
axes[2].axhline(0, color='k', linewidth=0.5)
axes[2].set_title('Autocorrelation of Employment (full post-burn-in run)')
axes[2].set_xlabel('lag (months)')
axes[2].set_ylabel('ACF')

plt.tight_layout()
suffix = '' if window_len == 600 else f'_{window_len}m'   # don't overwrite the 50-year figure
out = path.replace('.csv', f'_cycles{suffix}.png')
plt.savefig(out, dpi=150)
print(f"Wrote {out}")

# first positive hump after the ACF has dipped below zero (a point higher than both neighbours
# is fooled by small wiggles, e.g. at the bottom of the first trough)
acf_arr = np.array(acf)
below = np.where(acf_arr < 0)[0]
above = np.where(acf_arr[below[0]:] > 0)[0] if len(below) else []
if len(above):
    start = below[0] + above[0]
    after = np.where(acf_arr[start:] < 0)[0]
    end = start + after[0] if len(after) else len(acf_arr)
    peak = int(start + np.argmax(acf_arr[start:end]))
    print(f"First ACF peak after lag 0 at lag = {peak} months (~{peak/12:.1f} years) -- rough cycle-period estimate")
else:
    print("No clear ACF peak found within max_lag -- try increasing max_lag in the script")
