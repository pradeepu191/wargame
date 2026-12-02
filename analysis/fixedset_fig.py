"""The fixed-set identity gap (analysis/fixedset.py).  Left: the ten largest makers' share of the
touch fills of takers typed benign and toxic, set and labels fixed before the cutoff, scored
after it.  Middle: the gap by week after the cutoff, 95% intervals.  Right: across makers, the
markout a maker earned before the cutoff against the share of toxic flow it takes after it.
    python analysis/fixedset_fig.py [--results results/live_2026_10]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA, RED, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#e34948", "#9a9890"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
COL = {"BTC": BLUE, "ETH": ORANGE, "SOL": AQUA, "HYPE": RED}
COINS = ["BTC", "ETH", "SOL", "HYPE"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/live_2026_10")
    ap.add_argument("--out", default="fig_fixedset")
    ap.add_argument("--cutoff", default="2026-11-03")
    args = ap.parse_args()
    res = Path(args.results)
    w = pd.read_csv(res / "fixedset_week.csv")
    w = w[w["set"] == "fixed_before_cutoff"]
    m = pd.read_csv(res / "fixedset_makers.csv")
    s = pd.read_csv(res / "fixedset_summary.csv").set_index("coin")
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(12.5, 3.6), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1, 1.05]})
    a = w[w.week == -1].set_index("coin").loc[COINS]
    x = np.arange(len(COINS)); wd = 0.36
    ax.bar(x - wd / 2, a.benign_top_share, wd, color=BLUE, edgecolor="white", label="takers typed benign before the cutoff")
    ax.bar(x + wd / 2, a.toxic_top_share, wd, color=RED, edgecolor="white", label="takers typed toxic before the cutoff")
    for xi, (b, t, r) in enumerate(zip(a.benign_top_share, a.toxic_top_share, a.gap_ratio)):
        ax.annotate(f"{b:.2f}", (xi - wd / 2, b), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
        ax.annotate(f"{t:.2f}", (xi + wd / 2, t), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=INK)
        ax.annotate(f"{r:.1f}×", (xi, max(b, t)), xytext=(0, 15), textcoords="offset points", ha="center", fontsize=9, color=INK, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(COINS)
    ax.set_ylim(0, 0.48)
    ax.set_ylabel("ten largest makers' share of that\ntaker type's fills at the best price")
    ax.set_title("Out of sample, the ten largest makers take\n1.2 to 2.0× less of the toxic wallets' flow", fontsize=9.5, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    wk = w[w.week >= 0]
    t0 = pd.Timestamp(args.cutoff)
    weeks = sorted(wk.week.unique())
    for coin in COINS:
        g = wk[wk.coin == coin].sort_values("week")
        bx.errorbar(g.week, g.gap, yerr=1.96 * g.gap_se, color=COL[coin], marker="o", ms=3.5, lw=1.3, capsize=2, label=coin)
    bx.axhline(0, color=MUTED, lw=0.6)
    last_n, first_n = wk[wk.week == weeks[-1]].n_touch.sum(), wk[wk.week == weeks[0]].n_touch.sum()
    labels = [(t0 + pd.Timedelta(days=7 * int(k))).strftime("%b %-d") for k in weeks]
    if last_n < 0.3 * first_n:
        labels[-1] += "\n(partial)"
    bx.set_xticks(weeks); bx.set_xticklabels(labels, fontsize=8)
    bx.set_xlabel("week starting")
    bx.set_ylabel("gap: benign share minus toxic share")
    bx.set_title("The gap by week: steady on BTC,\nshrinking on ETH and SOL", fontsize=9.5, loc="left")
    bx.legend(frameon=False, fontsize=8, ncol=2, loc="center right")
    bx.grid(color=GRID, lw=0.8); bx.set_axisbelow(True)
    for coin in COINS:
        g = m[m.coin == coin]
        cx.scatter(g.pre_markout_bps.clip(-6, 3), g.post_toxic_exposure, s=7, color=COL[coin], alpha=0.45, lw=0,
                   label=f"{coin} ({s.loc[coin, 'rho_pre_markout_vs_post_exposure']:+.2f}, {int(s.loc[coin, 'n_makers'])} makers)")
    cx.set_xlabel("maker's markout per fill before the cutoff (bps, clipped)")
    cx.set_ylabel("share of its typed fills that come from\ntoxic takers, after the cutoff")
    cx.set_title("Across all makers: better earlier markout,\nless toxic flow later (rank correlation in legend)", fontsize=9.5, loc="left")
    cx.legend(frameon=False, fontsize=7.5, loc="lower left")
    cx.grid(color=GRID, lw=0.8); cx.set_axisbelow(True)
    out = res / args.out
    fig.savefig(out.with_suffix(".png"), dpi=200); fig.savefig(out.with_suffix(".pdf"))
    print("figure:", out.with_suffix(".png"))


if __name__ == "__main__":
    main()
