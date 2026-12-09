"""Cancellations around toxic and benign takers' trades (analysis/cancels.py, December 2025 archive).

Each bar is a difference: the share of at-risk resting orders cancelled around a toxic taker's
trade minus the same share around a benign taker's, for the ten largest makers and for the rest.
At risk: resting orders within 2 bps of the trade's worst price, on the side the taker hit.

  left    isolated events (the wallet silent for 60 s, no toxic wallet on the tape for 5 s),
          cancelled in the second BEFORE the trade: nothing about the wallet is public yet
  middle  the same events, cancelled in the second AFTER the trade: the wallet is now public
  right   repeat events (the wallet traded in the last 5 s: its burst), the second after

    python analysis/cancels_fig.py         # -> results/zenodo_2025_12/fig_cancels.{png,pdf}
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, GREY = "#2a78d6", "#9a9890"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
COINS = ["BTC", "ETH", "SOL"]
PANELS = [
    ("isolated", "pre", "Isolated trades, the second before:\nthe largest makers have already pulled"),
    ("isolated", "post", "Isolated trades, the second after:\nno extra cancelling once the wallet is public"),
    ("repeat", "post", "During a toxic wallet's burst, the second\nafter: more cancelling on BTC only"),
]


def panel(ax, d: pd.DataFrame, events: str, when: str, title: str, window: float):
    g = d[(d.events == events) & (d.side == "hit") & np.isclose(d.window_s, window)].set_index("coin").loc[COINS]
    x = np.arange(len(COINS))
    wd = 0.36
    for j, (grp, col, lab) in enumerate((("top", BLUE, "ten largest makers"), ("rest", GREY, "all other makers"))):
        v, se = g[f"{when}_d_{grp}"], g[f"{when}_d_{grp}_se"]
        xs = x + (j - 0.5) * wd
        ax.bar(xs, v, wd, color=col, edgecolor="white", label=lab, yerr=1.96 * se, error_kw={"ecolor": INK, "lw": 0.8, "capsize": 2})
        for xi, val, s in zip(xs, v, se):
            end = val + np.sign(val or 1) * 1.96 * s           # label past the end of the error bar
            ax.annotate(f"{val:+.2f}".replace("-", "−"), (xi, end), xytext=(0, 3 if val >= 0 else -10),
                        textcoords="offset points", ha="center", fontsize=7.5, color=INK)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x, [f"{c}\n{int(n / 1000)}k / {int(m / 1000)}k" for c, n, m in zip(COINS, g.n_toxic, g.n_benign)], fontsize=8)
    ax.set_title(title, loc="left", fontsize=9.5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/zenodo_2025_12")
    ap.add_argument("--window", type=float, default=1.0, help="seconds before / after the trade")
    args = ap.parse_args()
    res = Path(args.results)
    d = pd.read_csv(res / "cancels.csv")
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7), sharey=True, constrained_layout=True)
    for ax, (events, when, title) in zip(axes, PANELS):
        panel(ax, d, events, when, title, args.window)
    axes[0].set_ylabel("share of at-risk quotes cancelled,\ntoxic minus benign takers' trades")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    lo = min(a.get_ylim()[0] for a in axes)
    hi = max(a.get_ylim()[1] for a in axes)
    axes[0].set_ylim(lo - 0.02, hi + 0.03)
    fig.text(0.01, -0.07, "Order-level archive, December 2025 (BTC, ETH, SOL). Takers typed and the ten largest makers fixed on Dec 1-14; "
             "trades by benign or toxic takers on Dec 15-31 (counts under each coin: toxic / benign). At risk: resting orders within 2 bps\n"
             "of the trade's worst price, on the side the taker hit. Isolated: the wallet silent for 60 s and no toxic wallet trading in the last 5 s. "
             f"Window {args.window:g} s. Bars: 95% intervals.", fontsize=7, color=MUTED)
    out = res / "fig_cancels"
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print("figure:", out.with_suffix(".png"))


if __name__ == "__main__":
    main()
