"""Three plain figures for the Workshop 2 talk: large type, direct labels, one idea each.

  fig_talk_payoff    the makers' joint payoff against the markup, with the Nash and monopoly quotes
  fig_talk_attack    what three attackers take from a trained cartel
  fig_talk_relearn   the attacker's take and the makers' profit while the makers keep learning

    python analysis/talk_figs.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

BLUE, ORANGE, AQUA, RED, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#e34948", "#9a9890"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
RES = Path("results")


def style():
    plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def save(fig, name):
    fig.savefig(RES / f"{name}.pdf"); fig.savefig(RES / f"{name}.png", dpi=200); plt.close(fig)
    print("figure:", RES / f"{name}.png")


def payoff(alpha=0.3, theta=0.5, sigma_l=8.0, mu=5.0, learned=14.9):
    h = np.arange(1, 25)
    x = h * theta
    pi = (1 - alpha) * 2 * x * norm.sf(x / sigma_l) - alpha * mu * np.exp(-x / mu)
    hc, hm = int(h[np.argmax(pi >= 0)]), int(h[np.argmax(pi)])
    fig, ax = plt.subplots(figsize=(4.5, 2.9), constrained_layout=True)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.fill_between(h, 0, pi, where=(h >= hc), color=BLUE, alpha=0.10, lw=0)
    ax.plot(h, pi, color=BLUE, lw=2.0, marker="o", ms=3)
    ax.scatter([hc], [pi[hc - 1]], s=55, color=AQUA, zorder=5)
    ax.scatter([hm], [pi[hm - 1]], s=55, color=ORANGE, zorder=5)
    ax.annotate(f"Nash\n(markup {hc})", (hc, pi[hc - 1]), xytext=(hc + 1.2, -0.55), color=AQUA, fontweight="bold", ha="left",
                arrowprops=dict(arrowstyle="-", color=AQUA, lw=1))
    ax.annotate(f"monopoly\n(markup {hm})", (hm, pi[hm - 1]), xytext=(hm - 9.5, pi[hm - 1] + 0.02), color=ORANGE, fontweight="bold", ha="left",
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1))
    ax.annotate("where learning\nmakers end up", (learned, np.interp(learned, h, pi)), xytext=(17.2, 0.35), color=INK, ha="left",
                arrowprops=dict(arrowstyle="->", color=INK, lw=1))
    ax.text(9.5, 0.4, "the rent", color=BLUE, fontweight="bold", ha="center")
    ax.set_xlabel("markup (price steps from the fair price)")
    ax.set_ylabel("makers' total profit\nper round")
    ax.set_xlim(0.5, 24.5); ax.set_ylim(-1.3, pi.max() + 0.35)
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
    save(fig, "fig_talk_payoff")
    return hc, hm


def attack(cartel=0.98):
    # cartel: the makers' own profit with no attacker, in the same units as the bars (profit divided by monopoly minus
    # Nash profit, NOT profit above Nash): rent index 0.83 / 0.86 / 0.78 plus the Nash profit 0.21 / 0.09 / 0.17 at
    # alpha = 0.1 / 0.3 / 0.5, mean 0.98.  The monopoly profit in these units is 1.16, which is why a bar can pass 1.
    rows = [("copies the last price,\nminus one step", 0.50, GREY), ("knows the makers' policy,\nmaximises today", 0.94, BLUE),
            ("knows it and\nplans ahead", 1.15, ORANGE)]
    fig, ax = plt.subplots(figsize=(4.8, 2.7), constrained_layout=True)
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.58)
    for yi, (_, v, c) in zip(y, rows):
        if v > cartel:                                   # past the reference line: label outside, clear of it
            ax.text(v + 0.02, yi, f"{v:.2f}", va="center", fontweight="bold", color=INK)
        else:
            ax.text(v - 0.03, yi, f"{v:.2f}", va="center", ha="right", fontweight="bold", color="white")
    ax.axvline(cartel, color=INK, lw=1.2, ls="--")
    ax.text(cartel + 0.02, 2.0, "what the makers\nearned before", ha="left", va="center", fontsize=9, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 1.38); ax.set_ylim(-0.5, 2.62)
    ax.set_xlabel("attacker's profit (1 = the full monopoly rent)", loc="right", fontsize=9.5)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_talk_attack")


def relearn():
    d = pd.read_csv(RES / "public_attacker_relearn.csv")
    g = d[d.attacker == "fresh"].groupby(["phase", "episode"])[["entrant_norm", "inc_rent_norm"]].mean()
    r, f = g.loc["relearning"], g.loc["frozen_after"].iloc[0]
    x = list(r.index) + [r.index[-1] + 700]
    fig, ax = plt.subplots(figsize=(4.6, 2.8), constrained_layout=True)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvspan(r.index[-1] + 250, x[-1] + 350, color=GRID, alpha=0.6, lw=0)
    ax.plot(x, list(r.entrant_norm) + [f.entrant_norm], color=ORANGE, lw=2.0, marker="o", ms=4)
    ax.plot(x, list(r.inc_rent_norm) + [f.inc_rent_norm], color=BLUE, lw=2.0, marker="o", ms=4)
    ax.text(x[0] + 80, r.entrant_norm.iloc[0] + 0.1, "attacker", color=ORANGE, fontweight="bold", va="bottom")
    ax.text(x[0] + 80, 0.07, "makers (0 = Nash profit)", color=BLUE, fontweight="bold", va="bottom")
    ax.text(x[-1], 1.24, "makers stop\nlearning", ha="center", va="bottom", fontsize=8.5, color=MUTED)
    ax.set_xticks(x); ax.set_xticklabels([str(int(v)) for v in r.index] + ["after"], fontsize=9)
    ax.set_xlabel("episodes of the makers learning under attack")
    ax.set_ylabel("profit (1 = the full\nmonopoly rent)")
    ax.set_xlim(x[0] - 200, x[-1] + 350); ax.set_ylim(-0.3, 1.5)
    save(fig, "fig_talk_relearn")


if __name__ == "__main__":
    style()
    print("Nash, monopoly markup:", payoff())
    attack()
    relearn()
