"""Checks for the collusion-vs-exploitability argument (paper/companion_results.tex, Part XV), on the
locally trained two-maker cartels.

For each frozen cartel, in the exact model (experiments/best_response.CartelMDP):
  reach      states reachable from the episode's start under ANY sequence of entrant quotes
  br_states  distinct states the exact best response visits in one episode
  br_cells   distinct incumbent Q-cells (i, own last, best rival last) it relies on
  alone      the incumbents' rent when the entrant stays out (quotes K): their rent index C
  trigger m  an entrant that, every m periods, quotes one tick inside the incumbents' last best
             quote (public information only) and otherwise stays out at K. Reported: the
             incumbents' average rent and the entrant's profit, in rent units.

    python experiments/theory_check.py          # -> results/theory_check.csv (about 5 minutes)
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import BenchmarkTable, GlostenMilgromEnv, MarketConfig
from experiments.best_response import CartelMDP


def walk(mdp, choose, T):
    x, inc, ent, states = mdp.s0, 0.0, 0.0, []
    for t in range(T):
        a = int(choose(t, x))
        states.append(x)
        inc += mdp.r_inc[x, a]; ent += mdp.r_own[x, a]
        x = int(mdp.base[x] + a)
    return inc / T, ent / T, states


ap = argparse.ArgumentParser()
ap.add_argument("--dirs", default="results/cfl_exp2_alpha*_n_mm2_seed*")
ap.add_argument("--out", default="results/theory_check.csv")
args = ap.parse_args()
rows = []
for d in sorted(glob.glob(args.dirs)):
    d = Path(d)
    cfg = yaml.safe_load((d / "config.yaml").read_text()); mk = dict(cfg["market"]); N = int(mk["n_mm"])
    m = MarketConfig(**mk); K, T = m.max_half_spread, m.horizon
    hC, piC, hM, piM = BenchmarkTable(GlostenMilgromEnv(m)).lookup(0.5)
    PiC, rent = piC * N, (piM - piC) * N
    Q = [np.load(d / f"Q_agent{i}.npy") for i in range(N)]
    mdp = CartelMDP(Q, MarketConfig(**{**mk, "n_mm": N + 1}), T)
    # reachable set under any entrant behaviour
    seen = np.zeros(len(mdp.h), bool); frontier = [mdp.s0]; seen[mdp.s0] = True
    while frontier:
        nxt = (mdp.base[np.array(frontier)][:, None] + np.arange(K)[None, :]).ravel()
        nxt = np.unique(nxt[~seen[nxt]])
        seen[nxt] = True; frontier = list(nxt)
    pol, own, _ = mdp.solve(1.0)
    _, _, st = walk(mdp, lambda t, x: pol[t, x] - 1, T)
    cells = set()
    for x in st:
        h = mdp.h[x]
        for i in range(N):
            cells.add((i, int(h[i]), int(np.delete(h, i).min())))
    inc_alone, _, _ = walk(mdp, lambda t, x: K - 1, T)
    row = {"run": d.name, "alpha": float(mk["alpha"]), "reach": int(seen.sum()), "br_states": len(set(st)),
           "br_cells": len(cells), "C_alone": (inc_alone - PiC) / rent, "br_entrant": own / rent}
    last_inc = mdp.h[:, :N].min(axis=1)
    for mm in (1, 3, 10, 30):
        choose = (lambda mm: (lambda t, x: (max(last_inc[x] - 1, 1) - 1) if t % mm == 0 else K - 1))(mm)
        inc, ent, _ = walk(mdp, choose, T)
        row[f"inc_rent_m{mm}"] = (inc - PiC) / rent
        row[f"ent_m{mm}"] = ent / rent
    rows.append(row)
    print(d.name, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items() if k != "run"}, flush=True)

df = pd.DataFrame(rows)
df.to_csv(args.out, index=False)
print("wrote", args.out)
print("\nmeans by alpha")
print(df.groupby("alpha").mean(numeric_only=True).round(2).T.to_string())
print("\nranges")
print(df.describe().loc[["min", "max"]].round(2).T.to_string())
