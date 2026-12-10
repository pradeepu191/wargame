# Rent or Toxicity? Exploiting and Defending Learning Market Makers on Hyperliquid

MIT 6.S974 (Games, Learning, and Security), Fall 2026 — wargame project, Example 4.

**Question.** Learning market makers drift to spreads above the competitive level
(Colliard–Foucault–Lovo; Cont–Xiong). A wide spread is *rent* a sharper entrant can
capture, or the correct price of *toxic* flow, and the two look identical on the tape.
Can a trader tell them apart, how much of the rent can it take, and what is Hyperliquid's
public wallet identity worth to it? We study this in a Glosten–Milgrom simulator with
heterogeneous, regime-switching takers and a public identity-tagged tape, and on
Hyperliquid data (the open L4 archive and our own live recorder).

## Workshop 2 (Deliverable 3): what to open and what to run

| Item | Where |
|---|---|
| Final report (sections a to h) | `paper/deliverable3.pdf` |
| Slides | `paper/slides_workshop2.pdf` |
| Prototype | this repository; the three commands below |
| Findings log, with the command behind every number | `results/REPLICATION_NOTES.md` |

**Run the prototype in a few minutes** (Python 3.11 or later):

```bash
pip install -e ".[dev]"
python -m pytest -q                                   # 94 tests, 40 s to 4 min depending on the machine
make smoke                                            # trains two Q-learning makers for 50 episodes
python experiments/planning_view.py --dirs results/demo_cartel_a05 --simulate 20 --out /tmp/planning.csv
```
Then open `demo/index.html` in a browser (no server) to watch the same market period by period.

**How to read the output.**
* `make smoke` prints, per block of episodes, the makers' mean quote in ticks (`spread`), their
  profit, and `delta`, the rent index (0 = Nash quote, 1 = monopoly quote). Fifty episodes is far
  too few to learn a cartel; the full training is `make replicate` (hours).
* `planning_view.py` attacks a trained two-maker cartel that ships with the repository
  (`results/demo_cartel_a05`). It prints three tables by attacker policy: the attacker's profit
  per period in **rent units** (1 = the cartel's whole monopoly rent), the quote the cartel is
  held at, and the same policies played in the simulator. Expect about 0.4 for the one-tick
  undercut rule, 1.1 for the myopic attacker and 1.1 to 1.2 for the optimal one: knowing the
  cartel's reaction and planning ahead takes the whole rent.
* In the replay, the dashed lines are the Nash and monopoly quotes, each dot is a taker's order
  (filled if it traded, coloured by whether it was informed), and the lower panel is running
  profit. Compare "Myopic entrant" with "Exact best response" side by side.

Each result in the report has one script in `experiments/` or `analysis/` that writes a table to
`results/`; `make figures` redraws every figure from those tables. The sections below give the
commands by topic.

**Findings up to Workshop 1 (Oct 2026).** All four Workshop-1 items have results; see
`results/REPLICATION_NOTES.md` for the running findings log and
`paper/deliverable1_revised.tex` for the revised proposal with results. In short:

* Two or three tabular Q-learners reproduce the supra-competitive spreads
  (collusion index 0.77–0.87, robust over N × learning rate × initialisation, 10 seeds);
  a Q-value mechanism test shows restraint in 96–100% of contested states.
* A markout-reading entrant captures 79–96% of the monopoly rent against frozen cartels
  and keeps it when incumbents re-learn (the cartel re-forms around the entrant). The
  competitive-GM entrant collapses the cartel and earns least.
* "More collusive ⇒ more exploitable" holds only trivially; the fraction of rent a
  profit-maximising entrant destroys is flat (~0.7) in the collusion index.
* The value of wallet identity is zero under the proposal's original mechanism (wallet
  persistence; the data say same-wallet repeats are ~0.03) and reappears under the
  mechanism the data support: informed flow clusters in time, a toxic wallet's print
  reveals the regime before the price does. On Hyperliquid, conditioning on the previous
  taker's class moves the next fill's markout by 0.5–0.9 bps, and 78–99% of that survives
  conditioning on what an anonymous quoter sees.
* The quoted spread on BTC/ETH/SOL is one tick essentially always, and a fill at the touch
  pays exactly that tick — then loses 0.3–0.6 bps to the mid within ten seconds on every coin
  (top-of-book resolution, Oct 11–12). The taker's cost is in depth: one order in ten walks
  the book and pays twenty ticks on BTC, and on the deep books those are the informed orders.
  On those books rent cannot live in the spread, only in which fills a maker gets and how much
  it shows behind the inside.
* Who earns it: the top-10 market-maker wallets break even or profit at 10 s while everyone
  else loses; at the same price (fills at the touch) they earn 0.4–1.1 bps per fill more, and
  the ranking persists across two recording nights eight days apart (Spearman 0.43–0.75).
  (These are the Workshop 1 numbers, on data through Oct 12.)
* On the full recording (Oct 6 to Dec 1, 948 hours, 41.0M prints), with the ten largest makers
  and the taker labels fixed before Nov 3 and scored after: those makers take 1.2–2.0× fewer
  fills from previously toxic wallets on all four coins, and across 159–383 makers per coin a
  maker's earlier markout has rank correlation −0.5 to −0.7 with the toxic flow it takes later
  (`analysis/fixedset.py`). The earlier in-sample figure (1.9–3.6×) chose the ten makers on a
  window that included the scored days. Makers with better markouts take less toxic flow; the
  fills alone do not show that they choose to. On fills with no price move in the next second
  (where speed cannot help) the gap is gone on BTC (1.04×), small on ETH (1.09×) and HYPE
  (1.13×), and large on SOL (1.44×).
* How the gap is made (every order and cancel on BTC/ETH/SOL, December 2025;
  `analysis/cancels.py`, `analysis/cancels_fig.py`): in the second before a toxic wallet trades,
  when nothing about it is public, the ten largest makers cancel 45–63% of the quotes it is about to
  hit, against 17–30% before a benign trade; after its first trade they do not cancel more. The gap
  is anticipation of a price signal (speed), not a reaction to the wallet. Only during a toxic
  wallet's burst on BTC do they cancel more after its trade.

Documents in `paper/`: `deliverable3` (final report, Workshop 2), `slides_workshop2`,
`deliverable2` and `slides_workshop1` (Workshop 1), `deliverable1` (proposal), `arxiv_draft`
(preprint draft), `companion` (from-scratch explainer).

## Quick start

Use a dedicated environment. Installing into an existing Anaconda `base` upgrades
numpy/pandas/scipy and breaks packages compiled against NumPy 1.x (numba, numexpr, bottleneck).

```bash
conda create -n wargame python=3.11 -y && conda activate wargame   # or: python -m venv .venv
pip install -e ".[dev]"
python -m pytest -q                       # 94 tests, 40 s to 4 min depending on the machine
make smoke                                # 50-episode run, writes results/smoke_seed0/
python experiments/sweep.py experiments/configs/replicate_cfl_exp.yaml \
    --set market.alpha=0.1,0.3,0.5 --set market.n_mm=2,3 --seeds 0-9 --jobs 8   # trains the incumbents (hours)
python experiments/entry.py --run cfl_exp2                                        # frozen-incumbent entry
python experiments/exploitability.py --jobs 2                                     # RQ2 test over all populations
python experiments/identity.py --kappas 1 --rhos 0 --rhos-z 0.9,0.99 --mark-lags 1,5,20 --margin 1
```
Cluster scripts for all of the above are in `slurm/` (SuperCloud; see `slurm/README.md`).

## The entrant's problem as an MDP (Lecture 15 view)

```bash
python experiments/planning_view.py --simulate 100 --jobs 6   # -> results/planning_view.csv
```
Against a frozen cartel the entrant faces a finite MDP (state: last quotes; action: own quote;
transitions: the cartel's reaction). The script compares the one-tick undercut rule, the myopic
policy, discounted planners and the exact best response on every local cartel, on the model and
in the simulator. See `paper/WORKSHOP2_PLAN.md` §00.

## The ordinary trader

```bash
python experiments/retail_trader.py      # -> results/retail_{prices,speculator,quitting_lines,limit_orders}.csv
python analysis/retail_fig.py            # -> results/fig_retail.{png,pdf}
```
What is optimal for the participant with the least information: the price a customer who has to
trade pays under each market structure; a speculator betting savings without information, as a belief
MDP with a quitting line; and a retail limit order as the identity-blind fringe of the queue game.
The demo replays five of these traders (`savings_*` scenarios): the belief path on the quitting-line
chart, the belief against the break-even bar, and the savings over the year, all with the same luck.
Stylised model, not investment advice.

## Visual demonstration

```bash
python experiments/trace.py --all          # records fifteen scenarios (ten market runs, five savings bettors) -> demo/traces.js
```
Then open `demo/index.html` in a browser (no server needed). It replays a run period by period:
the makers' quotes against the Nash and monopoly quotes, each taker's order, the hidden regime,
the public tape with wallet ids and delayed marks, and running profit per maker. Controls:
play/pause (space), step (arrow keys), a playback-rate slider (1 to 200 periods per second), a
seek bar, and a side-by-side mode (for example the myopic against the optimal entrant, or the
anonymous against the identity entrant).
The player holds no model logic; `tests/test_trace.py` pins the recorded profits to
`experiments/entry.py`'s on the same seed. `python analysis/trace_video.py --all` writes a GIF of
each scenario to `results/demo/` for slides (`--out clip.mp4` if ffmpeg is installed).
## Data

```bash
python data/record.py --coins BTC,ETH,SOL,HYPE --hours 6         # live feed: trades + L2 + top of book
python data/zenodo_to_parquet.py --tar data/raw/zenodo/trades_2026_01.tar --coins BTC,ETH,SOL,HYPE --dates 20260126-20260128
python data/coverage.py --raw data/raw/live                       # gaps, rows per hour, missing ids
python analysis/calibrate.py --raw data/raw/zenodo_parquet --out results/zenodo_2026_01
```
Raw data is never committed; `results/<sample>/calibration.csv` and `wallets_<COIN>.csv` are.
`data/README.md` documents both sources and the archive's conventions
(`side_info` is `[buyer, seller]`; the L1 hash is zero for same-block fills; `start_pos` is
the pre-trade position).

## Layout

```
sim/            environment, exact benchmarks, agents, entrants, runner, impulse-response test
  env.py          Glosten–Milgrom on a tick grid; exponential informed edge; heterogeneous wallets,
                  toxicity regime, mark lag; public post-commitment print
  benchmarks.py   closed-form competitive / monopoly quotes, Delta, type-conditional and identity bounds
  agents.py       Random / FixedSpread / CompetitiveGM / GrimTrigger / tabular Q-learning
  entrants.py     competitive, undercut, own-fill markout, WalletEntrant (anon / id / oracle, regime filter)
experiments/    sweep.py (grids), entry.py, entry_relearn.py, exploitability.py, identity.py, configs/
analysis/       replication, mechanism (restraint test), robustness, exploitability regressions,
                entry / relearn / identity figures, wallets (classifier, persistence, conditional
                markouts), l2 (true-mid markouts), calibrate (one row per coin from either data source)
data/           record.py (live recorder), zenodo_to_parquet.py (archive converter), coverage.py, README
slurm/          SuperCloud scripts and README
paper/          LaTeX: deliverable1 (submitted), deliverable1_revised, companion, REVIEW_RESPONSE.md
results/        small summary CSVs and figures (run directories are gitignored); REPLICATION_NOTES.md
tests/          pytest (38)
```

## The model in one screen

* $N$ makers post symmetric quotes at half-spread $h\in\{1,\dots,K\}$ ticks around the mid.
  One taker per period: informed w.p. $\alpha$ (trades only if the edge $d\sim\mathrm{Exp}(\mu)$
  exceeds the best half-spread, so no quote is immune), else uninformed with valuation
  $m+L$, $L\sim N(0,\sigma_L)$. Best quote wins, ties split.
* Market-wide profit of quoting $h$ is closed-form,
  $\Pi(h;\alpha)=(1-\alpha)\,2x\bar\Phi(x/\sigma_L)-\alpha\mu e^{-x/\mu}$, $x=h\cdot$tick;
  $h^C$ is the first grid point with $\Pi\ge0$, $h^M$ its maximiser,
  $\Delta=(\bar\Pi-\Pi^C)/(\Pi^M-\Pi^C)$.
* `n_wallets > 0`: a population of wallets with persistent types $\alpha_j$ (dispersion
  `wallet_concentration`), optional same-wallet persistence `wallet_persistence`, a latent
  toxicity regime `regime_persistence` that tilts wallet activity, and a `mark_lag` between a
  print and its public mark. With `n_wallets = 0` the RNG stream is untouched and every earlier
  result reproduces bit-for-bit (pinned in tests).
* Information sets for the entrant: anon (prints and marks, no ids) ⊂ id (prints keyed by wallet)
  ⊂ oracle (true types). Nobody sees the identity of the order about to hit them.

## Conventions

* Every run records config, seed and git hash. Report distributions over seeds, never a single run.
* Common random numbers across policies within a cell; classification on the first half of a data
  sample, measurement on the second.
* This repo never holds exchange keys or raw market data.
* Findings go into `results/REPLICATION_NOTES.md` as they happen, including the ones that
  contradict the proposal.

## Roadmap

- [x] Replicate Colliard et al.; mechanism (restraint) test; robustness grid
- [x] Entrant with markout inference vs competitive GM; re-learning incumbents; three policies
- [x] Exploitability vs rent across 120 populations (RQ2 as measurement)
- [x] Heterogeneous takers, regime, mark lag; value of identity grids
- [x] Data: Zenodo archive converter, live recorder (trades, L2, bbo), calibration pipeline,
      archive-vs-feed agreement, true-mid markouts at top-of-book resolution (pre-trade
      alignment, coverage guard, touch-vs-walked decomposition), identity split on real data
- [x] Who earns the spread (per-maker realized spread, persistent across nights) and how: the
      top makers never withdraw from the touch after a stressful spell at any timescale, but take
      2.6–6.5× fewer of last night's toxic wallets' fills than of everyone else's, inside calm and
      stressed tape and on fills that were not pick-offs (`analysis/stress.py`) — identity
      selection on the real book, RQ1's empirical anchor
- [ ] 10-seed cluster runs of the identity grids at the break-even rule (`slurm/identity.sh`)
- [ ] October archive (the Oct 10 cascade); multi-day book run; top-maker realized spread
- [x] Queue-position model for one-tick books (RQ3): always-resting and no-regret incumbents,
      fringe; identity worth +0.05–0.06/period against incumbents that select
- [x] Anonymity as a venue lever: identity-aware incumbents withdraw in stress (uninformed taker
      filled 0.25 vs 0.73 in the toxic state); priority fee = all-pay auction for position whose
      revenue-maximising level dissipates all maker rent, incidence on the identity-blind (5 seeds)
- [x] Quoter-side defences and the frontier (20 cartels, 7 adversaries incl. a learned one): speed
      is necessary, noise is a cost, identity-aware control is the one lever that improves both
      axes (ᾱ = 0.5: worst case 0.08 → 0.19); nothing in the game defends the rent
- [x] Robustness: train-at-ᾱ / test-at-ᾱ′ (κ_A ≈ 0.7 holds whenever the rent is intact; a cartel
      caught by a more toxic regime than it trained on becomes over-exploitable), held-out adversaries
- [x] The exact best response to a frozen cartel (backward induction over its reaction function,
      `experiments/best_response.py`): takes the whole rent in 60/60 cartels (κ_A 1.1–1.3) by
      steering the cartel off its training path; the damage-maximiser imposes 2–3× the rent at no
      cost; re-learning (double oracle, 3 rounds) buys back half of a stale attacker's take and
      nothing against one that re-solves. κ_A ≈ 0.7 was a property of the undercut rules.
- [x] The realistic version: a public-information attacker on F^anon that identifies the reaction
      function from public quotes and solves it; it reaches the exact best response after ~1000
      probing periods (60 cartels, N = 2 and 3)
- [ ] Workshop 2 / preprint plan, item by item: `paper/WORKSHOP2_PLAN.md`
- [ ] Visual demonstration: trace exporter + browser player with playback-rate control (talk, paper)
- [ ] Public attacker vs re-learning cartels (forgetting window); PSRO to convergence with a learned entrant
- [ ] Re-learning / identity-aware incumbents; steering attacker; inventory from `start_pos`
- [x] December L4 lifecycles: cancellation before toxic flow (quotes pulled 0.25–1 s ahead; no
      reaction to a toxic wallet's first trade)
- [ ] December L4: BTC bursts (price signal or reaction to the wallet?); a second month; how makers
      re-quote after being undercut (soft, harsh or forgiving)
- [ ] Defences and the profit–resilience frontier (RQ4); preprint by mid-December
