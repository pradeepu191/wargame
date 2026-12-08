"""Is the identity-selection gap a property of the makers, or of how "the top ten" is chosen?

analysis/stress.py and longwindow.py pick the top-10 market-maker wallets by volume over the whole
recording, which includes the period the gap is scored on.  As the recording grows that set
changes (6 or 7 of 10 wallets in common between the Nov 2 and Dec 1 windows), and the gap on the
very same days changes with it.  This script removes the choice from the scoring period:

  everything is fixed BEFORE a cutoff (default 2026-11-03 00:00 UTC) and scored strictly AFTER it.
    maker set   the 10 largest MM wallets by maker notional before the cutoff (MM = maker share
                >= 0.7, two-sided >= 0.3, >= 30 fills, as in wallets.wallet_features)
    taker types terciles of the markout each taker inflicted before the cutoff (>= 30 fills)

Outputs (results/<dir>/):
  fixedset_week.csv    per coin and week after the cutoff, and overall: the gap (share of benign
                       takers' touch fills minus share of toxic takers' touch fills) with
                       5-minute-cluster SEs, for the fixed set and for the full-window set the
                       other scripts use; top and rest markouts at the touch.  Sets ending in
                       "_quiet" (overall only, week -1) repeat the gap on quiet fills: the mid has
                       not moved one second later, so a faster price feed cannot explain them
  fixedset_makers.csv  per maker with >= --n-min typed touch fills after the cutoff: its markout
                       before and after, and its toxic exposure after (the share of its typed
                       fills that came from toxic takers)
and, printed, the definition-free version of the claim: across makers, does the markout a maker
earned BEFORE the cutoff predict how little toxic flow it takes AFTER it?

    python analysis/fixedset.py --raw data/raw/live --results results/live_2026_10
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WEEK_MS = 7 * 86_400_000


def mm_set(t: pd.DataFrame, n_min: int = 30) -> pd.DataFrame:
    """Per-wallet maker statistics from marked fills: the MM flag and maker notional."""
    g = t.groupby("maker")
    f = pd.DataFrame({"n_maker": g.size(), "sold": g.maker_sold.mean(),
                      "volume": (t.px * t.sz).groupby(t.maker).sum()})
    f["n_taker"] = t.taker.value_counts().reindex(f.index, fill_value=0)
    f["n"] = f.n_maker + f.n_taker
    f["maker_share"] = f.n_maker / f.n
    f["two_sided"] = np.minimum(f.sold, 1 - f.sold)
    f["is_mm"] = (f.n >= n_min) & (f.maker_share >= 0.7) & (f.two_sided >= 0.3)
    return f


def fixed_set_table(tm: pd.DataFrame, cutoff_ms: int, top_full: list[str], top_k: int = 10, horizon_s: int = 10,
                    n_min_taker: int = 30, n_min_maker: int = 200):
    from analysis.longwindow import _gap_rows, _type_takers
    from analysis.stress import _terciles
    mk = f"markout_{horizon_s}_bps"
    t = tm.dropna(subset=[mk])
    t = t[t.at_touch.astype(bool)]
    pre, post = t[t.time_ms < cutoff_ms], t[t.time_ms >= cutoff_ms].copy()
    if len(pre) < 1000 or len(post) < 1000:
        return [], [], {}
    f = mm_set(pre)
    top_fixed = list(f[f.is_mm].sort_values("volume", ascending=False).index[:top_k])
    types = _type_takers(pre, mk, n_min_taker)
    if types is None:
        return [], [], {}
    post["type"] = post.taker.map(types)
    post["block"] = (post.time_ms.to_numpy() // 300_000).astype(np.int64)
    post["week"] = ((post.time_ms.to_numpy() - cutoff_ms) // WEEK_MS).astype(np.int64)
    post["all"] = 0
    known = post.dropna(subset=["type"])
    week_rows = []
    for name, top in (("fixed_before_cutoff", top_fixed), ("full_window", top_full)):
        b = known.assign(is_top=known.maker.isin(set(top)).astype(float))
        for by in ("week", "all"):
            for r in _gap_rows(b, mk, by):
                key = r.pop(by)
                week_rows.append({"set": name, "week": int(key) if by == "week" else -1, **r})
    # quiet fills: the mid has not moved one second later, so the fill was not a pick-off by a faster
    # trader; a gap here cannot come from speed alone (stress.py runs the same test on the full-window set)
    if "impact_1_bps" in known.columns:
        quiet = known[known.impact_1_bps.abs() < 1e-9]
        for name, top in (("fixed_before_cutoff", top_fixed), ("full_window", top_full)):
            b = quiet.assign(is_top=quiet.maker.isin(set(top)).astype(float))
            for r in _gap_rows(b, mk, "all"):
                r.pop("all")
                week_rows.append({"set": f"{name}_quiet", "week": -1, **r})
    # ---- per maker: markout before, markout and toxic exposure after
    pre_m = pre.groupby("maker")[mk].agg(pre_markout_bps="mean", pre_n="size")
    kt = known[known.type != 1]
    gm = kt.groupby("maker")
    post_m = pd.DataFrame({"post_n_typed": gm.size(), "post_toxic_exposure": (kt.type == 2).groupby(kt.maker).mean()})
    post_m["post_markout_bps"] = post.groupby("maker")[mk].mean().reindex(post_m.index)
    post_m["post_n"] = post.groupby("maker").size().reindex(post_m.index)
    m = post_m.join(pre_m, how="inner")
    m = m[(m.post_n_typed >= n_min_maker) & (m.pre_n >= n_min_maker)].copy()
    m["in_fixed_top"] = m.index.isin(top_fixed)
    m["in_full_top"] = m.index.isin(top_full)
    summary = {"n_makers": int(len(m)), "overlap_fixed_full": len(set(top_fixed) & set(top_full)),
               "base_toxic_exposure": float((kt.type == 2).mean())}
    if len(m) >= 9:
        from scipy.stats import spearmanr
        r, p = spearmanr(m.pre_markout_bps, m.post_toxic_exposure)
        r2, p2 = spearmanr(m.pre_markout_bps, m.post_markout_bps)
        terc = _terciles(m.pre_markout_bps.to_numpy())
        lo, hi = m[terc == 0], m[terc == 2]
        w = lambda d, c: float(np.average(d[c], weights=d.post_n_typed))
        summary.update(rho_pre_markout_vs_post_exposure=float(r), p_exposure=float(p),
                       rho_pre_markout_vs_post_markout=float(r2), p_markout=float(p2),
                       exposure_best_third=w(hi, "post_toxic_exposure"), exposure_worst_third=w(lo, "post_toxic_exposure"),
                       post_markout_best_third=w(hi, "post_markout_bps"), post_markout_worst_third=w(lo, "post_markout_bps"))
    return week_rows, m.reset_index().rename(columns={"index": "maker"}).to_dict("records"), summary


def coin_job(c, args):
    from pathlib import Path
    from analysis.cache import marked_fills
    raw, res = Path(args.raw), Path(args.results)
    tm, book = marked_fills(raw, c, rebuild=False)
    if tm.empty or not (res / f"wallets_{c}.csv").exists():
        print(f"{c}: missing marked fills or wallets_{c}.csv"); return None
    feats = pd.read_csv(res / f"wallets_{c}.csv")
    top_full = list(feats[feats.is_mm].sort_values("volume", ascending=False).wallet.head(args.top_k))
    cutoff_ms = int(pd.Timestamp(args.cutoff).value // 1_000_000)
    weeks, makers, s = fixed_set_table(tm, cutoff_ms, top_full, top_k=args.top_k, n_min_maker=args.n_min)
    if not weeks:
        print(f"{c}: not enough data on both sides of the cutoff"); return None
    w = pd.DataFrame(weeks)
    for name in ("fixed_before_cutoff", "full_window", "fixed_before_cutoff_quiet", "full_window_quiet"):
        a = w[(w["set"] == name) & (w.week == -1)]
        wk = w[(w["set"] == name) & (w.week >= 0)].sort_values("week")
        if len(a):
            a = a.iloc[0]
            print(f"{c} | top-10 {name}: after the cutoff, share of benign / toxic takers' fills {a.benign_top_share:.3f} / {a.toxic_top_share:.3f} "
                  f"(ratio {a.gap_ratio:.2f}, gap {a.gap:+.3f} ± {a.gap_se:.3f}); markout top / rest {a.top_markout_bps:+.2f} / {a.rest_markout_bps:+.2f} bps; "
                  + ("gap by week: " + ", ".join(f"{g:+.2f}" for g in wk.gap) if len(wk) else f"quiet fills only, n = {int(a.n_touch)}"),
                  flush=True)
    if "rho_pre_markout_vs_post_exposure" in s:
        print(f"{c} | across {s['n_makers']} makers (top-10 overlap fixed/full {s['overlap_fixed_full']}): markout before vs toxic exposure after, "
              f"Spearman {s['rho_pre_markout_vs_post_exposure']:+.2f} (p={s['p_exposure']:.3g}); before vs after markout {s['rho_pre_markout_vs_post_markout']:+.2f}; "
              f"toxic exposure of the best / worst third by earlier markout {s['exposure_best_third']:.3f} / {s['exposure_worst_third']:.3f} "
              f"(all makers {s['base_toxic_exposure']:.3f}); their later markout {s['post_markout_best_third']:+.2f} / {s['post_markout_worst_third']:+.2f} bps", flush=True)
    return weeks, makers, s


def main():
    import argparse
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis.parallel import per_coin
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/live")
    ap.add_argument("--results", default="results/live_2026_10")
    ap.add_argument("--coins", default="BTC,ETH,SOL,HYPE")
    ap.add_argument("--cutoff", default="2026-11-03T00:00:00Z")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--n-min", type=int, default=200, help="typed touch fills a maker needs on each side of the cutoff")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    res = Path(args.results)
    coins = args.coins.split(",")
    results = per_coin(coin_job, coins, args, args.jobs)
    W = [{"coin": c, **r} for c, x in zip(coins, results) if x for r in x[0]]
    M = [{"coin": c, **r} for c, x in zip(coins, results) if x for r in x[1]]
    S = [{"coin": c, **x[2]} for c, x in zip(coins, results) if x]
    pd.DataFrame(W).to_csv(res / "fixedset_week.csv", index=False)
    pd.DataFrame(M).to_csv(res / "fixedset_makers.csv", index=False)
    pd.DataFrame(S).to_csv(res / "fixedset_summary.csv", index=False)
    print("wrote", res / "fixedset_week.csv", res / "fixedset_makers.csv", res / "fixedset_summary.csv")


if __name__ == "__main__":
    main()
