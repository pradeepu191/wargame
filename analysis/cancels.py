"""Do makers cancel when a toxic wallet trades, or are they only picked off less?

Fills show who traded with whom.  They cannot separate a maker that pulls its quotes when a
previously toxic wallet appears from a maker that is simply faster.  The order-level archive
(Zenodo 18184441: every order, cancel and fill on BTC/ETH/SOL in December 2025) can, because a
maker can only react to a wallet AFTER that wallet's trade is public.

Design (everything is fixed on the days before --cutoff and scored on the days from it):
  takers    typed benign / middle / toxic by the markout they inflicted before the cutoff
            (>= 30 fills; markout against a trade-based mid proxy 10 s later, see add_markouts)
  makers    "top" = the 10 largest market-maker wallets by maker notional before the cutoff
            (analysis.fixedset.mm_set); "rest" = every other wallet
  event     one aggressive order by a benign or toxic taker after the cutoff: time t0, side,
            the worst price it reached p*, its notional, how many price levels it took
  at risk   resting orders within --band-bps of p* that are live at the reference time, on the
            side the taker hit (the quotes it would take next) and on the other side
  outcome   the share of at-risk orders cancelled within 0.1, 0.25, 1 and 5 s

What is reported, for top and rest makers and each window:
  post      reference time t0: cancellations AFTER the taker's trade, toxic minus benign events
  pre       reference time t0 - window: cancellations in the window BEFORE the trade.  A maker
            cannot know who is about to trade, so a toxic-minus-benign difference here is a
            reaction to something else (a price signal), not to the wallet.
  the test  (post - pre) on the hit side, toxic minus benign, top minus rest.

Sets of events: all; `small` (one price level, notional at or below the median: the same
footprint on the tape whoever sent it); `quiet` (no trade at a worse price in the next second);
`isolated` (the wallet has not traded for 60 s and no toxic wallet for 5 s, so nothing about a
toxic wallet is public in the window before the trade); `repeat` (the wallet traded in the last
5 s, so its identity was already public: the spell case).

Timestamps are block times (blocks are roughly 0.1 s apart), so the shortest window is about
one block.  Orders opened before the day being scored started are not seen (each day is read
on its own), and partial fills do not appear in the order stream (fills come from the trades).

    python analysis/cancels.py --coins SOL,ETH,BTC --jobs 12
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

OPEN, FILLED = 1, 5
CANCEL_IDS = (2, 7, 10, 11, 12, 13, 14, 16)        # canceled and its variants (SCHEMA.md, statuses.csv)
DELTAS_S = (0.1, 0.25, 1.0, 5.0)
NS = 1_000_000_000
INF = np.iinfo(np.int64).max
LONG_NS = 60 * NS                                  # orders living longer than this are indexed by minute
DAY_NS = 86_400 * NS


def dlabel(d: float) -> str:
    return f"{int(round(d * 1000))}ms"


# --------------------------------------------------------------------------------------------
# trades -> fills with integer user ids and a markout
# --------------------------------------------------------------------------------------------

def read_trades_day(trades_dir: Path, date: str, coins: list[str], addr2id: dict) -> dict[str, pd.DataFrame]:
    """One day of trades for the given coins: time_ns, px, sz, taker_buys, maker, taker (user ids,
    -1 if the address is not in users.csv), maker_oid, taker_oid.  The taker is the larger order id."""
    want = {c.upper() for c in coins}
    rows = {c: [] for c in want}
    for h in range(24):
        f = Path(trades_dir) / date / f"{h}.gz"
        if not f.exists():
            continue
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not any(f'"{c}"' in line for c in want):
                    continue
                t = json.loads(line)
                c = t.get("coin", "").upper()
                si = t.get("side_info", [])
                if c not in want or len(si) != 2:
                    continue
                mk, tk = (si[0], si[1]) if si[0]["oid"] < si[1]["oid"] else (si[1], si[0])
                rows[c].append((t["time"], float(t["px"]), float(t["sz"]), t["side"] == "B",
                                addr2id.get(mk["user"].lower(), -1), addr2id.get(tk["user"].lower(), -1),
                                int(mk["oid"]), int(tk["oid"])))
    out = {}
    cols = ["time", "px", "sz", "taker_buys", "maker", "taker", "maker_oid", "taker_oid"]
    for c, r in rows.items():
        d = pd.DataFrame(r, columns=cols)
        if len(d):
            d["time_ns"] = pd.to_datetime(d.pop("time")).astype("datetime64[ns]").astype("int64")
            d = d.sort_values("time_ns", kind="stable").reset_index(drop=True)
        else:
            d["time_ns"] = d.pop("time").astype("int64")
        out[c] = d
    return out


def add_markouts(tr: pd.DataFrame, horizon_s: float = 10.0) -> pd.DataFrame:
    """Maker markout in bps against a mid proxy `horizon_s` later: the average of the last
    buy-aggressor price (an ask) and the last sell-aggressor price (a bid) at that time.  The
    archive has no top-of-book stream, so this stands in for the true mid used on the 2026 data."""
    tr = tr.sort_values("time_ns", kind="stable").reset_index(drop=True)
    t, px, buy = tr.time_ns.to_numpy(), tr.px.to_numpy(), tr.taker_buys.to_numpy()
    tgt = t + int(horizon_s * NS)
    mid = np.full(len(tr), np.nan)
    tb, pb, ts, ps = t[buy], px[buy], t[~buy], px[~buy]
    if len(tb) and len(ts):
        ib, is_ = np.searchsorted(tb, tgt, "right") - 1, np.searchsorted(ts, tgt, "right") - 1
        ok = (ib >= 0) & (is_ >= 0) & (tgt <= t[-1])
        mid[ok] = (pb[ib[ok]] + ps[is_[ok]]) / 2
    s_maker = np.where(buy, -1.0, 1.0)              # the maker sold when the taker bought
    tr[f"markout_{int(horizon_s)}_bps"] = s_maker * (mid - px) / px * 1e4
    tr["maker_sold"] = buy
    return tr


def fix_sets(fills: pd.DataFrame, cutoff_ns: int, top_k: int = 10, n_min_taker: int = 30):
    """(top maker ids, taker type Series) from the fills before the cutoff."""
    from analysis.fixedset import mm_set
    from analysis.longwindow import _type_takers
    pre = fills[(fills.time_ns < cutoff_ns) & fills.markout_10_bps.notna()]
    f = mm_set(pre)
    top = list(f[f.is_mm].sort_values("volume", ascending=False).index[:top_k])
    types = _type_takers(pre, "markout_10_bps", n_min_taker)
    return top, types


# --------------------------------------------------------------------------------------------
# order statuses -> one row per resting order
# --------------------------------------------------------------------------------------------

def read_orders_day(orders_dir: Path, date: str, coin: str) -> dict[str, np.ndarray]:
    """The open / cancel / filled records of one day, as compact arrays in time order."""
    from analysis.orders_probe import RECORD_DTYPE, decode_price
    keep_ids = np.array((OPEN, FILLED) + CANCEL_IDS, dtype=np.uint8)
    parts = []
    for h in range(24):
        f = Path(orders_dir) / date / f"{coin.lower()}_{h:02d}.data.gz"
        if not f.exists():
            continue
        with gzip.open(f, "rb") as fh:
            raw = fh.read()
        a = np.frombuffer(raw, dtype=RECORD_DTYPE, count=len(raw) // 54)
        a = a[np.isin(a["statusId"], keep_ids)]
        parts.append({"ts": a["ts"].astype(np.int64), "oid": a["oid"].astype(np.int64), "user": a["userId"].astype(np.int64),
                      "status": a["statusId"].copy(), "is_ask": a["isAsk"].copy(), "px": decode_price(a["limitPx"])})
        del a, raw
    if not parts:
        return {}
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def order_table(rec: dict[str, np.ndarray]) -> pd.DataFrame:
    """One row per order with an `open` record: oid, user, is_ask, px, open_ts, end_ts, kind
    (0 still resting at the end of the data, 1 cancelled, 2 filled).  The last end record wins,
    so an order that is partly filled and then cancelled counts as cancelled."""
    is_open = rec["status"] == OPEN
    o = pd.DataFrame({"oid": rec["oid"][is_open], "user": rec["user"][is_open], "is_ask": rec["is_ask"][is_open],
                      "px": rec["px"][is_open], "open_ts": rec["ts"][is_open]}).drop_duplicates("oid", keep="first")
    e = pd.DataFrame({"oid": rec["oid"][~is_open], "end_ts": rec["ts"][~is_open],
                      "end_status": rec["status"][~is_open]}).drop_duplicates("oid", keep="last")
    # nullable integers through the merge: a float column would round nanosecond timestamps
    e = e.astype({"end_ts": "Int64", "end_status": "Int64"})
    t = o.merge(e, on="oid", how="left")
    none = t.end_status.isna().to_numpy()
    t["kind"] = np.where(none, 0, np.where(t.end_status.fillna(0).to_numpy(dtype=np.int64) == FILLED, 2, 1)).astype(np.int8)
    t["end_ts"] = t.end_ts.fillna(INF).to_numpy(dtype=np.int64)
    return t.drop(columns="end_status")


class Side:
    """The resting orders of one side of the book, indexed so that "which orders were live at
    time t near price p" is a small search: short-lived orders by their opening time, long-lived
    ones by the minutes they span."""

    def __init__(self, t: pd.DataFrame, top: set, day0: int):
        t = t.sort_values("open_ts", kind="stable")
        self.open, self.end = t.open_ts.to_numpy(), t.end_ts.to_numpy()
        self.px, self.kind = t.px.to_numpy(), t.kind.to_numpy()
        self.grp = t.user.isin(top).to_numpy().astype(np.int64)             # 1 top, 0 rest
        self.f_first, self.f_last = t.f_first.to_numpy(), t.f_last.to_numpy()
        life = np.where(self.end == INF, INF, self.end - self.open)
        long_idx = np.nonzero(life > LONG_NS)[0]
        self.is_short = life <= LONG_NS
        # minute index over the long-lived orders (CSR): bucket m holds every long order live during minute m
        self.day0 = day0
        m0 = np.clip((self.open[long_idx] - day0) // LONG_NS, 0, 1440)
        m1 = np.clip((np.minimum(self.end[long_idx], day0 + DAY_NS + LONG_NS) - day0) // LONG_NS, 0, 1440)
        reps = (m1 - m0 + 1).astype(np.int64)
        bucket = np.repeat(m0, reps) + (np.arange(reps.sum()) - np.repeat(np.cumsum(reps) - reps, reps))
        order = np.argsort(bucket, kind="stable")
        self.long_members = np.repeat(long_idx, reps)[order]
        self.long_ptr = np.searchsorted(bucket[order], np.arange(1442), "left")

    def live(self, t_ref: int, p: float, band: float) -> np.ndarray:
        """Indices of the orders live at t_ref (opened at or before it, not yet ended) within the band of p."""
        lo, hi = np.searchsorted(self.open, t_ref - LONG_NS, "left"), np.searchsorted(self.open, t_ref, "right")
        s = slice(lo, hi)
        a = lo + np.nonzero(self.is_short[s] & (self.end[s] > t_ref) & (np.abs(self.px[s] / p - 1) <= band))[0]
        m = int(min(max((t_ref - self.day0) // LONG_NS, 0), 1440))
        c = self.long_members[self.long_ptr[m]:self.long_ptr[m + 1]]
        b = c[(self.open[c] <= t_ref) & (self.end[c] > t_ref) & (np.abs(self.px[c] / p - 1) <= band)]
        return np.concatenate([a, b]) if len(b) else a

    def count(self, t_ref: int, p: float, band: float, windows_ns) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(at risk by group [2], cancelled within each window by group [W, 2], filled likewise)."""
        i = self.live(t_ref, p, band)
        g = self.grp[i]
        n = np.bincount(g, minlength=2)
        canc, fill = np.zeros((len(windows_ns), 2), np.int64), np.zeros((len(windows_ns), 2), np.int64)
        if len(i):
            end, kind, ff, fl = self.end[i], self.kind[i], self.f_first[i], self.f_last[i]
            for w, d in enumerate(windows_ns):
                canc[w] = np.bincount(g[(kind == 1) & (end <= t_ref + d)], minlength=2)
                fill[w] = np.bincount(g[((ff > t_ref) & (ff <= t_ref + d)) | ((fl > t_ref) & (fl <= t_ref + d))], minlength=2)
        return n, canc, fill


# --------------------------------------------------------------------------------------------
# events
# --------------------------------------------------------------------------------------------

def triggers_of(fills: pd.DataFrame, types: pd.Series) -> pd.DataFrame:
    """One row per aggressive order by a typed benign (0) or toxic (2) taker."""
    f = fills[fills.taker.map(types).isin([0, 2]).to_numpy()]
    if f.empty:
        return pd.DataFrame(columns=["taker_oid", "t0", "buy", "p_star", "notional", "n_px", "taker", "type", "since_same_s", "since_toxic_s"])
    f = f.assign(ntl=f.px * f.sz)
    g = f.groupby("taker_oid", sort=False)
    t = pd.DataFrame({"t0": g.time_ns.min(), "buy": g.taker_buys.first(), "px_max": g.px.max(), "px_min": g.px.min(),
                      "notional": g.ntl.sum(), "n_px": g.px.nunique(), "taker": g.taker.first()}).reset_index()
    t["p_star"] = np.where(t.buy, t.px_max, t.px_min)
    t["type"] = t.taker.map(types).astype(int)
    t = t.drop(columns=["px_max", "px_min"]).sort_values("t0", kind="stable").reset_index(drop=True)
    # how long since this wallet last traded, and since any toxic wallet did (strictly earlier block)
    prev = t.groupby("taker").t0.shift()
    t["since_same_s"] = ((t.t0 - prev) / NS).fillna(np.inf)
    tox_t = np.unique(t.t0.to_numpy()[(t.type == 2).to_numpy()])
    i = np.searchsorted(tox_t, t.t0.to_numpy(), "left") - 1
    t["since_toxic_s"] = np.where(i >= 0, (t.t0.to_numpy() - tox_t[np.maximum(i, 0)]) / NS, np.inf)
    return t


def day_events(orders: pd.DataFrame, fills: pd.DataFrame, top: set, types: pd.Series, day0: int,
               band_bps: float = 2.0, deltas_s=DELTAS_S, max_triggers: int = 50_000, seed: int = 0) -> pd.DataFrame:
    """Per event: the at-risk, cancelled and filled counts for top and rest makers, on the hit and
    the other side, after the trade (post) and in the same window before it (pre)."""
    band = band_bps / 1e4
    windows = [int(d * NS) for d in deltas_s]
    fm = fills.groupby("maker_oid").time_ns.agg(["min", "max"]).astype("Int64")       # nullable: no float rounding of ns
    orders = orders.assign(f_first=orders.oid.map(fm["min"]).fillna(-1).to_numpy(dtype=np.int64),
                           f_last=orders.oid.map(fm["max"]).fillna(-1).to_numpy(dtype=np.int64))
    asks, bids = Side(orders[orders.is_ask], top, day0), Side(orders[~orders.is_ask], top, day0)
    trig = triggers_of(fills, types)
    lo, hi = day0 + max(windows) + LONG_NS, day0 + DAY_NS - max(windows)      # room for the pre window and the outcome
    trig = trig[(trig.t0 >= lo) & (trig.t0 <= hi)]
    if len(trig) > max_triggers:
        trig = trig.sample(max_triggers, random_state=seed).sort_values("t0", kind="stable")
    trig = trig.reset_index(drop=True)
    n, W = len(trig), len(windows)
    # [event, phase (0 post, 1 pre), side (0 hit, 1 other), window, group (0 rest, 1 top)]
    live, canc, fill = (np.zeros((n, 2, 2, W, 2), np.int64) for _ in range(3))
    quiet = np.zeros(n, bool)
    tb, pb = fills.time_ns.to_numpy()[fills.taker_buys.to_numpy()], fills.px.to_numpy()[fills.taker_buys.to_numpy()]
    ts, ps = fills.time_ns.to_numpy()[~fills.taker_buys.to_numpy()], fills.px.to_numpy()[~fills.taker_buys.to_numpy()]
    for k, (t0, buy, p) in enumerate(zip(trig.t0.to_numpy(), trig.buy.to_numpy(), trig.p_star.to_numpy())):
        for s, side in enumerate((asks, bids) if buy else (bids, asks)):
            a, c, f = side.count(t0, p, band, windows)
            live[k, 0, s], canc[k, 0, s], fill[k, 0, s] = a[None, :], c, f
            for w, d in enumerate(windows):
                a, c, f = side.count(t0 - d, p, band, [d])
                live[k, 1, s, w], canc[k, 1, s, w], fill[k, 1, s, w] = a, c[0], f[0]
        tt, pp = (tb, pb) if buy else (ts, ps)
        i0, i1 = np.searchsorted(tt, t0, "right"), np.searchsorted(tt, t0 + NS, "right")
        quiet[k] = i1 == i0 or (pp[i0:i1].max() <= p if buy else pp[i0:i1].min() >= p)
    out = trig[["t0", "type", "buy", "notional", "n_px", "since_same_s", "since_toxic_s"]].copy()
    out["quiet"] = quiet
    cols = {}
    for ph, phase in enumerate(("post", "pre")):
        for s, side in enumerate(("hit", "other")):
            for w, d in enumerate(deltas_s):
                for g, grp in enumerate(("rest", "top")):
                    base = f"{phase}_{side}_{dlabel(d)}_{grp}"
                    cols[base + "_n"], cols[base + "_c"], cols[base + "_f"] = live[:, ph, s, w, g], canc[:, ph, s, w, g], fill[:, ph, s, w, g]
    return pd.concat([out, pd.DataFrame(cols, index=out.index)], axis=1)


# --------------------------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------------------------

def _rates(S: pd.DataFrame, base: str) -> dict:
    """S: sums by taker type (index 0 benign, 2 toxic).  Cancel rates and the contrasts."""
    r = {}
    for grp in ("top", "rest"):
        for ty, name in ((2, "tox"), (0, "ben")):
            nn = S.at[ty, f"{base}_{grp}_n"] if ty in S.index else 0
            r[f"{grp}_{name}"] = S.at[ty, f"{base}_{grp}_c"] / nn if nn > 0 else np.nan
        r[f"d_{grp}"] = r[f"{grp}_tox"] - r[f"{grp}_ben"]
    r["did"] = r["d_top"] - r["d_rest"]
    return r


def summarise(ev: pd.DataFrame, deltas_s=DELTAS_S, n_boot: int = 200, seed: int = 0) -> pd.DataFrame:
    """Cancel rates by taker type and maker group, toxic minus benign (d_top, d_rest), top minus
    rest (did), for post and pre and for post minus pre; standard errors from a bootstrap over
    5-minute blocks."""
    rng = np.random.default_rng(seed)
    med = ev.notional.median() if len(ev) else 0.0
    variants = {"all": np.ones(len(ev), bool), "small": ((ev.n_px == 1) & (ev.notional <= med)).to_numpy(), "quiet": ev.quiet.to_numpy()}
    if "since_same_s" in ev.columns:
        # the wallet has not traded for a minute and no toxic wallet for 5 s: nothing about a toxic wallet is on
        # the tape in the window before the trade, so `pre` is a clean placebo and `post` is the first reaction
        variants["isolated"] = ((ev.since_same_s >= 60) & (ev.since_toxic_s >= 5)).to_numpy()
        # the wallet traded in the last 5 s: its identity was already public before this trade
        variants["repeat"] = (ev.since_same_s < 5).to_numpy()
    num = [c for c in ev.columns if c[-2:] in ("_n", "_c", "_f")]
    rows = []
    for vname, mask in variants.items():
        e = ev[mask]
        if e.empty:
            continue
        B = e.assign(block=e.t0 // (300 * NS)).groupby(["block", "type"])[num].sum()
        blocks = B.index.get_level_values(0).unique().to_numpy()
        wide = B.unstack("type").reindex(blocks).fillna(0.0)                 # one row per block

        def table(w: pd.DataFrame) -> pd.DataFrame:
            return w.sum().unstack("type").T                                  # index: type, columns: counts

        draws = [table(wide.iloc[rng.integers(0, len(wide), len(wide))]) for _ in range(n_boot)] if len(wide) > 1 else []
        S = table(wide)
        for side in ("hit", "other"):
            for d in deltas_s:
                est = {ph: _rates(S, f"{ph}_{side}_{dlabel(d)}") for ph in ("post", "pre")}
                bs = [{ph: _rates(D, f"{ph}_{side}_{dlabel(d)}") for ph in ("post", "pre")} for D in draws]
                row = {"events": vname, "side": side, "window_s": d, "n_events": int(len(e)),
                       "n_toxic": int((e.type == 2).sum()), "n_benign": int((e.type == 0).sum())}
                for grp in ("top", "rest"):                            # resting orders near the price per event
                    for ty, name in ((2, "tox"), (0, "ben")):
                        nt = max(int((e.type == ty).sum()), 1)
                        row[f"atrisk_{grp}_{name}"] = S.at[ty, f"post_{side}_{dlabel(d)}_{grp}_n"] / nt if ty in S.index else np.nan
                for ph in ("post", "pre"):
                    for k, v in est[ph].items():
                        row[f"{ph}_{k}"] = v
                    for k in ("d_top", "d_rest", "did"):
                        row[f"{ph}_{k}_se"] = float(np.nanstd([b[ph][k] for b in bs])) if bs else np.nan
                for k in ("d_top", "d_rest", "did"):
                    row[f"net_{k}"] = est["post"][k] - est["pre"][k]
                    row[f"net_{k}_se"] = float(np.nanstd([b["post"][k] - b["pre"][k] for b in bs])) if bs else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


def print_summary(coin: str, s: pd.DataFrame) -> None:
    for vname in ("all", "small", "quiet", "isolated", "repeat"):
        v = s[(s.events == vname) & (s.side == "hit")]
        if v.empty:
            continue
        a = v.iloc[0]
        print(f"{coin} | {vname} events ({int(a.n_toxic):,} toxic, {int(a.n_benign):,} benign), hit side. Orders at risk per event, "
              f"top: toxic {a.atrisk_top_tox:.2f} benign {a.atrisk_top_ben:.2f}; rest: toxic {a.atrisk_rest_tox:.2f} benign {a.atrisk_rest_ben:.2f}", flush=True)
        for r in v.itertuples():
            print(f"    {r.window_s:>5.2f} s after  top: tox {r.post_top_tox:.3f} ben {r.post_top_ben:.3f} ({r.post_d_top:+.3f} ± {r.post_d_top_se:.3f}) | "
                  f"rest: tox {r.post_rest_tox:.3f} ben {r.post_rest_ben:.3f} ({r.post_d_rest:+.3f} ± {r.post_d_rest_se:.3f})", flush=True)
            print(f"           before top: tox {r.pre_top_tox:.3f} ben {r.pre_top_ben:.3f} ({r.pre_d_top:+.3f} ± {r.pre_d_top_se:.3f}) | "
                  f"rest: tox {r.pre_rest_tox:.3f} ben {r.pre_rest_ben:.3f} ({r.pre_d_rest:+.3f} ± {r.pre_d_rest_se:.3f}) | "
                  f"top-rest: after {r.post_did:+.3f} ± {r.post_did_se:.3f}, before {r.pre_did:+.3f} ± {r.pre_did_se:.3f}", flush=True)


# --------------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------------

def _fills_day(a):
    trades_dir, date, coins, addr2id = a
    return date, read_trades_day(trades_dir, date, coins, addr2id)


def _events_day(a):
    orders_dir, date, coin, fills_day, top, types, kw = a
    rec = read_orders_day(orders_dir, date, coin)
    if not rec or fills_day.empty:
        return date, None
    day0 = int(pd.Timestamp(f"{date[:4]}-{date[4:6]}-{date[6:]}").value)
    ev = day_events(order_table(rec), fills_day, set(top), types, day0, **kw)
    return date, ev


def main():
    import argparse
    import sys
    from concurrent.futures import ProcessPoolExecutor
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis.orders_probe import read_maps
    ap = argparse.ArgumentParser()
    ap.add_argument("--zenodo", default="data/raw/zenodo", help="holds mapdir.tar.xz, orders/<date>/<coin>_<HH>.data.gz, trades/<date>/<H>.gz")
    ap.add_argument("--results", default="results/zenodo_2025_12")
    ap.add_argument("--coins", default="SOL,ETH,BTC")
    ap.add_argument("--cutoff", default="2025-12-15", help="makers and taker labels use the days before it; events are scored from it")
    ap.add_argument("--band-bps", type=float, default=2.0)
    ap.add_argument("--max-triggers", type=int, default=50_000, help="events per coin-day (a random sample above this)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--days", default="", help="optional first-last (YYYYMMDD-YYYYMMDD) restriction of the scored days")
    args = ap.parse_args()
    z, res = Path(args.zenodo), Path(args.results)
    res.mkdir(parents=True, exist_ok=True)
    cache = z / "cache"
    cache.mkdir(exist_ok=True)
    coins = [c.upper() for c in args.coins.split(",")]
    cutoff_ns = int(pd.Timestamp(args.cutoff).value)
    dates = sorted(p.name for p in (z / "trades").iterdir() if p.is_dir() and p.name.isdigit())
    # ---- 1. fills for the month (cached)
    missing = [c for c in coins if not (cache / f"fills_{c}.parquet").exists()]
    if missing:
        users = read_maps(z / "mapdir.tar.xz")["users"]
        addr2id = dict(zip(users.address.str.lower(), users.id.astype(int)))
        print(f"reading trades for {missing} over {len(dates)} days", flush=True)
        with ProcessPoolExecutor(args.jobs) as ex:
            days = dict(ex.map(_fills_day, [(z / "trades", d, missing, addr2id) for d in dates]))
        for c in missing:
            f = add_markouts(pd.concat([days[d][c] for d in dates], ignore_index=True))
            f.to_parquet(cache / f"fills_{c}.parquet", index=False)
            print(f"{c}: {len(f):,} fills, {pd.Timestamp(f.time_ns.min())} to {pd.Timestamp(f.time_ns.max())}", flush=True)
    summaries = []
    for c in coins:
        fills = pd.read_parquet(cache / f"fills_{c}.parquet")
        top, types = fix_sets(fills, cutoff_ns)
        if types is None or not top:
            print(f"{c}: not enough fills before the cutoff"); continue
        post = fills[fills.time_ns >= cutoff_ns]
        ty = post.taker.map(types)
        is_top = post.maker.isin(top)
        print(f"{c} | before {args.cutoff}: {len(types):,} takers typed, top-10 makers hold {fills[fills.time_ns < cutoff_ns].maker.isin(top).mean():.1%} of fills. "
              f"After it: top-10 share of benign / toxic takers' fills {is_top[ty == 0].mean():.3f} / {is_top[ty == 2].mean():.3f}", flush=True)
        score = [d for d in dates if pd.Timestamp(d).value >= cutoff_ns and (z / "orders" / d).is_dir()]
        if args.days:
            a, b = args.days.split("-")
            score = [d for d in score if a <= d <= b]
        day_ns = fills.time_ns // DAY_NS
        kw = dict(band_bps=args.band_bps, max_triggers=args.max_triggers)
        tasks = [(z / "orders", d, c, fills[day_ns == pd.Timestamp(d).value // DAY_NS], top, types, kw) for d in score]
        with ProcessPoolExecutor(args.jobs) as ex:
            evs = [e for _, e in ex.map(_events_day, tasks) if e is not None and len(e)]
        if not evs:
            print(f"{c}: no events"); continue
        ev = pd.concat(evs, ignore_index=True)
        ev.insert(0, "date", pd.to_datetime(ev.t0).dt.strftime("%Y%m%d"))
        ev.to_parquet(cache / f"cancel_events_{c}.parquet", index=False)
        s = summarise(ev)
        s.insert(0, "coin", c)
        print_summary(c, s)
        summaries.append(s)
    if summaries:
        pd.concat(summaries, ignore_index=True).to_csv(res / "cancels.csv", index=False)
        print("wrote", res / "cancels.csv")


if __name__ == "__main__":
    main()
