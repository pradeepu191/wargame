"""First look at the order-level archive (Zenodo 18184441), before any analysis is built on it.

Reads ONE hour of one coin's order statuses straight out of <coin>_orders_202512.tar.xz (the first
hour in the archive, so only the start of the xz stream is decompressed), the same hour of
trades_2025_12.tar, and the lookup tables in mapdir.tar.xz.  Prints what the cancellation analysis
needs to know and cannot assume:

  * how the archives are laid out inside (member names, sizes)
  * the status / time-in-force / order-type mix, and how many records an hour holds
  * order lifecycles: of the orders opened in the hour, how many end cancelled, filled, or neither,
    and how long cancelled orders lived
  * how concentrated order placement is (share of the ten most active users)
  * whether trades join to orders: does each trade's maker and taker order id appear in the order
    stream, with which status, how far apart in time, and do the user ids agree

Light enough for a login node (one hour of SOL is about a million records).

    python analysis/orders_probe.py --coin sol
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

RECORD_DTYPE = np.dtype([
    ("ts", "<u8"), ("userId", "<u4"), ("isBuilder", "?"), ("statusId", "<u1"), ("isAsk", "?"),
    ("limitPx", "<u4"), ("sz", "<u4"), ("oid", "<u8"), ("timestampDiff", "<u4"), ("triggerCondition", "<i4"),
    ("triggered", "?"), ("isTrigger", "?"), ("hasChildren", "?"), ("isPositionTpsl", "?"), ("reduceOnly", "?"),
    ("orderTypeId", "<u1"), ("tifId", "<u1"), ("triggerPx", "<u4"), ("origSz", "<u4"),
])
assert RECORD_DTYPE.itemsize == 54
_POW = np.array([1, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7])


def decode_price(x: np.ndarray) -> np.ndarray:
    """Top 3 bits: decimals; bottom 29: integer value.  float64 (the authors' reader uses float32)."""
    x = x.astype(np.uint32)
    return (x & 0x1FFFFFFF) / _POW[x >> 29]


def read_maps(mapdir_tar: Path) -> dict:
    """statuses / order_types / tifs as {id: label}; users as a DataFrame(address, id)."""
    out = {}
    with tarfile.open(mapdir_tar, "r:*") as tf:
        for m in tf:
            name = Path(m.name).name
            if not m.isfile() or not name.endswith(".csv"):
                continue
            df = pd.read_csv(tf.extractfile(m), header=None, names=["label", "id"], keep_default_na=False)
            key = name[:-4]
            out[key] = df.rename(columns={"label": "address"}) if key == "users" else dict(zip(df["id"], df["label"]))
    return out


def first_order_hours(orders_tar: Path, coin: str, n_hours: int = 1, show: int = 6):
    """Stream the tar.xz from its start and return the first n accepted-order hours:
    [(date, hour, structured array)], plus the first few member names with sizes."""
    pat = re.compile(rf"(\d{{8}})/{coin.lower()}_(\d{{2}})\.data\.gz$")
    listing, hours = [], []
    with tarfile.open(orders_tar, "r|*") as tf:
        for m in tf:
            if len(listing) < show:
                listing.append((m.name, m.size))
            g = pat.search(m.name)
            if g and m.isfile():
                raw = gzip.decompress(tf.extractfile(m).read())
                hours.append((g.group(1), int(g.group(2)), np.frombuffer(raw, dtype=RECORD_DTYPE, count=len(raw) // 54)))
                if len(hours) >= n_hours:
                    break
    return hours, listing


def trades_for_hour(trades_tar: Path, date: str, hour: int, coin: str, show: int = 4):
    """One hour of one coin's trades from the (uncompressed) monthly tar, flattened:
    time_ns, px, sz, side, and for the maker and the taker (taker = larger oid): user, oid."""
    pat = re.compile(rf"{date}/{hour}\.gz$")
    listing, rows, sample = [], [], None
    with tarfile.open(trades_tar, "r:") as tf:
        for m in tf:
            if len(listing) < show:
                listing.append((m.name, m.size))
            if not (m.isfile() and pat.search(m.name)):
                continue
            for line in io.TextIOWrapper(gzip.GzipFile(fileobj=tf.extractfile(m)), encoding="utf-8"):
                if f'"{coin.upper()}"' not in line:
                    continue
                t = json.loads(line)
                if t.get("coin", "").upper() != coin.upper() or len(t.get("side_info", [])) != 2:
                    continue
                sample = sample or t
                a, b = t["side_info"]
                mk, tk = (a, b) if a["oid"] < b["oid"] else (b, a)
                rows.append((pd.Timestamp(t["time"]).value, float(t["px"]), float(t["sz"]), t["side"],
                             mk["user"].lower(), int(mk["oid"]), tk["user"].lower(), int(tk["oid"]),
                             t["side_info"][0]["oid"] < t["side_info"][1]["oid"]))
            break
    cols = ["time_ns", "px", "sz", "side", "maker", "maker_oid", "taker", "taker_oid", "first_is_maker"]
    return pd.DataFrame(rows, columns=cols), listing, sample


def q(x, ps=(0.1, 0.5, 0.9, 0.99)) -> str:
    x = np.asarray(x, dtype=float)
    return "n/a" if len(x) == 0 else ", ".join(f"p{int(p * 100)} {np.quantile(x, p):,.0f}" for p in ps)


def lifecycle(rec: np.ndarray, statuses: dict) -> pd.DataFrame:
    """One row per order id seen in the hour: user, side, whether it has an `open` record here,
    its last status, and the time from its first to its last record."""
    d = pd.DataFrame({"oid": rec["oid"].astype(np.int64), "ts": rec["ts"].astype(np.int64), "status": rec["statusId"],
                      "user": rec["userId"], "is_ask": rec["isAsk"]})
    d = d.sort_values(["oid", "ts"], kind="stable")
    g = d.groupby("oid", sort=False)
    out = pd.DataFrame({"user": g.user.first(), "is_ask": g.is_ask.first(), "n_records": g.size(),
                        "first_status": g.status.first(), "last_status": g.status.last(),
                        "t_first": g.ts.first(), "t_last": g.ts.last()})
    out["has_open"] = (d.status == 1).groupby(d.oid, sort=False).any()
    out["last_label"] = out.last_status.map(statuses).fillna(out.last_status.astype(str))
    return out


def probe(zenodo: Path, coin: str, n_hours: int = 1) -> dict:
    """Run the checks, print them, and return the headline numbers (used by the test)."""
    maps = read_maps(zenodo / "mapdir.tar.xz")
    statuses, tifs, types = maps.get("statuses", {}), maps.get("tifs", {}), maps.get("order_types", {})
    users = maps["users"]
    print(f"mapdir: {len(statuses)} statuses, {len(tifs)} tifs, {len(types)} order types, {len(users):,} users")
    hours, listing = first_order_hours(zenodo / f"{coin.lower()}_orders_202512.tar.xz", coin, n_hours)
    print(f"\n{coin.lower()}_orders_202512.tar.xz, first members:")
    for name, size in listing:
        print(f"    {name}   {size / 1e6:,.1f} MB")
    if not hours:
        print("no accepted-order member matched <date>/<coin>_<HH>.data.gz: the layout differs, send this listing")
        return {}
    res = {}
    for date, hour, rec in hours:
        ts = rec["ts"].astype(np.int64)
        print(f"\n=== {coin.upper()} {date} hour {hour:02d}: {len(rec):,} records, "
              f"{pd.Timestamp(ts.min())} to {pd.Timestamp(ts.max())}, in time order: {bool((np.diff(ts) >= 0).all())}")
        for label, col, mp in (("status", "statusId", statuses), ("time in force", "tifId", tifs), ("order type", "orderTypeId", types)):
            vc = pd.Series(rec[col]).map(mp).fillna("?").value_counts(normalize=True)
            print(f"  {label}: " + ", ".join(f"{k} {v:.1%}" for k, v in vc.head(6).items()))
        px = decode_price(rec["limitPx"])
        print(f"  limit price: {q(px[px > 0], (0.01, 0.5, 0.99))};  users placing: {len(np.unique(rec['userId'])):,};  "
              f"order ids: {len(np.unique(rec['oid'])):,}")
        life = lifecycle(rec, statuses)
        opened = life[life.has_open]
        print(f"  orders with an `open` record this hour: {len(opened):,} ({len(opened) / max(len(life), 1):.1%} of order ids)")
        print("    they end the hour as: " + ", ".join(f"{k} {v:.1%}" for k, v in opened.last_label.value_counts(normalize=True).head(6).items()))
        canc = opened[opened.last_label == "canceled"]
        ms = (canc.t_last - canc.t_first) / 1e6
        print(f"    lifetime of the cancelled ones, ms: {q(ms)};  under 1 s: {(ms < 1000).mean():.1%}")
        td = rec["timestampDiff"][rec["statusId"] == 2]
        print(f"    timestampDiff on `canceled` records, ms: {q(td)}  (should agree with the line above)")
        top = opened.user.value_counts(normalize=True)
        print(f"    ten most active users place {top.head(10).sum():.1%} of opened orders (the first alone {top.iloc[0]:.1%})")
        res.update(n_records=len(rec), n_opened=len(opened), share_cancelled=float((opened.last_label == "canceled").mean()))
        # ---- do trades join to orders?
        tr, tlisting, sample = trades_for_hour(zenodo / "trades_2025_12.tar", date, hour, coin)
        print("  trades_2025_12.tar, first members: " + "; ".join(f"{n} ({s / 1e6:,.1f} MB)" for n, s in tlisting))
        if tr.empty:
            print(f"  no {coin.upper()} trades found for {date}/{hour}.gz: check the member names above")
            continue
        print(f"  {len(tr):,} {coin.upper()} trades;  side_info[0] is the maker (smaller oid) in {tr.first_is_maker.mean():.1%};  keys: {sorted(sample)}")
        oid_set = life.index
        addr2id = dict(zip(users.address.str.lower(), users.id))
        for who in ("maker", "taker"):
            found = tr[f"{who}_oid"].isin(oid_set)
            last = tr[f"{who}_oid"].map(life.last_label)
            uid_trade = tr[who].map(addr2id)
            uid_order = tr[f"{who}_oid"].map(life.user)
            agree = (uid_trade == uid_order)[found & uid_trade.notna()]
            print(f"    {who} order id found in the order stream: {found.mean():.1%};  address in users.csv: {uid_trade.notna().mean():.1%};  "
                  f"user ids agree: {agree.mean() if len(agree) else float('nan'):.1%};  last status: "
                  + ", ".join(f"{k} {v:.1%}" for k, v in last.value_counts(normalize=True).head(4).items()))
            res[f"{who}_found"] = float(found.mean())
            res[f"{who}_users_agree"] = float(agree.mean()) if len(agree) else float("nan")
        # time between a trade and the nearest `filled` record of the maker's order
        fills = pd.DataFrame({"oid": rec["oid"].astype(np.int64), "ts": ts})[rec["statusId"] == 5].sort_values("ts")
        m = pd.merge_asof(tr.sort_values("time_ns"), fills.rename(columns={"oid": "maker_oid", "ts": "fill_ts"}),
                          left_on="time_ns", right_on="fill_ts", by="maker_oid", direction="nearest")
        gap = (m.fill_ts - m.time_ns).dropna() / 1e6
        print(f"    maker `filled` record nearest to each trade: matched {m.fill_ts.notna().mean():.1%};  fill minus trade time, ms: {q(gap, (0.01, 0.5, 0.99))}")
        n_filled = int((rec["statusId"] == 5).sum())
        print(f"    `filled` records {n_filled:,} against {2 * len(tr):,} trade sides")
        res.update(n_trades=len(tr), fill_match=float(m.fill_ts.notna().mean()))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zenodo", default="data/raw/zenodo")
    ap.add_argument("--coin", default="sol")
    ap.add_argument("--n-hours", type=int, default=1)
    args = ap.parse_args()
    probe(Path(args.zenodo), args.coin, args.n_hours)


if __name__ == "__main__":
    main()
