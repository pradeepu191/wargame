"""The cancellation analysis on synthetic orders and trades."""
import gzip
import json

import numpy as np
import pandas as pd

from analysis.cancels import (DAY_NS, INF, LONG_NS, NS, Side, add_markouts, day_events, order_table, read_orders_day,
                              read_trades_day, summarise, triggers_of)
from analysis.orders_probe import RECORD_DTYPE

DAY0 = int(pd.Timestamp("2025-12-20").value)


def test_live_orders_match_brute_force():
    rng = np.random.default_rng(0)
    n = 4000
    open_ts = DAY0 + rng.integers(0, 3600 * NS, n)
    life = np.where(rng.random(n) < 0.9, rng.integers(1, 5 * NS, n), rng.integers(LONG_NS, 1800 * NS, n))
    end = open_ts + life
    end[rng.random(n) < 0.02] = INF                                      # still resting at the end of the data
    t = pd.DataFrame({"oid": np.arange(n), "user": rng.integers(0, 20, n), "is_ask": True, "px": 100 + rng.integers(-20, 21, n) * 0.01,
                      "open_ts": open_ts, "end_ts": end, "kind": np.where(end == INF, 0, 1).astype(np.int8), "f_first": -1, "f_last": -1})
    s = Side(t, top={0, 1, 2}, day0=DAY0)
    ts = t.sort_values("open_ts", kind="stable").reset_index(drop=True)
    for t_ref in DAY0 + rng.integers(70 * NS, 3600 * NS, 60):
        got = np.sort(s.live(int(t_ref), 100.0, 5e-4))
        want = np.nonzero(((ts.open_ts <= t_ref) & (ts.end_ts > t_ref) & ((ts.px / 100.0 - 1).abs() <= 5e-4)).to_numpy())[0]
        assert np.array_equal(got, want)
    a, c, f = s.count(int(DAY0 + 1800 * NS), 100.0, 5e-4, [NS, 10 * NS])
    assert a.sum() > 0 and (c[1] >= c[0]).all() and (c <= a[None, :]).all()


def test_order_table_takes_the_last_end_record():
    rec = {"ts": np.array([1, 2, 3, 4, 5, 6], dtype=np.int64), "oid": np.array([10, 11, 12, 10, 11, 11], dtype=np.int64),
           "user": np.array([1, 2, 3, 1, 2, 2], dtype=np.int64), "status": np.array([1, 1, 1, 2, 5, 2], dtype=np.uint8),
           "is_ask": np.array([True, False, True, True, False, False]), "px": np.full(6, 100.0)}
    t = order_table(rec).set_index("oid")
    assert t.loc[10, "kind"] == 1 and t.loc[10, "end_ts"] == 4
    assert t.loc[11, "kind"] == 1 and t.loc[11, "end_ts"] == 6               # partly filled, then cancelled
    assert t.loc[12, "kind"] == 0 and t.loc[12, "end_ts"] == INF


def test_timestamps_keep_nanosecond_precision_through_the_joins():
    big = 1_766_188_800_123_456_789                                          # not representable as a float64
    rec = {"ts": np.array([big - 5, big], dtype=np.int64), "oid": np.array([10, 10], dtype=np.int64), "user": np.array([1, 1], dtype=np.int64),
           "status": np.array([1, 2], dtype=np.uint8), "is_ask": np.array([True, True]), "px": np.full(2, 100.0)}
    assert order_table(rec).end_ts.iloc[0] == big


def test_markout_sign_follows_the_maker():
    # taker buys at 100; ten seconds later trades print at 101 (ask) and 100.9 (bid): the maker who sold lost
    tr = pd.DataFrame({"time_ns": np.array([0, 5, 6, 30]) * NS, "px": [100.0, 101.0, 100.9, 101.0], "sz": 1.0,
                       "taker_buys": [True, True, False, True], "maker": 1, "taker": 2, "maker_oid": [1, 2, 3, 4], "taker_oid": [5, 6, 7, 8]})
    m = add_markouts(tr)
    assert m.markout_10_bps.iloc[0] < -90 and bool(m.maker_sold.iloc[0])


def synthetic_day(seed=0, n_events=1500, p_top_toxic=0.9):
    """Every 2 s a taker buys at 100.  Each maker has an ask at 100.01 opened 0.5 s earlier and a bid
    at 99.99.  After the trade a top maker cancels its ask within 50 ms with probability 0.9 if the
    taker is toxic and 0.2 otherwise; a rest maker with probability 0.2 either way.  Everything else
    is cancelled 1.5 s after the trade."""
    rng = np.random.default_rng(seed)
    top, rest = [1, 2, 3], [10, 11, 12, 13, 14, 15]
    types = pd.Series({100 + i: (2 if i % 2 else 0) for i in range(20)})
    orders, fills, oid = [], [], 1
    orders.append((oid, 15, True, 100.02, DAY0 + NS, INF, 0)); oid += 1      # one long-lived ask that never moves
    for k in range(n_events):
        t0 = DAY0 + (200 + 2 * k) * NS
        taker = 100 + int(rng.integers(0, 20))
        toxic = types[taker] == 2
        orders.append((oid, 10, True, 100.0, t0 - NS, t0, 2))                # the order the taker lifts
        fills.append((t0, 100.0, 1.0, True, 10, taker, oid, oid + 1)); oid += 2
        for m in top + rest:
            fast = rng.random() < (p_top_toxic if (m in top and toxic) else 0.2)
            orders.append((oid, m, True, 100.01, t0 - NS // 2, t0 + (NS // 20 if fast else 3 * NS // 2), 1)); oid += 1
            orders.append((oid, m, False, 99.99, t0 - NS // 2, t0 + 3 * NS // 2, 1)); oid += 1
    o = pd.DataFrame(orders, columns=["oid", "user", "is_ask", "px", "open_ts", "end_ts", "kind"]).astype({"kind": np.int8})
    f = pd.DataFrame(fills, columns=["time_ns", "px", "sz", "taker_buys", "maker", "taker", "maker_oid", "taker_oid"])
    return o, f, set(top), types


def test_triggers_collapse_fills_by_taker_order():
    f = pd.DataFrame({"time_ns": [5, 5, 9], "px": [100.0, 100.5, 99.0], "sz": [1.0, 2.0, 1.0], "taker_buys": [True, True, False],
                      "maker": [1, 2, 1], "taker": [7, 7, 8], "maker_oid": [1, 2, 3], "taker_oid": [50, 50, 60]})
    t = triggers_of(f, pd.Series({7: 2, 8: 0, 9: 1}))
    assert len(t) == 2 and t.loc[0, "p_star"] == 100.5 and t.loc[0, "n_px"] == 2 and abs(t.loc[0, "notional"] - 301.0) < 1e-9
    assert t.loc[1, "p_star"] == 99.0 and t.loc[1, "type"] == 0


def test_event_spacing_is_measured_before_sampling():
    f = pd.DataFrame({"time_ns": np.array([10, 12, 13, 80, 81]) * NS, "px": 100.0, "sz": 1.0, "taker_buys": True, "maker": 1,
                      "taker": [7, 8, 7, 8, 9], "maker_oid": [1, 2, 3, 4, 5], "taker_oid": [50, 51, 52, 53, 54]})
    t = triggers_of(f, pd.Series({7: 2, 8: 0, 9: 2}))
    assert np.isinf(t.since_same_s.iloc[0]) and t.since_same_s.iloc[2] == 3 and t.since_same_s.iloc[3] == 68
    assert np.isinf(t.since_toxic_s.iloc[0]) and t.since_toxic_s.iloc[1] == 2 and t.since_toxic_s.iloc[3] == 67 and t.since_toxic_s.iloc[4] == 68


def test_identity_driven_cancellation_is_recovered_and_absent_before_the_trade():
    o, f, top, types = synthetic_day()
    ev = day_events(o, f, top, types, DAY0)
    assert len(ev) == 1500 and ev.quiet.all()
    s = summarise(ev, n_boot=50)
    r = s[(s.events == "all") & (s.side == "hit") & (s.window_s == 0.1)].iloc[0]
    assert abs(r.post_top_tox - 0.9) < 0.04 and abs(r.post_top_ben - 0.2) < 0.04
    assert abs(r.post_d_rest) < 0.04 and r.post_did > 0.6
    assert abs(r.pre_did) < 0.02 and r.net_did > 0.6 and r.net_did_se < 0.05
    other = s[(s.events == "all") & (s.side == "other") & (s.window_s == 0.1)].iloc[0]
    assert other.post_top_tox == 0 and abs(other.post_did) < 1e-12
    late = s[(s.events == "all") & (s.side == "hit") & (s.window_s == 5.0)].iloc[0]
    assert late.post_top_tox > 0.99 and late.post_top_ben > 0.99          # everything is cancelled within 5 s
    iso = s[(s.events == "isolated") & (s.side == "hit") & (s.window_s == 0.1)]
    assert len(iso) == 0 or iso.n_events.iloc[0] < 1500                   # a taker every 2 s: few events are isolated
    assert abs(r.atrisk_top_tox - 3) < 1e-9 and abs(r.atrisk_rest_ben - 7) < 1e-9


def test_no_identity_reaction_gives_no_difference():
    o, f, top, types = synthetic_day(seed=1, p_top_toxic=0.2)
    s = summarise(day_events(o, f, top, types, DAY0), n_boot=50)
    r = s[(s.events == "all") & (s.side == "hit") & (s.window_s == 0.1)].iloc[0]
    assert abs(r.net_did) < 3 * r.net_did_se + 0.02


def test_archive_readers_round_trip(tmp_path):
    date = "20251220"
    (tmp_path / "orders" / date).mkdir(parents=True)
    (tmp_path / "trades" / date).mkdir(parents=True)
    a = np.zeros(4, dtype=RECORD_DTYPE)
    a["ts"] = DAY0 + np.array([1, 2, 3, 4]) * NS
    a["oid"], a["userId"], a["statusId"] = [7, 8, 7, 9], [3, 4, 3, 5], [1, 1, 2, 3]       # the last is a rejection
    a["isAsk"], a["limitPx"] = [True, False, True, True], (2 << 29) | 13525
    (tmp_path / "orders" / date / "sol_00.data.gz").write_bytes(gzip.compress(a.tobytes()))
    rec = read_orders_day(tmp_path / "orders", date, "SOL")
    assert len(rec["ts"]) == 3 and abs(rec["px"][0] - 135.25) < 1e-9
    t = order_table(rec).set_index("oid")
    assert t.loc[7, "kind"] == 1 and t.loc[8, "kind"] == 0
    tr = {"coin": "SOL", "side": "B", "time": "2025-12-20T00:00:02.500000001", "px": "135.25", "sz": "2", "hash": "0x0",
          "side_info": [{"user": "0xBB", "oid": 20}, {"user": "0xaa", "oid": 8}]}
    with gzip.open(tmp_path / "trades" / date / "0.gz", "wt") as fh:
        fh.write(json.dumps(tr) + "\n" + json.dumps({**tr, "coin": "BTC"}) + "\n")
    d = read_trades_day(tmp_path / "trades", date, ["SOL"], {"0xaa": 4, "0xbb": 6})["SOL"]
    assert len(d) == 1 and d.maker.iloc[0] == 4 and d.taker.iloc[0] == 6 and d.maker_oid.iloc[0] == 8
    assert d.time_ns.iloc[0] == DAY0 + 2 * NS + 500_000_001 and bool(d.taker_buys.iloc[0])
