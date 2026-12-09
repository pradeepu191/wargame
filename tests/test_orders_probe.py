"""The archive probe on a synthetic archive laid out as SCHEMA.md describes."""
import gzip
import io
import json
import tarfile

import numpy as np
import pandas as pd

from analysis.orders_probe import RECORD_DTYPE, decode_price, probe


def enc(v, dec=2):
    return (dec << 29) | int(round(v * 10 ** dec))


def add(tf, name, data: bytes):
    ti = tarfile.TarInfo(name); ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))


def test_price_decoding_matches_the_schema_example():
    assert abs(decode_price(np.array([(2 << 29) | 9654321], dtype=np.uint32))[0] - 96543.21) < 1e-9


def test_probe_joins_trades_to_orders(tmp_path, capsys):
    t0 = pd.Timestamp("2025-12-01T00:00:00").value
    users = [f"0x{i:040x}" for i in range(5)]
    recs, trades = [], []
    for k in range(200):                                    # maker order k: open, then cancelled or filled
        oid, ts = 1000 + 2 * k, t0 + k * 10_000_000
        maker = k % 3
        recs.append((ts, maker, 1, True, oid, 0))
        if k % 4 == 0:                                      # filled by taker order oid + 1
            recs.append((ts + 5_000_000, 3 + k % 2, 5, False, oid + 1, 0))
            recs.append((ts + 5_000_000, maker, 5, True, oid, 5))
            trades.append({"coin": "SOL", "side": "B", "time": str(pd.Timestamp(ts + 5_000_000).isoformat()), "px": "135.25", "sz": "1.0",
                           "hash": "0x0", "trade_dir_override": "Na",
                           "side_info": [{"user": users[maker], "start_pos": "0", "oid": oid, "twap_id": None, "cloid": None},
                                         {"user": users[3 + k % 2], "start_pos": "0", "oid": oid + 1, "twap_id": None, "cloid": None}]})
            trades.append({"coin": "BTC", "side": "B", "time": trades[-1]["time"], "px": "9", "sz": "1", "side_info": []})
        else:
            recs.append((ts + 300_000_000, maker, 2, True, oid, 300))
    recs.sort(key=lambda r: r[0])
    arr = np.zeros(len(recs), dtype=RECORD_DTYPE)
    for i, (ts, u, st, ask, oid, td) in enumerate(recs):
        arr[i]["ts"], arr[i]["userId"], arr[i]["statusId"], arr[i]["isAsk"], arr[i]["oid"], arr[i]["timestampDiff"] = ts, u, st, ask, oid, td
        arr[i]["limitPx"] = enc(135.25)
    with tarfile.open(tmp_path / "sol_orders_202512.tar.xz", "w:xz") as tf:
        add(tf, "order_statuses/20251201/sol_00_rejected.data.gz", gzip.compress(b""))
        add(tf, "order_statuses/20251201/sol_00.data.gz", gzip.compress(arr.tobytes()))
    with tarfile.open(tmp_path / "trades_2025_12.tar", "w") as tf:
        add(tf, "trades/20251201/0.gz", gzip.compress("\n".join(json.dumps(t) for t in trades).encode()))
    with tarfile.open(tmp_path / "mapdir.tar.xz", "w:xz") as tf:
        add(tf, "mapdir/statuses.csv", b"open,1\ncanceled,2\nfilled,5\n")
        add(tf, "mapdir/tifs.csv", b"Alo,0\n")
        add(tf, "mapdir/order_types.csv", b"Limit,0\n")
        add(tf, "mapdir/users.csv", "\n".join(f"{u},{i}" for i, u in enumerate(users)).encode())
    r = probe(tmp_path, "sol")
    assert r["n_opened"] == 200 and abs(r["share_cancelled"] - 0.75) < 1e-9
    assert r["n_trades"] == 50 and r["maker_found"] == 1.0 and r["taker_found"] == 1.0
    assert r["maker_users_agree"] == 1.0 and r["taker_users_agree"] == 1.0 and r["fill_match"] == 1.0
    assert "under 1 s: 100.0%" in capsys.readouterr().out
