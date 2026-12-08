"""Maker set and taker types fixed before a cutoff, scored after it."""
import numpy as np
import pandas as pd

from analysis.fixedset import fixed_set_table, mm_set
from tests.test_longwindow import DAY_MS, TOP, selecting_market


def with_trade_columns(tm, seed=0):
    rng = np.random.default_rng(seed)
    tm = tm.copy()
    tm["maker_sold"] = rng.random(len(tm)) < 0.5
    tm["px"], tm["sz"] = 100.0, 1.0
    return tm


def cutoff_of(tm, day=2):
    return int(tm.time_ms.min() // DAY_MS * DAY_MS + day * DAY_MS)


def test_mm_set_flags_two_sided_makers_and_ranks_by_volume():
    tm = with_trade_columns(selecting_market(n_days=5, per_hour=200))
    f = mm_set(tm)
    assert f.loc[TOP, "is_mm"].all()
    assert set(f[f.is_mm].sort_values("volume", ascending=False).index[:10]) == set(TOP)


def test_selecting_makers_show_the_gap_out_of_sample_and_across_makers():
    tm = with_trade_columns(selecting_market(n_days=5, per_hour=200))
    weeks, makers, s = fixed_set_table(tm, cutoff_of(tm), top_full=TOP, n_min_maker=100)
    w = pd.DataFrame(weeks)
    a = w[(w["set"] == "fixed_before_cutoff") & (w.week == -1)].iloc[0]
    assert a.gap > 0.25 and a.gap > 5 * a.gap_se
    assert s["overlap_fixed_full"] == 10
    # the makers that earned before take less toxic flow after
    assert s["rho_pre_markout_vs_post_exposure"] < -0.4
    assert s["exposure_best_third"] < s["exposure_worst_third"] - 0.1


def test_no_selection_means_no_gap_and_no_relation():
    tm = with_trade_columns(selecting_market(n_days=5, per_hour=200, select=False))
    weeks, makers, s = fixed_set_table(tm, cutoff_of(tm), top_full=TOP, n_min_maker=100)
    w = pd.DataFrame(weeks)
    a = w[(w["set"] == "fixed_before_cutoff") & (w.week == -1)].iloc[0]
    assert abs(a.gap) < 4 * a.gap_se
    assert abs(s["exposure_best_third"] - s["exposure_worst_third"]) < 0.05


def test_quiet_fills_are_scored_separately():
    """Quiet fills (mid unmoved one second later) get their own rows; only those fills are counted."""
    tm = with_trade_columns(selecting_market(n_days=5, per_hour=200))
    rng = np.random.default_rng(3)
    tm["impact_1_bps"] = np.where(rng.random(len(tm)) < 0.5, 0.0, 0.7)      # half the fills moved the mid
    weeks, _, _ = fixed_set_table(tm, cutoff_of(tm), top_full=TOP, n_min_maker=100)
    w = pd.DataFrame(weeks)
    allf = w[(w["set"] == "fixed_before_cutoff") & (w.week == -1)].iloc[0]
    q = w[(w["set"] == "fixed_before_cutoff_quiet") & (w.week == -1)].iloc[0]
    assert 0.4 * allf.n_touch < q.n_touch < 0.6 * allf.n_touch
    assert q.gap > 0.25 and q.gap > 5 * q.gap_se                            # selection is not about speed here
    assert set(w[w["set"].str.endswith("_quiet")].week) == {-1}