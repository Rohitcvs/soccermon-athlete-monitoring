"""Hand-checked examples for the metric and analysis code. Run with: pytest"""
import numpy as np
import pandas as pd
import pytest

from src.analysis import add_outcome, injury_onsets
from src.metrics import add_load_metrics, add_wellness_zscores, compare_to_provided


def player_days(loads, start="2020-01-01", player="p1", team="TeamA"):
    dates = pd.date_range(start, periods=len(loads), freq="D")
    return pd.DataFrame({"team": team, "player_id": player, "date": dates, "daily_load": loads})


def test_constant_load_gives_acwr_of_one():
    out = add_load_metrics(player_days([300.0] * 40))
    assert out["my_acwr"].dropna().round(6).eq(1.0).all()
    assert out["my_weekly_load"].dropna().eq(2100).all()


def test_acwr_matches_hand_calculation():
    loads = [100.0] * 21 + [400.0] * 7  # 28 days: last week four times harder
    out = add_load_metrics(player_days(loads))
    last = out.iloc[-1]
    assert last["my_atl"] == pytest.approx(400)
    assert last["my_ctl28"] == pytest.approx((100 * 21 + 400 * 7) / 28)  # 175
    assert last["my_acwr"] == pytest.approx(400 / 175)


def test_monotony_and_strain():
    loads = [0.0] * 21 + [100, 200, 300, 400, 500, 600, 700]
    last = add_load_metrics(player_days(loads)).iloc[-1]
    week = np.array([100, 200, 300, 400, 500, 600, 700])
    assert last["my_monotony"] == pytest.approx(week.mean() / week.std(ddof=0))  # population SD
    assert last["my_strain"] == pytest.approx(week.sum() * week.mean() / week.std(ddof=0))


def test_missing_days_count_as_rest_by_default():
    loads = [300.0] * 30
    df = player_days(loads).drop(index=[29])  # last day has no report at all
    df.loc[len(df)] = ["TeamA", "p1", pd.Timestamp("2020-01-31"), 300.0]
    out = add_load_metrics(df)
    assert len(out) == 31  # the gap day is filled in as a calendar day
    assert out.loc[out["date"] == "2020-01-30", "daily_load"].isna().all()


def test_wellness_z_uses_only_previous_days():
    df = player_days([0.0] * 10)
    df["fatigue"] = [3, 3, 3, 3, 3, 3, 4, 4, 4, 1]
    out = add_wellness_zscores(df, ["fatigue"], baseline_days=28, min_days=7)
    prev = np.array([3, 3, 3, 3, 3, 3, 4, 4, 4])
    expected = (1 - prev.mean()) / prev.std(ddof=1)
    assert out["fatigue_z"].iloc[-1] == pytest.approx(expected)
    assert out["fatigue_z"].iloc[:7].isna().all()  # not enough history yet


def test_compare_to_provided():
    df = pd.DataFrame({"mine": [1.0, 1.05, 2.0], "theirs": [1.0, 1.0, 1.5]})
    result = compare_to_provided(df, "mine", "theirs")
    assert result["days_compared"] == 3
    assert result["share_within_0.1"] == pytest.approx(2 / 3, abs=1e-4)


def test_repeated_reports_are_one_injury_episode():
    days = pd.to_datetime(["2020-01-10", "2020-01-11", "2020-01-12", "2020-02-20"])
    inj = pd.DataFrame({"team": "TeamA", "player_id": "p1", "date": days})
    onsets = injury_onsets(inj, gap_days=7)
    assert list(onsets["date"]) == list(pd.to_datetime(["2020-01-10", "2020-02-20"]))


def test_outcome_looks_forward_and_excludes_injured_days():
    df = player_days([100.0] * 30)
    inj = pd.DataFrame({"team": "TeamA", "player_id": "p1", "date": pd.to_datetime(["2020-01-20"])})
    out = add_outcome(df, inj, horizon=7, gap_days=7).set_index("date")
    assert out.loc["2020-01-13", "injury_next"] == 1  # onset is 7 days later
    assert out.loc["2020-01-12", "injury_next"] == 0  # 8 days later: outside the window
    assert out.loc["2020-01-20", "at_risk"] == 0      # the injury day itself
    assert out.loc["2020-01-27", "at_risk"] == 0      # still within the episode window
    assert out.loc["2020-01-28", "at_risk"] == 1
