"""Step 3: sports science metrics, computed from daily training load.

Definitions follow the SoccerMon paper (Midoglu et al., 2024):
- daily load = sum of session RPE x minutes for the day
- weekly load (WL) = sum of daily load over the last 7 days
- ATL (acute load) = average daily load over the last 7 days
- CTL (chronic load) = average daily load over the last 28 days
- ACWR = ATL / CTL
- monotony = average daily load over 7 days / its standard deviation (population SD, ddof=0;
  validation showed this is the definition the dataset uses)
- strain = weekly load x monotony

We also compute an exponentially weighted ACWR, a common alternative that weights recent
days more and avoids the rolling version's "sudden drop" when a hard day leaves the window.
"""
import numpy as np
import pandas as pd


def add_load_metrics(df, load_col="daily_load", fill_missing_with_zero=True):
    """Add our own versions of the load metrics, per player, with a 'my_' prefix.

    fill_missing_with_zero: whether a day with no load report counts as a rest day (0).
    The validation step checks which choice matches the dataset's own numbers.
    """
    df = df.sort_values(["team", "player_id", "date"]).copy()
    out = []
    for _, g in df.groupby(["team", "player_id"], sort=False):
        g = g.set_index("date").asfreq("D")  # one row per calendar day, so windows are real days
        g[["team", "player_id"]] = g[["team", "player_id"]].ffill().bfill()
        load = g[load_col].fillna(0) if fill_missing_with_zero else g[load_col]

        acute_sum = load.rolling(7, min_periods=7).sum()
        acute_mean = load.rolling(7, min_periods=7).mean()
        acute_sd = load.rolling(7, min_periods=7).std(ddof=0)  # population SD, matching SoccerMon
        chronic_mean = load.rolling(28, min_periods=28).mean()

        g["my_weekly_load"] = acute_sum
        g["my_atl"] = acute_mean
        g["my_ctl28"] = chronic_mean
        g["my_acwr"] = acute_mean / chronic_mean.replace(0, np.nan)
        g["my_monotony"] = acute_mean / acute_sd.replace(0, np.nan)
        g["my_strain"] = acute_sum * g["my_monotony"]

        # Exponentially weighted version (time constants of 7 and 28 days)
        ew_acute = load.ewm(span=7, adjust=False).mean()
        ew_chronic = load.ewm(span=28, adjust=False).mean()
        g["my_acwr_ewma"] = ew_acute / ew_chronic.replace(0, np.nan)
        g.loc[g.index[:27], "my_acwr_ewma"] = np.nan  # not meaningful until 28 days of history

        out.append(g.reset_index())
    return pd.concat(out, ignore_index=True)


def add_wellness_zscores(df, items, baseline_days=28, min_days=7):
    """Compare each wellness rating to the athlete's OWN recent normal.

    z = (today - mean of the previous 28 days) / sd of the previous 28 days.
    The baseline uses only earlier days (shift(1)), so today's value can't hide in its own average.
    """
    df = df.sort_values(["team", "player_id", "date"]).copy()
    for item in items:
        grouped = df.groupby(["team", "player_id"])[item]
        base_mean = grouped.transform(lambda s: s.shift(1).rolling(baseline_days, min_periods=min_days).mean())
        base_sd = grouped.transform(lambda s: s.shift(1).rolling(baseline_days, min_periods=min_days).std())
        df[f"{item}_z"] = (df[item] - base_mean) / base_sd.replace(0, np.nan)
    return df


def compare_to_provided(df, mine, provided):
    """How closely our metric matches the dataset's: correlation, typical gap, share within 0.1."""
    pair = df[[mine, provided]].dropna()
    if pair.empty:
        return {"metric": provided, "days_compared": 0}
    gap = (pair[mine] - pair[provided]).abs()
    return {
        "metric": provided,
        "days_compared": len(pair),
        "correlation": round(pair[mine].corr(pair[provided]), 4),
        "median_abs_gap": round(gap.median(), 4),
        "share_within_0.1": round((gap <= 0.1).mean(), 4),
    }
