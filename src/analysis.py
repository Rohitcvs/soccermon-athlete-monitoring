"""Step 4: do load spikes or wellness dips come before injuries?

Design:
- An injury "episode" starts on a day with an injury report when the player had no injury
  report in the previous 7 days (repeated daily reports of the same injury aren't new injuries).
- For each player-day, the outcome is: does a new episode start in the next `horizon` days?
- Days during an ongoing episode are excluded: an injured player isn't "at risk" of a new one.
- Predictors are measured on the day itself, so they come BEFORE the outcome window.
- The same athletes appear many times, so we use GEE (generalized estimating equations)
  with an exchangeable correlation per player. It gives odds ratios with honest confidence
  intervals when observations from one athlete are correlated.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


def injury_onsets(injury_days, gap_days=7):
    """From all days with an injury report, keep the first day of each new episode."""
    inj = injury_days[["team", "player_id", "date"]].drop_duplicates().sort_values(["team", "player_id", "date"])
    prev = inj.groupby(["team", "player_id"])["date"].shift(1)
    new_episode = prev.isna() | ((inj["date"] - prev).dt.days > gap_days)
    return inj[new_episode].reset_index(drop=True)


def add_outcome(df, injury_days, horizon=7, gap_days=7):
    """Add 'injury_next' (1 if a new episode starts within the next `horizon` days) and 'at_risk'."""
    df = df.sort_values(["team", "player_id", "date"]).copy()
    onsets = injury_onsets(injury_days, gap_days)
    reports = injury_days[["team", "player_id", "date"]].drop_duplicates().assign(report=1)

    df = df.merge(onsets.assign(onset=1), on=["team", "player_id", "date"], how="left")
    df = df.merge(reports, on=["team", "player_id", "date"], how="left")
    df[["onset", "report"]] = df[["onset", "report"]].fillna(0)

    out = []
    for _, g in df.groupby(["team", "player_id"], sort=False):
        g = g.set_index("date").asfreq("D")
        g[["team", "player_id"]] = g[["team", "player_id"]].ffill().bfill()
        g[["onset", "report"]] = g[["onset", "report"]].fillna(0)
        # onset in days t+1 .. t+horizon
        future = g["onset"][::-1].rolling(horizon, min_periods=1).max()[::-1].shift(-1)
        g["injury_next"] = future
        # "ongoing" = any injury report today or in the previous gap_days days
        ongoing = g["report"].rolling(gap_days + 1, min_periods=1).max()
        g["at_risk"] = (ongoing == 0).astype(int)
        out.append(g.reset_index())
    res = pd.concat(out, ignore_index=True)
    return res.dropna(subset=["injury_next"])


def fit_gee(df, predictor, outcome="injury_next", scale=1.0):
    """Odds ratio (per `scale` units of the predictor) with a 95% confidence interval."""
    data = df[df["at_risk"] == 1][[outcome, predictor, "player_id"]].dropna().copy()
    data["x"] = data[predictor] / scale
    if data[outcome].sum() < 5:
        return {"predictor": predictor, "days_with_injury_ahead": int(data[outcome].sum()), "note": "too few events"}
    model = smf.gee(f"{outcome} ~ x", groups="player_id", data=data,
                    family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable())
    fit = model.fit()
    low, high = fit.conf_int().loc["x"]
    return {
        "predictor": predictor,
        "per": scale,
        "odds_ratio": round(float(np.exp(fit.params["x"])), 3),
        "ci_low": round(float(np.exp(low)), 3),
        "ci_high": round(float(np.exp(high)), 3),
        "p_value": round(float(fit.pvalues["x"]), 4),
        "player_days": len(data),
        "days_with_injury_ahead": int(data[outcome].sum()),
        "players": data["player_id"].nunique(),
    }
