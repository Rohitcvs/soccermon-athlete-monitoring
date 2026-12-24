# %% [markdown]
# # 03 · Do load spikes or wellness dips come before injuries?
# Outcome: a NEW injury episode starts within the next N days.
# Method: GEE logistic regression grouped by athlete (handles repeated measures).
# Results are associations, not causes.

# %%
import os
import sys
from pathlib import Path

if Path.cwd().name == "notebooks":  # run from the project root so paths work
    os.chdir("..")
sys.path.insert(0, os.getcwd())  # so "from src..." works

import matplotlib.pyplot as plt
import pandas as pd

from src.analysis import add_outcome, fit_gee, injury_onsets
from src.prepare import WELLNESS

FIG = Path("report/figures")
RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)
df = pd.read_parquet("data/processed/player_day_metrics.parquet")
injuries = pd.read_parquet("data/processed/injury_days.parquet")

# %% [markdown]
# ## How many injuries are we working with?
# With few events, keep models small (one predictor at a time) and say so.

# %%
onsets = injury_onsets(injuries)
print(f"Injury reports: {len(injuries)} player-days -> {len(onsets)} new episodes, "
      f"{onsets['player_id'].nunique()} players")
onsets.groupby("team").size()

# %% [markdown]
# ## Main analysis: 7-day window

# %%
data = add_outcome(df, injuries, horizon=7)
data["high_acwr"] = (data["my_acwr"] > 1.5).astype(float).where(data["my_acwr"].notna())

predictors = [("my_acwr", 0.1), ("my_acwr_ewma", 0.1), ("high_acwr", 1.0)] + \
             [(f"{i}_z", 1.0) for i in WELLNESS if f"{i}_z" in data.columns]
main = pd.DataFrame([fit_gee(data, p, scale=s) for p, s in predictors])
main.to_csv(RESULTS / "main_7day.csv", index=False)
main

# %% [markdown]
# How to read it: an odds ratio of 1.20 for my_acwr "per 0.1" means each 0.1 rise in ACWR is
# linked to 20% higher odds of a new injury in the next 7 days. If the 95% CI includes 1,
# the data can't rule out "no association".
#
# Wellness scores run so that higher = better state. An odds ratio above 1 for fatigue_z therefore means
# athletes who felt FRESHER than their own normal had higher odds, not more tired ones.

# %%
plot = main.dropna(subset=["odds_ratio"]).iloc[::-1]
plt.figure(figsize=(7, 0.5 * len(plot) + 1))
plt.errorbar(plot["odds_ratio"], plot["predictor"],
             xerr=[plot["odds_ratio"] - plot["ci_low"], plot["ci_high"] - plot["odds_ratio"]], fmt="o")
plt.axvline(1, color="black", linewidth=1)
plt.xscale("log")
plt.xlabel("Odds ratio for a new injury within 7 days (95% CI, log scale)\n"
           "Wellness (_z): higher = better state (fatigue_z: fresher)")
plt.title("Load and wellness before injury")
plt.tight_layout()
plt.savefig(FIG / "03_odds_ratios.png", dpi=150)
plt.show()

# %% [markdown]
# ## Sensitivity: does the answer change with the time window?

# %%
rows = []
for horizon in [3, 7, 14]:
    d = add_outcome(df, injuries, horizon=horizon)
    for p, s in [("my_acwr", 0.1), ("my_acwr_ewma", 0.1)]:
        rows.append({"horizon_days": horizon, **fit_gee(d, p, scale=s)})
sensitivity = pd.DataFrame(rows)
sensitivity.to_csv(RESULTS / "sensitivity_horizons.csv", index=False)
sensitivity

# %% [markdown]
# ## Sensitivity: only athletes who reported on most days

# %%
report_rate = df.groupby("player_id")["fatigue"].apply(lambda s: s.notna().mean())
keep = report_rate[report_rate >= 0.6].index
complete = pd.DataFrame([fit_gee(data[data["player_id"].isin(keep)], p, scale=s) for p, s in predictors[:3]])
complete.to_csv(RESULTS / "sensitivity_complete_reporters.csv", index=False)
print(f"{len(keep)} of {report_rate.size} athletes reported on at least 60% of days")
complete

# %% [markdown]
# ## What load looks like in the 21 days before an injury

# %%
pre = []
for _, row in onsets.iterrows():
    window = df[(df["player_id"] == row["player_id"]) &
                (df["date"].between(row["date"] - pd.Timedelta(days=21), row["date"]))]
    pre.append(window.assign(days_before=(row["date"] - window["date"]).dt.days))
pre = pd.concat(pre)
trend = pre.groupby("days_before")["my_acwr"].median().sort_index(ascending=False)
fig, ax = plt.subplots(figsize=(8, 3.5))  # own figure, so it never draws over the previous one
trend.plot(ax=ax, marker="o", title="Median ACWR in the 21 days before a new injury")
ax.invert_xaxis()
ax.set_xlabel("Days before injury")
plt.tight_layout()
plt.savefig(FIG / "03_acwr_before_injury.png", dpi=150)
plt.show()
trend.to_csv(RESULTS / "acwr_before_injury.csv")
