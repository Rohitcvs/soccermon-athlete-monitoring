# %% [markdown]
# # 01 · Exploration: how do training load and wellness behave?
# Run each cell with **Shift+Enter** in VS Code (it opens an interactive window).
# Run `python -m src.prepare` first, from the project root.

# %%
import os
import sys
from pathlib import Path

if Path.cwd().name == "notebooks":  # run from the project root so paths work
    os.chdir("..")
sys.path.insert(0, os.getcwd())  # so "from src..." works

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.prepare import WELLNESS, missingness

sns.set_theme(style="whitegrid")
FIG = Path("report/figures")
FIG.mkdir(parents=True, exist_ok=True)
df = pd.read_parquet("data/processed/player_day.parquet")
df.head()

# %% [markdown]
# ## The basics: who, when, how much data

# %%
summary = {
    "player_days": len(df),
    "players": df["player_id"].nunique(),
    "teams": df["team"].nunique(),
    "first_date": df["date"].min().date(),
    "last_date": df["date"].max().date(),
}
print(summary)
df.groupby("team")["player_id"].nunique()

# %% [markdown]
# ## Missing data
# Days without a report matter: if athletes skip reports when they feel bad, averages look
# better than reality. Always check this before analysis.

# %%
print(missingness(df))
reported = df.assign(month=df["date"].dt.to_period("M").dt.to_timestamp())
rate = reported.groupby(["month", "team"])["fatigue"].apply(lambda s: s.notna().mean()).unstack()
ax = rate.plot(figsize=(10, 4), title="Share of player-days with a wellness report, by month")
ax.set_ylabel("Share reported")
plt.tight_layout()
plt.savefig(FIG / "01_reporting_rate.png", dpi=150)
plt.show()
# Takeaway: reporting drops for both teams every December (off-season).

# %% [markdown]
# ## Training load across the season

# %%
weekly = (df.assign(week=df["date"].dt.to_period("W").dt.to_timestamp())
            .groupby(["week", "team"])["daily_load"].mean().unstack())
ax = weekly.plot(figsize=(10, 4), title="Average daily load per player, by week")
ax.set_ylabel("Load (RPE x minutes)")
plt.tight_layout()
plt.savefig(FIG / "01_load_over_season.png", dpi=150)
plt.show()

# %% [markdown]
# ## Wellness: distribution of each rating
# Higher scores mean a better state (e.g. fatigue 5 = fresh, soreness 5 = feeling great); sleep duration is hours.

# %%
items = [c for c in WELLNESS if c in df.columns]
fig, axes = plt.subplots(1, len(items), figsize=(3 * len(items), 3))
for ax, item in zip(axes, items, strict=True):
    df[item].dropna().astype(int).value_counts().sort_index().plot.bar(ax=ax, title=item)
plt.tight_layout()
plt.savefig(FIG / "01_wellness_distributions.png", dpi=150)
plt.show()

# %% [markdown]
# ## How do the wellness ratings relate to each other and to load?

# %%
corr = df[items + ["daily_load"]].corr(method="spearman")
plt.figure(figsize=(7, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0)
plt.title("Spearman correlations (player-days)")
plt.tight_layout()
plt.savefig(FIG / "01_correlations.png", dpi=150)
plt.show()

# %% [markdown]
# ## Each athlete's normal range
# Athletes differ a lot, which is why later steps compare each one to her own baseline.

# %%
per_player = df.groupby("player_id")[["daily_load", "readiness"]].agg(["mean", "std"]).round(1)
per_player.sort_values(("daily_load", "mean"), ascending=False).head(10)
