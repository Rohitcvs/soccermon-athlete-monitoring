# %% [markdown]
# # 02 · Sports science metrics, and checking them against the dataset
# We compute ACWR, monotony and strain ourselves from daily load, then compare with the values
# the researchers published. Matching them proves we understand (and correctly implement) the metrics.

# %%
import os
import sys
from pathlib import Path

if Path.cwd().name == "notebooks":  # run from the project root so paths work
    os.chdir("..")
sys.path.insert(0, os.getcwd())  # so "from src..." works

import matplotlib.pyplot as plt
import pandas as pd

from src.metrics import add_load_metrics, add_wellness_zscores, compare_to_provided
from src.prepare import WELLNESS

FIG = Path("report/figures")
FIG.mkdir(parents=True, exist_ok=True)
df = pd.read_parquet("data/processed/player_day.parquet")

# %% [markdown]
# ## Check daily load against the raw training sessions
# Daily load should equal the sum of sRPE (RPE x minutes) over that day's sessions.

# %%
sessions = pd.read_parquet("data/processed/sessions.parquet")
from_sessions = sessions.groupby(["player_id", "date"])["srpe"].sum().rename("load_from_sessions").reset_index()
check = df.merge(from_sessions, on=["player_id", "date"], how="inner")
session_check = {
    "training_days": len(check),
    "exact_match_share": round((check["load_from_sessions"] == check["daily_load"]).mean(), 4),
    "correlation": round(check["load_from_sessions"].corr(check["daily_load"]), 4),
}
print(session_check)
pd.Series(session_check).to_csv("results/session_check.csv")

# %% [markdown]
# ## Compute the metrics two ways: missing days as rest (0) vs. left missing
# The comparison tells us which assumption the dataset's authors used.

# %%
as_zero = add_load_metrics(df, fill_missing_with_zero=True)
as_missing = add_load_metrics(df, fill_missing_with_zero=False)

pairs = [("my_acwr", "acwr"), ("my_atl", "atl"), ("my_ctl28", "ctl28"), ("my_weekly_load", "weekly_load"),
         ("my_monotony", "monotony"), ("my_strain", "strain")]
rows = []
for label, table in [("missing = 0", as_zero), ("missing = missing", as_missing)]:
    for mine, provided in pairs:
        if provided in table.columns:
            rows.append({"assumption": label, **compare_to_provided(table, mine, provided)})
validation = pd.DataFrame(rows)
validation.to_csv("results/metric_validation.csv", index=False)
validation

# %% [markdown]
# ## Look at the biggest disagreements
# If they're rare and explainable (e.g. the first weeks of a season), say so in the report.

# %%
chosen = as_zero  # change after reading the table above
gap = (chosen["my_acwr"] - chosen["acwr"]).abs()
chosen.assign(gap=gap).sort_values("gap", ascending=False)[
    ["team", "player_id", "date", "daily_load", "acwr", "my_acwr", "gap"]].head(10)

# %%
sample = chosen[["acwr", "my_acwr"]].dropna().sample(min(3000, len(chosen.dropna(subset=["acwr", "my_acwr"]))),
                                                    random_state=1)
plt.figure(figsize=(5, 5))
plt.scatter(sample["acwr"], sample["my_acwr"], s=4, alpha=0.4)
plt.plot([0, 3], [0, 3], color="black", linewidth=1)
plt.xlabel("ACWR provided in SoccerMon")
plt.ylabel("ACWR I computed")
plt.title("Validation: my ACWR vs. the dataset's")
plt.tight_layout()
plt.savefig(FIG / "02_acwr_validation.png", dpi=150)
plt.show()

# %% [markdown]
# ## Wellness compared with each athlete's own normal (z-scores)
# On the PmSys scales, higher scores mean a better state for every rating (fatigue: higher = fresher;
# soreness: 1 = very sore, 5 = feeling great; stress: higher = less stressed), and sleep duration is hours.
# So a negative z-score means worse than the athlete's own normal. Sources are in the report.

# %%
items = [c for c in WELLNESS if c in chosen.columns]
chosen = add_wellness_zscores(chosen, items)
chosen.to_parquet("data/processed/player_day_metrics.parquet", index=False)
chosen[[f"{i}_z" for i in items]].describe().round(2)

# %% [markdown]
# ## Rolling vs. exponentially weighted ACWR for one athlete

# %%
player = chosen["player_id"].iloc[0]
one = chosen[chosen["player_id"] == player].set_index("date")
ax = one[["my_acwr", "my_acwr_ewma"]].plot(figsize=(10, 4), title=f"ACWR for player {player}")
ax.axhspan(0.8, 1.3, color="green", alpha=0.1, label="common reference range")
ax.legend()
plt.tight_layout()
plt.savefig(FIG / "02_acwr_one_player.png", dpi=150)
plt.show()
