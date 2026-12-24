# What Predicts Injury and Illness in Elite Women's Soccer?

Training load and wellness analysis of the **SoccerMon** open dataset: 50 athletes from two elite Norwegian
women's soccer teams over the 2020 and 2021 seasons (36,550 player-days, 16,265 training sessions).

## The question

Sports science staff track how hard athletes train (session RPE × minutes) and how they feel each day
(fatigue, mood, readiness, sleep, soreness, stress; higher scores mean a better state). **Do sudden spikes in training load, or drops in an
athlete's wellness compared with her own normal, come before new injuries?**

## Key findings

- **My load metrics match the dataset's published values.** ACWR correlates at 0.997 (98.5% of days within
  0.1), and daily load rebuilt from the raw sessions matches exactly on 99.2% of training days. Validation
  also showed the dataset computes monotony with the population standard deviation: switching to it cut the
  median gap from 0.088 to 0.002.
- **No clear link in the main 7-day analysis.** Across 40 new injury episodes, a 0.1 rise in ACWR had an
  odds ratio of 1.02 (95% CI 0.98–1.06). The largest wellness estimate was for the fatigue score, where higher
  means fresher: athletes who felt *fresher* than their own normal, not more tired, had slightly higher odds
  (OR 1.22 per SD, 95% CI 0.96–1.57), but the interval includes no effect.
- **A possible short-term signal worth testing on more data.** The exponentially weighted ACWR was linked to
  injury in the next 3 days (OR 1.06 per 0.1, 95% CI 1.02–1.10) and among the 18 athletes who reported most
  consistently (OR 1.07, 95% CI 1.02–1.13). With about 20 tests and few injuries, this is a hypothesis, not a
  finding.
- **Missing wellness data is the biggest practical issue.** The median athlete filled in wellness on only
  48% of days (range 3%–88%), and 36 of the 40 injury episodes came from one team.

## Figures

| | |
|---|---|
| ![ACWR validation](report/figures/02_acwr_validation.png) | ![Odds ratios](report/figures/03_odds_ratios.png) |
| ![Reporting rate](report/figures/01_reporting_rate.png) | ![ACWR before injury](report/figures/03_acwr_before_injury.png) |

The [full report](report/report.md) covers methods, results, limitations and recommendations.

## Dashboard

A Streamlit dashboard for staff: who is flagged today and why, one athlete's history, and the model results.
Wellness scores run higher = better, so "below normal" always means worse than usual.
The direction for fatigue, soreness and readiness is stated in published SoccerMon research; for mood, stress and sleep quality it comes from documentation for PMData, another dataset collected with the same PmSys app, and fits the fact that all seven ratings correlate positively in this data.

**Coach view**

![Coach view](report/figures/dashboard_coach.png)

**Athlete view**

![Athlete view](report/figures/dashboard_athlete.png)

**Findings**

![Findings](report/figures/dashboard_findings.png)

## What's in the project

| Step | Where | What it does |
|---|---|---|
| Data preparation | `src/prepare.py` | Reshapes the wide per-metric files into one player-day table (Parquet + DuckDB); loads injuries (location, severity), illness and sessions |
| Exploration | `notebooks/01_exploration.py` | Missing data, load across the season, wellness distributions, correlations |
| Metrics | `src/metrics.py`, `notebooks/02_metrics.py` | sRPE load, ACWR (rolling and exponentially weighted), monotony, strain, wellness z-scores; validated against the dataset and the raw sessions |
| Analysis | `src/analysis.py`, `notebooks/03_analysis.py` | GEE logistic regression (repeated measures per athlete), odds ratios with 95% CIs, sensitivity checks |
| Dashboard | `dashboard/app.py` | Streamlit coach, athlete and findings views |
| Tests | `tests/` | Hand-checked metric examples, day-first date parsing, injury-episode logic, a dashboard smoke test; run in CI |

## How to reproduce

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

1. Download **subjective.zip** (about 706 kB) from [Zenodo record 10033832](https://zenodo.org/records/10033832)
   into `data/raw/` and unzip it there. The large `objective-*.zip` GPS files aren't needed.
2. `python -m src.prepare`
3. Run the notebooks in order: `python notebooks/01_exploration.py`, then `02_metrics.py`, then `03_analysis.py`.
   In VS Code, each `# %%` block is a cell you can run with Shift+Enter.
4. `streamlit run dashboard/app.py`
5. `pytest` and `ruff check .`

## Data and credit

Midoglu, C. et al. *A large-scale multivariate soccer athlete health, performance, and position monitoring
dataset.* Scientific Data 11, 553 (2024). https://doi.org/10.1038/s41597-024-03386-x.
Data: https://doi.org/10.5281/zenodo.10033832, licensed CC BY 4.0. Player IDs in the dataset are anonymized.
Raw data isn't stored in this repository.

## Limitations

These are associations from two teams and self-reported data, not evidence that load causes injury, and the
small number of injury episodes limits what can be detected. See the report for details.
