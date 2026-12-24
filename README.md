# What Predicts Injury and Illness in Elite Women's Soccer?

Training load and wellness analysis of the **SoccerMon** open dataset: two elite Norwegian women's soccer
teams over the 2020 and 2021 seasons.

> **Status:** in progress. Results below are filled in as each step is finished.

## The question

Sports science staff track how hard athletes train (session RPE × minutes) and how they feel each day
(fatigue, mood, readiness, sleep, soreness, stress). **Do sudden spikes in training load, or drops in an
athlete's wellness compared with her own normal, come before new injuries?**

## Key findings

- _To fill in after the analysis: e.g. "Over N new injury episodes, a 0.1 rise in ACWR was associated with
  an odds ratio of X (95% CI Y–Z) for injury in the next 7 days."_
- _Validation: my ACWR matches the dataset's published values (correlation X, Y% of days within 0.1)._
- _One finding about wellness._
- _One limitation that matters (e.g. number of injuries, missing reports)._

## What's in the project

| Step | Where | What it does |
|---|---|---|
| Data preparation | `src/prepare.py` | Reshapes the wide per-metric files into one player-day table (Parquet + DuckDB), loads injury reports |
| Exploration | `notebooks/01_exploration.py` | Missing data, load across the season, wellness distributions, correlations |
| Metrics | `src/metrics.py`, `notebooks/02_metrics.py` | sRPE load, ACWR (rolling and exponentially weighted), monotony, strain, wellness z-scores; validated against the dataset's own values |
| Analysis | `src/analysis.py`, `notebooks/03_analysis.py` | GEE logistic regression (repeated measures per athlete), odds ratios with 95% CIs, sensitivity checks |
| Dashboard | `dashboard/app.py` | Streamlit coach, athlete and findings views |
| Report | `report/report.md` | Methods, results, limitations and recommendations |
| Tests | `tests/` | Hand-checked metric examples, the injury-episode logic, a dashboard smoke test; run in CI |

## How to reproduce

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

1. Download **subjective.zip** (about 706 kB) from [Zenodo record 10033832](https://zenodo.org/records/10033832)
   into `data/raw/` and unzip it there. The large `objective-*.zip` GPS files aren't needed.
2. `python -m src.prepare`
3. Run the notebooks in order (`notebooks/01_...`, `02_...`, `03_...`). In VS Code, each `# %%` block is a cell.
4. `streamlit run dashboard/app.py`
5. `pytest` and `ruff check .`

## Data and credit

Midoglu, C. et al. *A large-scale multivariate soccer athlete health, performance, and position monitoring
dataset.* Scientific Data 11, 553 (2024). https://doi.org/10.1038/s41597-024-03386-x.
Data: https://doi.org/10.5281/zenodo.10033832, licensed CC BY 4.0. Player IDs in the dataset are anonymized.
Raw data isn't stored in this repository.

## Limitations

These are associations from two teams and self-reported data, not evidence that load causes injury.
See the report for details.
