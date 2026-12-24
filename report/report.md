# Training Load, Wellness and Injury in Elite Women's Soccer

*An analysis of the SoccerMon open dataset* · Rohit Chintakindi · {month year}

## Summary (for staff)

{3–4 sentences in plain language: the question, what you found, and what staff could do with it.}

## 1. Question

Do sudden spikes in training load (high acute:chronic workload ratio) or drops in wellness compared with an
athlete's own normal come before new injuries in the following days?

## 2. Data

- Source: SoccerMon (Midoglu et al., 2024), subjective reports only. Two elite Norwegian women's soccer
  teams, 2020–2021, {N} athletes, {N} player-days.
- Measures: daily training load (session RPE × minutes), daily wellness (fatigue, mood, readiness, sleep
  duration and quality, soreness, stress), and injury reports.
- Missing data: {share of player-days without a wellness or load report, and how it varied}. Figure:
  `figures/01_reporting_rate.png`.

## 3. Methods

- **Load metrics:** acute load (7-day average), chronic load (28-day average), ACWR = acute / chronic,
  monotony = 7-day mean / 7-day SD, strain = weekly load × monotony. Also an exponentially weighted ACWR.
- **Validation:** my calculations compared with the values provided in the dataset: {correlation, share
  within 0.1, how missing days were treated}. Figure: `figures/02_acwr_validation.png`.
- **Wellness:** each rating converted to a z-score against the athlete's previous 28 days.
- **Outcome:** a new injury episode (an injury report with no report in the previous 7 days) starting within
  the next 7 days. Days during an ongoing episode were excluded.
- **Model:** GEE logistic regression with an exchangeable correlation structure by athlete, one predictor
  at a time, reported as odds ratios with 95% confidence intervals.
- **Sensitivity checks:** 3-, 7- and 14-day windows; rolling vs. exponentially weighted ACWR; athletes who
  reported on at least 60% of days.

## 4. Results

{Number of injury episodes and athletes.}

| Predictor | Odds ratio | 95% CI | p |
|---|---|---|---|
| ACWR (per 0.1) | | | |
| ... | | | |

Figure: `figures/03_odds_ratios.png`, `figures/03_acwr_before_injury.png`.

{2–3 paragraphs interpreting the results, including the sensitivity checks.}

## 5. Limitations

- Associations, not causes; only two teams.
- Self-reported load and wellness; missing reports may not be random.
- {Small number of injury episodes} limits statistical power; many predictors tested, so watch for chance
  findings.
- How injuries were recorded (self-reported, no severity-based time loss).

## 6. Recommendations for sports science staff

{2–4 practical, cautious recommendations, e.g. use individual baselines rather than fixed thresholds;
treat ACWR as one signal among several.}

## References

Midoglu, C. et al. (2024). A large-scale multivariate soccer athlete health, performance, and position
monitoring dataset. *Scientific Data*, 11, 553. https://doi.org/10.1038/s41597-024-03386-x
