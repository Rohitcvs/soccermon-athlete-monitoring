# Training Load, Wellness and Injury in Elite Women's Soccer

*An analysis of the SoccerMon open dataset* · Rohit Chintakindi · December 2026

## Summary for sports science staff

I looked at whether spikes in training load or dips in self-reported wellness come before new injuries in
two elite women's soccer teams over two seasons. In the main analysis, neither load (ACWR) nor any wellness
measure was clearly linked to injury in the following week. A short-term signal appeared for the
exponentially weighted ACWR, especially among athletes who reported consistently, but with only 40 injury
episodes and many tests it should be treated as a lead to check on more data, not a rule. The most
actionable finding is about the data itself: athletes filled in wellness reports on only about half of all
days, which limits what any monitoring system can detect.

## 1. Question

Do sudden spikes in training load (a high acute:chronic workload ratio) or drops in wellness compared with
an athlete's own normal come before new injuries in the following days?

## 2. Data

- **Source:** SoccerMon (Midoglu et al., 2024), subjective reports only (CC BY 4.0).
- **Coverage:** 50 athletes on two elite Norwegian women's soccer teams, 1 January 2020 to 31 December 2021:
  36,550 player-days and 16,265 training sessions.
- **Measures:** daily training load (session RPE × minutes), daily wellness (fatigue, mood, readiness, sleep
  duration and quality, soreness, stress), injury reports with body location and severity, and illness
  reports.
- **Injuries:** 156 player-days with an injury report from 15 athletes (113 minor, 43 major). Grouping
  consecutive reports gives **40 new injury episodes**, 36 of them on Team A.
- **Illness:** 15 reports from 4 athletes (most often sore throat, headache and coughing), too few to model.
- **Missing data:** wellness is missing on 53.5% of player-days. The median athlete reported on 48% of days
  (range 3%–88%). Load is never blank, because the dataset records days without a report as 0, so a rest
  day and a forgotten report look the same (61% of player-days have zero load).

![Reporting rate](figures/01_reporting_rate.png)

## 3. Methods

- **Load metrics:** acute load (7-day average), chronic load (28-day average), ACWR = acute / chronic,
  weekly load, monotony = 7-day mean / 7-day standard deviation, strain = weekly load × monotony, plus an
  exponentially weighted ACWR (spans of 7 and 28 days).
- **Validation:** I recomputed every load metric from daily load and compared it with the values provided in
  the dataset, and rebuilt daily load from the raw sessions.
- **Wellness:** each rating converted to a z-score against the athlete's own previous 28 days, so a rating
  is judged against what is normal for her. Higher scores mean a better state, so a negative z-score means
  worse than her normal (for sleep duration, fewer hours).
  The direction for fatigue, soreness and readiness is stated in published SoccerMon research; for mood, stress and sleep quality it comes from documentation for PMData, another dataset collected with the same PmSys app, and fits the fact that all seven ratings correlate positively in this data.
- **Outcome:** a new injury episode (an injury report with none in the previous 7 days) starting within the
  next 7 days. Days during an ongoing episode were excluded, since an injured athlete isn't at risk of a new
  injury.
- **Model:** GEE logistic regression with an exchangeable correlation structure by athlete, which accounts
  for repeated measurements of the same athletes. One predictor per model, because 40 episodes can't support
  more. Results are odds ratios with 95% confidence intervals.
- **Sensitivity checks:** 3-, 7- and 14-day windows; rolling vs. exponentially weighted ACWR; only the 18
  athletes who reported wellness on at least 60% of days.

## 4. Results

### Validation

| Metric | Correlation | Days within 0.1 |
|---|---|---|
| ACWR | 0.997 | 98.5% |
| Acute load (ATL) | 0.998 | 98.5% |
| Chronic load (CTL28) | 0.998 | 97.8% |
| Weekly load | 0.998 | 99.0% |
| Monotony | 0.982 | 97.7% |
| Strain | 0.978 | median gap 0.22% |

Daily load rebuilt from the raw sessions matched the dataset exactly on 99.2% of 14,197 training days.
Validation also caught a definition detail: the dataset computes monotony with the population standard
deviation. With the sample standard deviation, only 62% of days matched within 0.1; with the population
version, 97.7% did.

![ACWR validation](figures/02_acwr_validation.png)

### Load, wellness and injury in the next 7 days

| Predictor | Odds ratio | 95% CI | p |
|---|---|---|---|
| ACWR (per 0.1) | 1.02 | 0.98–1.06 | 0.36 |
| Exponentially weighted ACWR (per 0.1) | 1.01 | 0.97–1.05 | 0.70 |
| ACWR above 1.5 | 1.28 | 0.54–3.06 | 0.58 |
| Fatigue score (per SD above own normal; higher = fresher) | 1.22 | 0.96–1.57 | 0.11 |
| Soreness score (per SD; higher = less sore) | 1.13 | 0.91–1.40 | 0.28 |
| Sleep quality (per SD; higher = better) | 1.08 | 0.92–1.26 | 0.35 |
| Sleep duration (per SD; higher = more hours) | 1.03 | 0.91–1.18 | 0.64 |
| Stress score (per SD; higher = less stressed) | 0.98 | 0.81–1.20 | 0.87 |
| Mood (per SD; higher = better) | 0.98 | 0.76–1.26 | 0.86 |
| Readiness (per SD; higher = more ready) | 0.91 | 0.72–1.16 | 0.45 |

![Odds ratios](figures/03_odds_ratios.png)

No predictor had a confidence interval that excluded 1. On the PmSys scales used in SoccerMon, higher scores
mean a better state for every rating (for example, a higher fatigue score means fresher, and soreness runs from
1 = very sore to 5 = feeling great), and sleep duration is in hours (Liu & Li, 2026; Thambawita et al., 2020).
The fatigue estimate therefore means that athletes who felt fresher than their own normal, not more tired, had
slightly higher odds of injury, but this isn't statistically clear.

### Sensitivity checks

| Check | Predictor | Odds ratio | 95% CI | p |
|---|---|---|---|---|
| 3-day window | ACWR (per 0.1) | 1.03 | 0.99–1.07 | 0.15 |
| 3-day window | Exponentially weighted ACWR (per 0.1) | 1.06 | 1.02–1.10 | 0.005 |
| 14-day window | ACWR (per 0.1) | 1.02 | 0.97–1.06 | 0.51 |
| 18 consistent reporters | Exponentially weighted ACWR (per 0.1) | 1.07 | 1.02–1.13 | 0.008 |
| 18 consistent reporters | ACWR above 1.5 | 2.32 | 1.00–5.35 | 0.049 |

The exponentially weighted ACWR was linked to injury over short windows and among athletes with more complete
reporting, while the rolling ACWR showed no link as a continuous measure, and only a borderline one above 1.5
among consistent reporters. This fits the argument that exponential weighting reflects recent
load better, but about 20 tests were run on 40 episodes, so one or two results below 0.05 could appear by
chance.

![ACWR before injury](figures/03_acwr_before_injury.png)

## 5. Limitations

- **Associations, not causes.** Load could rise and injuries follow for reasons the data doesn't capture.
- **Few injuries, concentrated in one team.** 40 episodes, 36 on Team A, limits statistical power and how
  far results generalize.
- **Self-reported data with heavy gaps.** Missing wellness reports may not be random; athletes may skip
  reports on bad days. Zero load can mean rest or a missed report.
- **Multiple comparisons.** Many predictors and windows were tested, and no correction was applied.
- **Injury definition.** Episodes are based on self-reports, without time lost or medical diagnosis.

## 6. Recommendations for sports science staff

1. **Fix reporting before adding metrics.** With wellness missing on about half of days, consistent daily
   reporting would improve any monitoring system more than a new metric.
2. **Compare athletes to their own baseline.** Ratings vary widely between athletes, so individual z-scores
   are more useful than team-wide thresholds.
3. **Treat ACWR as one signal, not a rule.** If used, the exponentially weighted version is worth testing
   over short windows, combined with what staff observe.
4. **Re-test the short-term ACWR signal on more data** (more teams or seasons) before acting on it.

## References

Liu, Y. & Li, H. (2026). Within-player load-wellness monitoring and lower-limb pain in elite female football: A
reproducible secondary analysis of the SoccerMon dataset. *PLOS ONE*, 21(11), e0362663.
https://doi.org/10.1371/journal.pone.0362663

Midoglu, C. et al. (2024). A large-scale multivariate soccer athlete health, performance, and position
monitoring dataset. *Scientific Data*, 11, 553. https://doi.org/10.1038/s41597-024-03386-x

Thambawita, V. et al. (2020). PMData: a sports logging dataset. *Proceedings of the 11th ACM Multimedia Systems
Conference (MMSys '20)*. https://doi.org/10.1145/3339825.3394926
