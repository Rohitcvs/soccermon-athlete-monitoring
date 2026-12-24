"""Athlete monitoring dashboard (Streamlit).

Run from the project root:  streamlit run dashboard/app.py
It reads the tables the notebooks write: data/processed/player_day_metrics.parquet and results/.
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path("data/processed/player_day_metrics.parquet")
RESULTS = Path("results/main_7day.csv")
ACWR_HIGH = 1.5      # flag: this week's load is much higher than usual
WELLNESS_LOW = -1.5  # flag: a rating far below the athlete's own normal (in standard deviations)

st.set_page_config(page_title="Athlete Monitoring", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_parquet(DATA)
    results = pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame()
    return df, results


def flags_for(day):
    """Why each athlete is flagged on a given day."""
    rows = []
    z_cols = [c for c in day.columns if c.endswith("_z")]
    for _, r in day.iterrows():
        reasons = []
        if pd.notna(r.get("my_acwr")) and r["my_acwr"] > ACWR_HIGH:
            reasons.append(f"ACWR {r['my_acwr']:.2f}")
        for c in z_cols:
            if pd.notna(r[c]) and r[c] < WELLNESS_LOW:
                reasons.append(f"{c[:-2].replace('_', ' ')} score {abs(r[c]):.1f} SD below own normal (worse)")
        if reasons:
            rows.append({"athlete": r["player_id"], "team": r["team"], "reasons": "; ".join(reasons)})
    return pd.DataFrame(rows)


if not DATA.exists():
    st.error("No data yet. Run `python -m src.prepare`, then notebooks 02 and 03, from the project root.")
    st.stop()

df, results = load_data()
st.title("Athlete Load & Wellness Monitoring")
st.caption("SoccerMon open data: two elite women's soccer teams, 2020-2021 (Midoglu et al., 2024, CC BY 4.0).")

coach, athlete, findings = st.tabs(["Coach view", "Athlete view", "Findings"])

with coach:
    st.info(f"How to read this: athletes are flagged when ACWR is above {ACWR_HIGH} (a sudden jump in load) "
            f"or a wellness rating is more than {abs(WELLNESS_LOW)} SD below their own recent normal. "
            "Higher wellness scores mean a better state (fatigue: higher = fresher; soreness: higher = less sore), "
            "so below normal always means worse than usual.")
    teams = sorted(df["team"].unique())
    team = st.selectbox("Team", teams)
    team_df = df[df["team"] == team]
    dates = sorted(team_df["date"].dt.date.unique())
    day = st.select_slider("Date", options=dates, value=dates[-1])
    today = team_df[team_df["date"].dt.date == day]

    c1, c2, c3 = st.columns(3)
    c1.metric("Athletes with data", int(today["player_id"].nunique()))
    c2.metric("Median ACWR", f"{today['my_acwr'].median():.2f}" if today["my_acwr"].notna().any() else "n/a")
    flagged = flags_for(today)
    c3.metric("Flagged athletes", len(flagged))
    if flagged.empty:
        st.success("No athletes flagged on this date.")
    else:
        st.dataframe(flagged, hide_index=True, width="stretch")

with athlete:
    st.info("How to read this: the shaded band (0.8-1.3) is a common reference range for ACWR. "
            "Wellness lines show how far each rating is from the athlete's own normal "
            "(0 = typical, above 0 = better, below 0 = worse; a higher fatigue score means fresher).")
    player = st.selectbox("Athlete", sorted(df["player_id"].unique()))
    one = df[df["player_id"] == player].sort_values("date")

    fig = go.Figure()
    fig.add_hrect(y0=0.8, y1=1.3, fillcolor="green", opacity=0.1, line_width=0)
    fig.add_scatter(x=one["date"], y=one["my_acwr"], name="ACWR (rolling)")
    if "my_acwr_ewma" in one:
        fig.add_scatter(x=one["date"], y=one["my_acwr_ewma"], name="ACWR (exponentially weighted)")
    fig.update_layout(title="Acute:chronic workload ratio", height=320, margin={"t": 40, "b": 10})
    st.plotly_chart(fig, width="stretch")

    load_fig = go.Figure(go.Bar(x=one["date"], y=one["daily_load"], name="Daily load"))
    load_fig.update_layout(title="Daily training load (RPE x minutes)", height=260, margin={"t": 40, "b": 10})
    st.plotly_chart(load_fig, width="stretch")

    z_cols = [c for c in one.columns if c.endswith("_z")]
    if z_cols:
        chosen = st.multiselect("Wellness ratings", z_cols, default=z_cols[:3])
        z_fig = go.Figure()
        for c in chosen:
            z_fig.add_scatter(x=one["date"], y=one[c].rolling(7, min_periods=3).mean(), name=c[:-2])
        z_fig.add_hline(y=0, line_color="black", line_width=1)
        z_fig.update_layout(title="Wellness vs. own normal (7-day average of z-scores, higher = better)", height=300,
                            margin={"t": 40, "b": 10})
        st.plotly_chart(z_fig, width="stretch")

with findings:
    st.info("How to read this: an odds ratio above 1 means higher odds of a new injury in the next 7 days. "
            "If the 95% interval includes 1, the data can't rule out no association. "
            "Wellness scores (_z) run higher = better, so an odds ratio above 1 for fatigue_z "
            "means fresher athletes had higher odds, not more tired ones. "
            "These are associations, not causes.")
    if results.empty:
        st.warning("Run notebook 03 to produce results/main_7day.csv.")
    else:
        st.dataframe(results, hide_index=True, width="stretch")
        figure = Path("report/figures/03_odds_ratios.png")
        if figure.exists():
            st.image(str(figure))
