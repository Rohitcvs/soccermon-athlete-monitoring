"""Step 1: turn the raw SoccerMon subjective files into one tidy table.

The raw files are "wide": one row per date and one column per player, one file per metric
(fatigue.csv, daily_load.csv, ...). Analysis is much easier in "long" format: one row per
player per day, with one column per metric. This script:

1. finds every metric CSV under data/raw (in any subfolder),
2. reshapes each one from wide to long,
3. joins them into a single player-day table,
4. saves it as Parquet and in a DuckDB database in data/processed.

Run it from the project root:  python -m src.prepare
"""
import json
from pathlib import Path

import duckdb
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

WELLNESS = ["fatigue", "mood", "readiness", "sleep_duration", "sleep_quality", "soreness", "stress"]
LOAD = ["daily_load", "weekly_load", "atl", "ctl28", "ctl42", "acwr", "monotony", "strain"]
METRICS = WELLNESS + LOAD


def find_metric_files(raw_dir=RAW_DIR):
    """Map each metric name to the CSV files that hold it (one file per team, if split by team)."""
    files = {}
    for path in sorted(Path(raw_dir).rglob("*.csv")):
        name = path.stem.lower()
        if name in METRICS:
            files.setdefault(name, []).append(path)
    return files


def parse_dates(values):
    """SoccerMon writes dates day-first (20.03.2020). Parsing them the US way would silently swap
    day and month for dates like 04.01.2021, so the format is given explicitly."""
    parsed = pd.to_datetime(values, format="%d.%m.%Y", errors="coerce")
    fallback = pd.to_datetime(values, dayfirst=True, errors="coerce")  # e.g. if a file uses another format
    return parsed.fillna(fallback).dt.normalize()


def team_from_player(player_id):
    """Player IDs look like 'TeamA-d7299614-...': the team is the part before the first dash."""
    return str(player_id).split("-")[0]


def wide_to_long(path, metric):
    """Read one wide metric file and return columns: date, player_id, team, <metric>."""
    df = pd.read_csv(path)
    date_col = df.columns[0]  # the first column holds the dates
    long = df.melt(id_vars=date_col, var_name="player_id", value_name=metric)
    long = long.rename(columns={date_col: "date"})
    long["date"] = parse_dates(long["date"])
    long[metric] = pd.to_numeric(long[metric], errors="coerce")  # non-numbers become missing
    long["player_id"] = long["player_id"].astype(str).str.strip()
    long["team"] = long["player_id"].map(team_from_player)
    return long.dropna(subset=["date"])


def build_player_day(raw_dir=RAW_DIR):
    """Join every metric into one table with one row per player per day."""
    files = find_metric_files(raw_dir)
    if not files:
        raise FileNotFoundError(
            f"No SoccerMon metric files (fatigue.csv, daily_load.csv, ...) found under {Path(raw_dir).resolve()}. "
            "Download subjective.zip from Zenodo into data/raw/ and unzip it there.")
    missing = [m for m in METRICS if m not in files]
    if missing:
        print(f"Note: no file found for {missing}")

    table = None
    for metric, paths in files.items():
        part = pd.concat([wide_to_long(p, metric) for p in paths], ignore_index=True)
        part = part.drop_duplicates(["player_id", "team", "date"])
        table = part if table is None else table.merge(part, on=["player_id", "team", "date"], how="outer")

    table = table.sort_values(["team", "player_id", "date"]).reset_index(drop=True)
    return table


def save(table, out_dir=PROCESSED_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_dir / "player_day.parquet", index=False)
    with duckdb.connect(str(out_dir / "soccermon.duckdb")) as con:
        con.register("player_day_df", table)  # lets SQL read the pandas table
        con.execute("CREATE OR REPLACE TABLE player_day AS SELECT * FROM player_day_df")
    return out_dir / "player_day.parquet"


def _load_event_file(path, detail_col):
    """Injury and illness files: one row per report with player_name, a detail column and a timestamp."""
    df = pd.read_csv(path)
    out = pd.DataFrame({
        "player_id": df["player_name"].astype(str).str.strip(),
        "date": parse_dates(df["timestamp"]),
        "detail": df[detail_col].astype(str),
    })
    out["team"] = out["player_id"].map(team_from_player)
    return out.dropna(subset=["date"])


def load_injury_days(raw_dir=RAW_DIR):
    """One row per player-day with an injury report, with body location and severity.

    The 'type' column holds JSON like {"right_thigh":"minor"}; a report can list several locations,
    so severity is the worst one listed (major beats minor).
    """
    path = next(Path(raw_dir).rglob("injury.csv"), None)
    if path is None:
        raise FileNotFoundError("injury.csv not found under data/raw")
    inj = _load_event_file(path, "type")
    parsed = inj["detail"].map(lambda t: json.loads(t) if t.strip().startswith("{") else {})
    inj["location"] = parsed.map(lambda d: ", ".join(sorted(d)))
    inj["severity"] = parsed.map(lambda d: "major" if "major" in d.values() else "minor")
    inj = inj.sort_values("severity").drop_duplicates(["team", "player_id", "date"])  # 'major' sorts first
    return inj[["team", "player_id", "date", "location", "severity"]].reset_index(drop=True)


def load_illness_days(raw_dir=RAW_DIR):
    """One row per player-day with an illness report (symptoms as a comma-separated list)."""
    path = next(Path(raw_dir).rglob("illness.csv"), None)
    if path is None:
        raise FileNotFoundError("illness.csv not found under data/raw")
    ill = _load_event_file(path, "problems")
    ill["symptoms"] = ill["detail"].map(lambda t: ", ".join(json.loads(t)) if t.strip().startswith("[") else t)
    return ill.drop_duplicates(["team", "player_id", "date"])[["team", "player_id", "date", "symptoms"]]


def load_sessions(raw_dir=RAW_DIR):
    """Every training session (session.json): player, date, RPE, minutes and sRPE = RPE x minutes."""
    path = next(Path(raw_dir).rglob("session.json"), None)
    if path is None:
        raise FileNotFoundError("session.json not found under data/raw")
    data = json.loads(Path(path).read_text())
    rows = [{"player_id": p, **s} for p, sessions in data.items() for s in sessions]
    df = pd.DataFrame(rows)
    df["date"] = parse_dates(df["date"])
    df["team"] = df["player_id"].map(team_from_player)
    return df[["team", "player_id", "date", "rpe", "duration", "srpe"]]


def missingness(table):
    """Share of player-days with no value, per metric: the first thing to check before analysis."""
    cols = [c for c in METRICS if c in table.columns]
    return table[cols].isna().mean().sort_values(ascending=False).round(3)


if __name__ == "__main__":
    player_day = build_player_day()
    path = save(player_day)
    print(f"Saved {len(player_day):,} player-days to {path}")
    print(f"Players: {player_day['player_id'].nunique()}  Teams: {sorted(player_day['team'].unique())}")
    print(f"Dates: {player_day['date'].min().date()} to {player_day['date'].max().date()}")
    print("\nShare missing per metric:")
    print(missingness(player_day).to_string())

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    injuries = load_injury_days()
    injuries.to_parquet(PROCESSED_DIR / "injury_days.parquet", index=False)
    print(f"\nInjury reports: {len(injuries):,} player-days, {injuries['player_id'].nunique()} players, "
          f"severity {injuries['severity'].value_counts().to_dict()}")
    illness = load_illness_days()
    illness.to_parquet(PROCESSED_DIR / "illness_days.parquet", index=False)
    print(f"Illness reports: {len(illness):,} player-days, {illness['player_id'].nunique()} players")
    sessions = load_sessions()
    sessions.to_parquet(PROCESSED_DIR / "sessions.parquet", index=False)
    print(f"Training sessions: {len(sessions):,}")
