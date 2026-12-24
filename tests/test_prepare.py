"""Data preparation on small files in SoccerMon's real format (day-first dates, team in the player ID)."""
import json

import pandas as pd

from src.prepare import build_player_day, load_illness_days, load_injury_days, load_sessions, parse_dates

A1 = "TeamA-d7299614-fa73-4f69-b5e9-f913e3154ff6"
B1 = "TeamB-11111111-2222-3333-4444-555555555555"


def write_raw(tmp_path):
    raw = tmp_path / "subjective"
    (raw / "wellness").mkdir(parents=True)
    (raw / "training-load").mkdir()
    (raw / "injury").mkdir()
    (raw / "illness").mkdir()
    # Wellness files name their first column "<Metric> Data"; load files call it "Date"
    (raw / "wellness" / "fatigue.csv").write_text(f"Fatigue Data,{A1},{B1}\n03.01.2020,3,\n04.01.2020,4,2\n")
    (raw / "training-load" / "daily_load.csv").write_text(f"Date,{A1},{B1}\n03.01.2020,300,0\n04.01.2020,0,450\n")
    (raw / "injury" / "injury.csv").write_text(
        "player_name,type,timestamp\n"
        f'{A1},"{{""right_thigh"":""minor""}}",04.01.2020\n'
        f'{A1},"{{""right_thigh"":""minor"",""left_knee"":""major""}}",04.01.2020\n'
        f'{B1},"{{""right_foot"":""minor""}}",20.03.2020\n')
    (raw / "illness" / "illness.csv").write_text(
        f'player_name,problems,timestamp\n{A1},"[""headache"",""fever""]",16.09.2020\n')
    (raw / "training-load" / "session.json").write_text(json.dumps(
        {A1: [{"srpe": 300, "rpe": 5, "duration": 60, "date": "03.01.2020"}]}))
    return tmp_path


def test_dates_are_read_day_first():
    parsed = parse_dates(pd.Series(["04.01.2021", "20.03.2020"]))
    assert list(parsed) == [pd.Timestamp("2021-01-04"), pd.Timestamp("2020-03-20")]  # 4 January, not 1 April


def test_player_day_table(tmp_path):
    table = build_player_day(write_raw(tmp_path)).set_index(["player_id", "date"])
    assert set(table["team"]) == {"TeamA", "TeamB"}  # team comes from the player ID
    assert table.loc[(A1, pd.Timestamp("2020-01-04")), "fatigue"] == 4
    assert table.loc[(B1, pd.Timestamp("2020-01-04")), "daily_load"] == 450
    assert pd.isna(table.loc[(B1, pd.Timestamp("2020-01-03")), "fatigue"])  # empty cell = no report


def test_injuries_keep_worst_severity_per_day(tmp_path):
    inj = load_injury_days(write_raw(tmp_path)).set_index("player_id")
    assert len(inj) == 2  # two reports on the same day for A1 count once
    assert inj.loc[A1, "severity"] == "major"
    assert inj.loc[A1, "date"] == pd.Timestamp("2020-01-04")
    assert inj.loc[B1, "team"] == "TeamB"


def test_illness_and_sessions(tmp_path):
    raw = write_raw(tmp_path)
    ill = load_illness_days(raw)
    assert ill.iloc[0]["symptoms"] == "headache, fever"
    sessions = load_sessions(raw)
    assert sessions.iloc[0]["srpe"] == 300 and sessions.iloc[0]["date"] == pd.Timestamp("2020-01-03")
