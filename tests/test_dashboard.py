"""Smoke test: the dashboard starts and renders all tabs on a tiny fake dataset."""
import pandas as pd
from streamlit.testing.v1 import AppTest


def test_dashboard_renders(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "results").mkdir()
    dates = pd.date_range("2020-01-01", periods=40, freq="D")
    df = pd.DataFrame({"team": "TeamA", "player_id": ["p1"] * 40, "date": dates,
                       "daily_load": 300.0, "my_acwr": [1.0] * 39 + [1.8], "my_acwr_ewma": 1.0,
                       "fatigue_z": [0.0] * 39 + [-2.0]})
    df.to_parquet(tmp_path / "data/processed/player_day_metrics.parquet")
    pd.DataFrame({"predictor": ["my_acwr"], "odds_ratio": [1.1], "ci_low": [0.9], "ci_high": [1.3]}).to_csv(
        tmp_path / "results/main_7day.csv", index=False)

    import pathlib
    app = pathlib.Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    at = AppTest.from_file(str(app), default_timeout=30).run()
    assert not at.exception
    assert len(at.tabs) == 3
    assert any("ACWR 1.80" in str(v) for v in at.dataframe[0].value["reasons"])  # last day is flagged
