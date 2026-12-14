"""Unit and integration tests for messy NFL cleaning, zero leakage, and training."""

import json
from pathlib import Path

import pandas as pd

from src.cleaner import clean_raw_jsonl, normalize_team
from src.features import INITIAL_ELO, build_features
from src.predict import predict_matchup
from src.train import train_and_evaluate


def _make_raw_event(
    game_id: str,
    date: str,
    season: int,
    week: int,
    home: str,
    away: str,
    home_score: int,
    away_score: int,
    completed: bool = True,
    neutral: bool = False,
) -> dict:
    return {
        "id": game_id,
        "date": date,
        "_scrape_season": season,
        "_scrape_seasontype": 2,
        "_scrape_week": week,
        "competitions": [
            {
                "date": date,
                "neutralSite": neutral,
                "venue": {"indoor": False},
                "status": {"type": {"completed": completed}},
                "competitors": [
                    {
                        "homeAway": "home",
                        "team": {"abbreviation": home},
                        "score": str(home_score),
                    },
                    {
                        "homeAway": "away",
                        "team": {"abbreviation": away},
                        "score": str(away_score),
                    },
                ],
            }
        ],
    }


def test_team_normalization():
    assert normalize_team("WSH") == "WAS"
    assert normalize_team("oak") == "LV"
    assert normalize_team("SD") == "LAC"


def test_cleaner_filters_incomplete_and_normalizes(tmp_path: Path):
    raw_file = tmp_path / "raw.jsonl"
    clean_file = tmp_path / "clean.csv"
    report_file = tmp_path / "report.json"

    events = [
        _make_raw_event("1", "2024-09-08T17:00Z", 2024, 1, "WSH", "NYG", 24, 17, True),
        _make_raw_event("1", "2024-09-08T17:00Z", 2024, 1, "WSH", "NYG", 24, 17, True),
        _make_raw_event("2", "2024-09-15T17:00Z", 2024, 2, "KC", "CIN", 0, 0, False),
        _make_raw_event("3", "2025-02-02T20:00Z", 2024, 4, "AFC", "NFC", 35, 30, True),
    ]
    raw_file.write_text("\n".join(json.dumps(e) for e in events) + "\n")

    df = clean_raw_jsonl(raw_file, clean_file, report_file)
    assert len(df) == 1
    assert df.iloc[0]["home_team"] == "WAS"
    report = json.loads(report_file.read_text())
    assert report["duplicates_removed"] == 1
    assert report["drop_reasons"]["not_completed"] == 1
    assert report["drop_reasons"]["pro_bowl_or_exhibition"] == 1


def test_zero_temporal_leakage_in_features():
    df = pd.DataFrame(
        [
            {
                "game_id": "g1",
                "date": "2024-09-08T17:00:00Z",
                "season": 2024,
                "week": 1,
                "home_team": "KC",
                "away_team": "BAL",
                "home_score": 27,
                "away_score": 20,
                "home_win": 1,
                "is_neutral_site": 0,
                "is_playoff": 0,
                "is_indoor": 0,
            },
            {
                "game_id": "g2",
                "date": "2024-09-15T17:00:00Z",
                "season": 2024,
                "week": 2,
                "home_team": "BAL",
                "away_team": "LV",
                "home_score": 23,
                "away_score": 26,
                "home_win": 0,
                "is_neutral_site": 0,
                "is_playoff": 0,
                "is_indoor": 0,
            },
        ]
    )
    feat_df, _ = build_features(df)
    # Game 1 must have exact initial Elo before any result is seen
    assert feat_df.iloc[0]["home_elo_pre"] == INITIAL_ELO
    assert feat_df.iloc[0]["away_elo_pre"] == INITIAL_ELO
    # Game 2 BAL lost game 1, so BAL's pre-game Elo must be < 1500
    assert feat_df.iloc[1]["home_elo_pre"] < INITIAL_ELO
    # LV hasn't played yet, so LV's pre-game Elo must still be 1500
    assert feat_df.iloc[1]["away_elo_pre"] == INITIAL_ELO


def test_end_to_end_train_and_predict(tmp_path: Path):
    rows = []
    teams = ["KC", "BUF", "PHI", "SF", "BAL", "DET"]
    gid = 100
    for season in [2023, 2024, 2025]:
        for week in range(1, 7):
            for i in range(0, len(teams), 2):
                h, a = teams[i], teams[i + 1]
                hs = 28 if (i + week) % 2 == 0 else 17
                aws = 20
                rows.append(
                    {
                        "game_id": str(gid),
                        "date": f"{season}-09-{week:02d}T17:00:00Z",
                        "season": season,
                        "week": week,
                        "home_team": h,
                        "away_team": a,
                        "home_score": hs,
                        "away_score": aws,
                        "home_win": 1 if hs > aws else 0,
                        "is_neutral_site": 0,
                        "is_playoff": 0,
                        "is_indoor": 0,
                    }
                )
                gid += 1
    clean_csv = tmp_path / "clean.csv"
    pd.DataFrame(rows).to_csv(clean_csv, index=False)

    model_path = tmp_path / "model.joblib"
    eval_path = tmp_path / "eval.json"
    summary = train_and_evaluate(clean_csv, model_path, eval_path, test_start_season=2025)
    assert "best_model" in summary
    pred = predict_matchup("KC", "PHI", model_path=model_path, neutral_site=True)
    assert 0.0 <= pred["home_win_probability"] <= 1.0
    assert round(pred["home_win_probability"] + pred["away_win_probability"], 3) == 1.0
