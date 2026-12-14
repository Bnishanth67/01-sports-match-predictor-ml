"""CLI matchup predictor using trained NFL model and latest team states."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import joblib
import numpy as np

from src.cleaner import normalize_team
from src.features import HOME_FIELD_ELO_ADV, expected_win_prob

DEFAULT_MODEL_PATH = Path("models/nfl_predictor.joblib")


def predict_matchup(
    home_team: str,
    away_team: str,
    model_path: Path = DEFAULT_MODEL_PATH,
    neutral_site: bool = False,
    playoff: bool = False,
    indoor: bool = False,
    home_rest_days: int = 7,
    away_rest_days: int = 7,
) -> Dict[str, object]:
    artifact = joblib.load(model_path)
    state = artifact["latest_team_state"]

    home = normalize_team(home_team)
    away = normalize_team(away_team)
    if home not in state:
        raise ValueError(f"Unknown home team '{home}'. Available: {sorted(state.keys())}")
    if away not in state:
        raise ValueError(f"Unknown away team '{away}'. Available: {sorted(state.keys())}")

    hs = state[home]
    aws = state[away]
    hfa = 0.0 if neutral_site else HOME_FIELD_ELO_ADV

    row = {
        "elo_diff": (hs["elo"] + hfa) - aws["elo"],
        "elo_win_prob": expected_win_prob(hs["elo"] + hfa, aws["elo"]),
        "win_pct_5_diff": hs["win_pct_5"] - aws["win_pct_5"],
        "point_diff_5_diff": hs["point_diff_5"] - aws["point_diff_5"],
        "season_wp_diff": hs["season_wp"] - aws["season_wp"],
        "rest_days_diff": home_rest_days - away_rest_days,
        "home_short_week": int(home_rest_days <= 5),
        "away_short_week": int(away_rest_days <= 5),
        "is_neutral_site": int(neutral_site),
        "is_playoff": int(playoff),
        "is_indoor": int(indoor),
        "home_pts_for_5": hs["pts_for_5"],
        "away_pts_for_5": aws["pts_for_5"],
        "home_pts_against_5": hs["pts_against_5"],
        "away_pts_against_5": aws["pts_against_5"],
    }

    cols = artifact["feature_columns"]
    X = np.array([[row[c] for c in cols]], dtype=float)
    home_prob = float(artifact["model"].predict_proba(X)[0, 1])
    away_prob = 1.0 - home_prob

    return {
        "matchup": f"{away} @ {home}" if not neutral_site else f"{away} vs {home} (Neutral)",
        "model_used": artifact["model_name"],
        "home_team": home,
        "away_team": away,
        "home_win_probability": round(home_prob, 4),
        "away_win_probability": round(away_prob, 4),
        "predicted_winner": home if home_prob >= 0.5 else away,
        "drivers": {
            "home_elo": hs["elo"],
            "away_elo": aws["elo"],
            "elo_diff_with_hfa": round(row["elo_diff"], 2),
            "home_point_diff_last_5": hs["point_diff_5"],
            "away_point_diff_last_5": aws["point_diff_5"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict NFL matchup win probability.")
    parser.add_argument("--home", required=True, help="Home team abbreviation (e.g. KC)")
    parser.add_argument("--away", required=True, help="Away team abbreviation (e.g. PHI)")
    parser.add_argument("--neutral", action="store_true", help="Neutral site (e.g. Super Bowl)")
    parser.add_argument("--playoff", action="store_true", help="Playoff game")
    parser.add_argument("--indoor", action="store_true", help="Indoor stadium")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    result = predict_matchup(
        home_team=args.home,
        away_team=args.away,
        model_path=args.model,
        neutral_site=args.neutral,
        playoff=args.playoff,
        indoor=args.indoor,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
