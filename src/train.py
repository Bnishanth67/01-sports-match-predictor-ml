"""Time-split training and calibration benchmark for NFL outcome prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_COLUMNS, build_features

DEFAULT_CLEAN_PATH = Path("data/processed/nfl_games_clean.csv")
DEFAULT_MODEL_PATH = Path("models/nfl_predictor.joblib")
DEFAULT_EVAL_PATH = Path("docs/eval_results.json")


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "log_loss": round(float(log_loss(y_true, probs)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
    }


def train_and_evaluate(
    clean_path: Path = DEFAULT_CLEAN_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    eval_path: Path = DEFAULT_EVAL_PATH,
    test_start_season: int = 2025,
) -> Dict[str, dict]:
    df_clean = pd.read_csv(clean_path)
    feat_df, latest_state = build_features(df_clean)

    # Strict temporal split: train on earlier seasons, test on recent seasons
    train_df = feat_df[feat_df["season"] < test_start_season].copy()
    test_df = feat_df[feat_df["season"] >= test_start_season].copy()
    if train_df.empty or test_df.empty:
        # Fallback to 80/20 chronological split if custom dataset has fewer seasons
        split_idx = int(len(feat_df) * 0.8)
        train_df = feat_df.iloc[:split_idx].copy()
        test_df = feat_df.iloc[split_idx:].copy()

    X_train = train_df[FEATURE_COLUMNS].values
    y_train = train_df["home_win"].values
    X_test = test_df[FEATURE_COLUMNS].values
    y_test = test_df["home_win"].values

    results: Dict[str, dict] = {}

    # Baseline 1: Always pick home team (using training home-win base rate)
    home_base_rate = float(y_train.mean())
    results["baseline_home_rate"] = evaluate_predictions(
        y_test, np.full(len(y_test), home_base_rate)
    )

    # Baseline 2: Pure Elo win probability
    results["baseline_elo_only"] = evaluate_predictions(
        y_test, test_df["elo_win_prob"].values
    )

    candidates = {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
            ]
        ),
        "random_forest": CalibratedClassifierCV(
            RandomForestClassifier(
                n_estimators=250, max_depth=6, min_samples_leaf=12, random_state=42
            ),
            cv=5,
            method="sigmoid",
        ),
        "hist_gradient_boosting": CalibratedClassifierCV(
            HistGradientBoostingClassifier(
                max_iter=150, max_depth=3, learning_rate=0.05, l2_regularization=1.0, random_state=42
            ),
            cv=5,
            method="sigmoid",
        ),
    }

    best_name = None
    best_model = None
    best_log_loss = float("inf")

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test, probs)
        results[name] = metrics
        if metrics["log_loss"] < best_log_loss:
            best_log_loss = metrics["log_loss"]
            best_name = name
            best_model = model

    model_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model_name": best_name,
        "model": best_model,
        "feature_columns": FEATURE_COLUMNS,
        "latest_team_state": latest_state,
        "train_games": int(len(train_df)),
        "test_games": int(len(test_df)),
    }
    joblib.dump(artifact, model_path)

    eval_payload = {
        "best_model": best_name,
        "train_games": int(len(train_df)),
        "test_games": int(len(test_df)),
        "test_start_season": test_start_season,
        "models": results,
    }
    eval_path.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")
    return eval_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate NFL ML predictor.")
    parser.add_argument("--clean", type=Path, default=DEFAULT_CLEAN_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--test-start-season", type=int, default=2025)
    args = parser.parse_args()

    summary = train_and_evaluate(
        args.clean, args.model, args.eval, args.test_start_season
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
