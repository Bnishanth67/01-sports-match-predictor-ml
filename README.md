# Sports Match Predictor ML (Self-Scraped Real-World Data)

**Status:** `5/5 pytest passing` | **Live Interactive Demo:** `/nfl` route in `06-ai-copilot-fastapi-docker`

End-to-end NFL outcome predictor built on self-scraped public web data (zero Kaggle CSVs), featuring messy JSONL normalization, strict zero-leakage temporal feature engineering, probability calibration, and a CLI + live web matchup predictor across all 32 NFL teams.

## Pipeline Architecture
1. **Self-Sourced Scraper (`src/scraper.py`)**: Pulls raw nested NFL scoreboard JSON events across regular and postseason weeks (`2022-2026`) into `data/raw/nfl_games_raw.jsonl`.
2. **Messy Data Cleaner (`src/cleaner.py`)**: Normalizes historical team abbreviations (`WSH -> WAS`, `OAK -> LV`, `SD -> LAC`, `STL -> LAR`), filters uncompleted games, ties, and Pro Bowl exhibitions, deduplicates by `game_id`, and logs a data-quality report (`data/processed/quality_report.json`).
   - **Verified Run**: `1,429` raw events -> `1,341` valid games (`80` uncompleted, `4` ties, `4` exhibition games dropped).
3. **Leakage-Free Features (`src/features.py`)**: Computes chronological pre-game Elo ratings (with home-field advantage, margin-of-victory multiplier, and offseason mean reversion), rolling 5-game win rate, points for/against/diff, rest days, short-week flags, and neutral-site indicators.
4. **Time-Split Training & Calibration (`src/train.py`)**: Trains on `2022-2024` (`852` games) and evaluates strictly out-of-time on `2025-2026` (`489` games).
5. **Weekly Refresh Automation (`.github/workflows/weekly-refresh.yml`)**: Scheduled Tuesday pipeline to re-scrape new NFL games, clean, retrain, and verify calibration.

## Out-of-Time Benchmark (`2025-2026`, `489` Games)

| Model | Accuracy | ROC-AUC | Log-Loss | Brier Score |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (Home Rate) | 0.5317 | 0.5000 | 0.6927 | 0.2498 |
| Baseline (Elo Only) | 0.6339 | 0.7008 | 0.6279 | 0.2199 |
| Logistic Regression | 0.6646 | 0.6981 | 0.6303 | 0.2207 |
| Random Forest (Calibrated) | 0.6483 | 0.7091 | 0.6278 | 0.2191 |
| HistGradientBoosting (Calibrated) | 0.6339 | 0.6957 | 0.6375 | 0.2236 |

## Top 5 Feature Importances (Calibrated Random Forest)

| Feature | Importance |
| :--- | :---: |
| `elo_diff` | 20.3% |
| `elo_win_prob` | 17.8% |
| `point_diff_5_diff` | 10.7% |
| `home_pts_for_5` | 10.1% |
| `season_wp_diff` | 9.5% |

## Usage
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Scrape raw NFL events
python -m src.scraper --seasons 2022 2023 2024 2025 2026

# 2. Clean messy raw JSONL
python -m src.cleaner

# 3. Train & evaluate models
python -m src.train

# 4. Predict a neutral-site Super Bowl / playoff matchup
python -m src.predict --home KC --away PHI --neutral --playoff

# 5. Run tests
pytest -v
```
