"""Normalize and clean messy raw NFL JSONL events into a validated tabular CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

DEFAULT_RAW_PATH = Path("data/raw/nfl_games_raw.jsonl")
DEFAULT_CLEAN_PATH = Path("data/processed/nfl_games_clean.csv")
DEFAULT_QUALITY_PATH = Path("data/processed/quality_report.json")

# Historical / alternate NFL franchise abbreviation mapping
TEAM_ABBR_MAP = {
    "WSH": "WAS",
    "OAK": "LV",
    "SD": "LAC",
    "STL": "LAR",
    "LA": "LAR",
}

NON_NFL_TEAMS = {"AFC", "NFC"}


def normalize_team(abbr: Optional[str]) -> Optional[str]:
    if not abbr:
        return None
    clean = abbr.strip().upper()
    return TEAM_ABBR_MAP.get(clean, clean)


def _safe_int(val: Any) -> Optional[int]:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def parse_raw_event(ev: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Parse a single raw ESPN event dict; returns (row_dict, drop_reason)."""
    game_id = ev.get("id")
    if not game_id:
        return None, "missing_game_id"

    competitions = ev.get("competitions") or []
    if not competitions:
        return None, "missing_competitions"
    comp = competitions[0]

    status_type = (comp.get("status") or ev.get("status") or {}).get("type", {})
    if not status_type.get("completed", False):
        return None, "not_completed"

    competitors = comp.get("competitors") or []
    if len(competitors) != 2:
        return None, "invalid_competitor_count"

    home = next((c for c in competitors if c.get("homeAway") == "home"), None)
    away = next((c for c in competitors if c.get("homeAway") == "away"), None)
    if not home or not away:
        return None, "missing_home_away"

    home_team = normalize_team((home.get("team") or {}).get("abbreviation"))
    away_team = normalize_team((away.get("team") or {}).get("abbreviation"))
    if not home_team or not away_team:
        return None, "missing_team_abbr"

    if home_team in NON_NFL_TEAMS or away_team in NON_NFL_TEAMS:
        return None, "pro_bowl_or_exhibition"

    home_score = _safe_int(home.get("score"))
    away_score = _safe_int(away.get("score"))
    if home_score is None or away_score is None or home_score < 0 or away_score < 0:
        return None, "invalid_score"

    if home_score == away_score:
        return None, "tie_game"

    date_str = comp.get("date") or ev.get("date")
    if not date_str:
        return None, "missing_date"

    venue = comp.get("venue") or {}
    attendance = _safe_int(comp.get("attendance"))

    row = {
        "game_id": str(game_id),
        "date": date_str,
        "season": int(ev.get("_scrape_season") or (ev.get("season") or {}).get("year", 0)),
        "seasontype": int(
            ev.get("_scrape_seasontype") or (ev.get("season") or {}).get("type", 2)
        ),
        "week": int(ev.get("_scrape_week") or (ev.get("week") or {}).get("number", 0)),
        "home_team": home_team,
        "away_team": away_team,
        "home_score": home_score,
        "away_score": away_score,
        "point_diff": home_score - away_score,
        "home_win": 1 if home_score > away_score else 0,
        "is_neutral_site": int(bool(comp.get("neutralSite", False))),
        "is_indoor": int(bool(venue.get("indoor", False))),
        "is_playoff": int(int(ev.get("_scrape_seasontype", 2)) == 3),
        "attendance": attendance,
    }
    return row, None


def clean_raw_jsonl(
    raw_path: Path = DEFAULT_RAW_PATH,
    clean_path: Path = DEFAULT_CLEAN_PATH,
    quality_path: Path = DEFAULT_QUALITY_PATH,
) -> pd.DataFrame:
    """Clean raw JSONL events, deduplicate, and write processed CSV + quality report."""
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    quality_path.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    drop_counts: Dict[str, int] = {}
    total_raw = 0
    malformed_json = 0

    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total_raw += 1
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                malformed_json += 1
                drop_counts["malformed_json"] = drop_counts.get("malformed_json", 0) + 1
                continue

            row, reason = parse_raw_event(ev)
            if reason:
                drop_counts[reason] = drop_counts.get(reason, 0) + 1
            elif row is not None:
                rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No valid completed NFL games parsed from {raw_path}")

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["game_id"]).copy()
    duplicates_removed = before_dedup - len(df)

    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values(["date", "game_id"]).reset_index(drop=True)

    # Impute missing attendance with median and track missingness flag
    missing_attendance = int(df["attendance"].isna().sum())
    df["attendance_missing"] = df["attendance"].isna().astype(int)
    median_att = df["attendance"].median()
    df["attendance"] = df["attendance"].fillna(0 if pd.isna(median_att) else median_att)

    df.to_csv(clean_path, index=False)

    report = {
        "total_raw_records": total_raw,
        "valid_games_output": int(len(df)),
        "duplicates_removed": int(duplicates_removed),
        "missing_attendance_imputed": missing_attendance,
        "drop_reasons": drop_counts,
        "seasons_covered": sorted([int(s) for s in df["season"].unique()]),
    }
    quality_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean raw scraped NFL JSONL data.")
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_CLEAN_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_QUALITY_PATH)
    args = parser.parse_args()

    df = clean_raw_jsonl(args.raw, args.out, args.report)
    print(f"Cleaned {len(df)} NFL games -> {args.out}")


if __name__ == "__main__":
    main()
