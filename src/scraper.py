"""Self-sourced NFL game scraper using ESPN's public scoreboard endpoint.

Saves raw, uncleaned nested JSON events (one event per line in JSONL) to
preserve real-world schema inconsistencies, missing odds/attendance, and
mid-season status variations before downstream cleaning.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Iterable, List

import requests

ESPN_SCOREBOARD_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
)
DEFAULT_RAW_PATH = Path("data/raw/nfl_games_raw.jsonl")


def fetch_week_events(
    session: requests.Session,
    season: int,
    seasontype: int,
    week: int,
    timeout: int = 15,
) -> List[dict]:
    """Fetch raw NFL scoreboard events for a given season, seasontype, and week."""
    params = {
        "dates": str(season),
        "seasontype": str(seasontype),
        "week": str(week),
    }
    resp = session.get(ESPN_SCOREBOARD_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    events = payload.get("events", [])
    for ev in events:
        ev["_scrape_season"] = season
        ev["_scrape_seasontype"] = seasontype
        ev["_scrape_week"] = week
    return events


def scrape_seasons(
    seasons: Iterable[int],
    output_path: Path = DEFAULT_RAW_PATH,
    delay_sec: float = 0.05,
) -> int:
    """Scrape regular season (seasontype=2) and postseason (seasontype=3) games."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept": "application/json",
        }
    )

    total_events = 0
    with output_path.open("w", encoding="utf-8") as f:
        for season in seasons:
            # Regular season: weeks 1..18; Postseason: weeks 1..5 (skip Pro Bowl later)
            schedule_grid = [(2, w) for w in range(1, 19)] + [
                (3, w) for w in range(1, 6)
            ]
            for seasontype, week in schedule_grid:
                try:
                    events = fetch_week_events(session, season, seasontype, week)
                except requests.RequestException as exc:
                    print(
                        f"[WARN] Failed season={season} type={seasontype} week={week}: {exc}"
                    )
                    continue

                for ev in events:
                    f.write(json.dumps(ev) + "\n")
                    total_events += 1

                if delay_sec > 0:
                    time.sleep(delay_sec)

    return total_events


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape raw NFL game data.")
    parser.add_argument(
        "--seasons",
        nargs="+",
        type=int,
        default=[2022, 2023, 2024, 2025, 2026],
        help="NFL seasons to scrape.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RAW_PATH,
        help="Output JSONL path.",
    )
    args = parser.parse_args()

    count = scrape_seasons(args.seasons, args.output)
    print(f"Scraped {count} raw NFL events -> {args.output}")


if __name__ == "__main__":
    main()
