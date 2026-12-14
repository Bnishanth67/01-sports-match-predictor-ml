"""Leakage-free temporal feature engineering (Elo + rolling form + rest days)."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Deque, Dict, List, Tuple

import pandas as pd

INITIAL_ELO = 1500.0
HOME_FIELD_ELO_ADV = 48.0
K_FACTOR = 20.0
SEASON_REGRESSION = 0.25  # Regress 25% toward mean between seasons


def expected_win_prob(elo_a: float, elo_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


def mov_multiplier(point_diff_winner: int, elo_diff_winner: float) -> float:
    """FiveThirtyEight-style margin-of-victory multiplier for NFL Elo updates."""
    return math.log(abs(point_diff_winner) + 1.0) * (
        2.2 / ((elo_diff_winner * 0.001) + 2.2)
    )


def build_features(df: pd.DataFrame, window: int = 5) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    """Compute strictly pre-game features for every game in chronological order.

    Returns:
        features_df: DataFrame with pre-game features + target `home_win`.
        latest_team_state: Final post-dataset Elo & rolling state per team for inference.
    """
    df = df.sort_values(["date", "game_id"]).reset_index(drop=True).copy()
    df["date"] = pd.to_datetime(df["date"], utc=True)

    elos: Dict[str, float] = defaultdict(lambda: INITIAL_ELO)
    history: Dict[str, Deque[dict]] = defaultdict(lambda: deque(maxlen=window))
    last_game_date: Dict[str, pd.Timestamp] = {}
    season_record: Dict[Tuple[str, int], List[int]] = defaultdict(lambda: [0, 0])

    current_season = None
    feature_rows: List[dict] = []

    for _, row in df.iterrows():
        season = int(row["season"])
        if current_season is not None and season != current_season:
            # Offseason mean reversion for all teams
            for team in list(elos.keys()):
                elos[team] = elos[team] * (1.0 - SEASON_REGRESSION) + INITIAL_ELO * SEASON_REGRESSION
        current_season = season

        home = row["home_team"]
        away = row["away_team"]
        game_date = row["date"]
        is_neutral = int(row["is_neutral_site"])

        # --- PRE-GAME FEATURES ONLY (no target leakage) ---
        home_elo_pre = elos[home]
        away_elo_pre = elos[away]
        hfa = 0.0 if is_neutral else HOME_FIELD_ELO_ADV
        elo_win_prob = expected_win_prob(home_elo_pre + hfa, away_elo_pre)

        def _team_rolling(team: str) -> Tuple[float, float, float, float]:
            hist = history[team]
            if not hist:
                return 0.5, 21.5, 21.5, 0.0
            n = len(hist)
            win_pct = sum(g["won"] for g in hist) / n
            pf = sum(g["pf"] for g in hist) / n
            pa = sum(g["pa"] for g in hist) / n
            pdiff = pf - pa
            return win_pct, pf, pa, pdiff

        h_win5, h_pf5, h_pa5, h_pdiff5 = _team_rolling(home)
        a_win5, a_pf5, a_pa5, a_pdiff5 = _team_rolling(away)

        def _season_wp(team: str) -> float:
            w, l = season_record[(team, season)]
            return w / (w + l) if (w + l) > 0 else 0.5

        h_season_wp = _season_wp(home)
        a_season_wp = _season_wp(away)

        def _rest_days(team: str) -> int:
            if team not in last_game_date:
                return 14
            days = (game_date - last_game_date[team]).days
            return max(3, min(days, 14))

        h_rest = _rest_days(home)
        a_rest = _rest_days(away)

        feature_rows.append(
            {
                "game_id": row["game_id"],
                "date": game_date,
                "season": season,
                "week": int(row["week"]),
                "home_team": home,
                "away_team": away,
                "home_elo_pre": home_elo_pre,
                "away_elo_pre": away_elo_pre,
                "elo_diff": (home_elo_pre + hfa) - away_elo_pre,
                "elo_win_prob": elo_win_prob,
                "home_win_pct_5": h_win5,
                "away_win_pct_5": a_win5,
                "win_pct_5_diff": h_win5 - a_win5,
                "home_pts_for_5": h_pf5,
                "away_pts_for_5": a_pf5,
                "home_pts_against_5": h_pa5,
                "away_pts_against_5": a_pa5,
                "home_point_diff_5": h_pdiff5,
                "away_point_diff_5": a_pdiff5,
                "point_diff_5_diff": h_pdiff5 - a_pdiff5,
                "home_season_wp": h_season_wp,
                "away_season_wp": a_season_wp,
                "season_wp_diff": h_season_wp - a_season_wp,
                "home_rest_days": h_rest,
                "away_rest_days": a_rest,
                "rest_days_diff": h_rest - a_rest,
                "home_short_week": int(h_rest <= 5),
                "away_short_week": int(a_rest <= 5),
                "is_neutral_site": is_neutral,
                "is_playoff": int(row["is_playoff"]),
                "is_indoor": int(row["is_indoor"]),
                "home_win": int(row["home_win"]),
            }
        )

        # --- POST-GAME STATE UPDATES ---
        h_score = int(row["home_score"])
        a_score = int(row["away_score"])
        home_won = 1 if h_score > a_score else 0

        if home_won:
            elo_diff_winner = (home_elo_pre + hfa) - away_elo_pre
        else:
            elo_diff_winner = away_elo_pre - (home_elo_pre + hfa)

        mult = mov_multiplier(h_score - a_score, elo_diff_winner)
        shift = K_FACTOR * mult * (home_won - elo_win_prob)
        elos[home] = home_elo_pre + shift
        elos[away] = away_elo_pre - shift

        history[home].append({"won": home_won, "pf": h_score, "pa": a_score})
        history[away].append({"won": 1 - home_won, "pf": a_score, "pa": h_score})

        last_game_date[home] = game_date
        last_game_date[away] = game_date

        if home_won:
            season_record[(home, season)][0] += 1
            season_record[(away, season)][1] += 1
        else:
            season_record[(away, season)][0] += 1
            season_record[(home, season)][1] += 1

    latest_state: Dict[str, dict] = {}
    for team in sorted(elos.keys()):
        hist = history[team]
        n = len(hist)
        win5 = sum(g["won"] for g in hist) / n if n else 0.5
        pf5 = sum(g["pf"] for g in hist) / n if n else 21.5
        pa5 = sum(g["pa"] for g in hist) / n if n else 21.5
        w, l = season_record[(team, current_season)] if current_season else (0, 0)
        latest_state[team] = {
            "elo": round(elos[team], 2),
            "win_pct_5": round(win5, 4),
            "pts_for_5": round(pf5, 2),
            "pts_against_5": round(pa5, 2),
            "point_diff_5": round(pf5 - pa5, 2),
            "season_wp": round(w / (w + l), 4) if (w + l) > 0 else 0.5,
            "last_game_date": last_game_date[team].isoformat(),
        }

    return pd.DataFrame(feature_rows), latest_state


FEATURE_COLUMNS = [
    "elo_diff",
    "elo_win_prob",
    "win_pct_5_diff",
    "point_diff_5_diff",
    "season_wp_diff",
    "rest_days_diff",
    "home_short_week",
    "away_short_week",
    "is_neutral_site",
    "is_playoff",
    "is_indoor",
    "home_pts_for_5",
    "away_pts_for_5",
    "home_pts_against_5",
    "away_pts_against_5",
]
