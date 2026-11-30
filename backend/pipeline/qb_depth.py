"""Build a lookup table of every NFL team's starter & backup QB with real lagged EPA/play ratings."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .features import TEAM_ALIAS
from .fetch import DATA_DIR, fetch_seasonal_dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def build_qb_depth_table(seasons: tuple[int, ...] = (2020, 2021, 2022, 2023, 2024, 2025, 2026)) -> pd.DataFrame:
    """Compute Bayesian-shrunk EPA/play for every NFL QB and identify each team's QB1 and QB2."""
    ps = fetch_seasonal_dataset("player_stats", seasons)
    ps["team"] = ps["team"].replace(TEAM_ALIAS)

    qbs = ps[ps["position"] == "QB"].copy()
    qbs["dropbacks"] = qbs["attempts"].fillna(0) + qbs["sacks_suffered"].fillna(0)
    qbs = qbs[qbs["dropbacks"] >= 3].copy()
    qbs["qb_epa_per_play"] = (
        qbs["passing_epa"].fillna(0) + qbs["rushing_epa"].fillna(0)
    ) / (qbs["dropbacks"] + qbs["carries"].fillna(0))
    qbs["sort_key"] = qbs["season"].astype("int64") * 100 + qbs["week"].astype("int64")
    qbs = qbs.sort_values(["player_id", "sort_key"])

    # Compute latest shrunk EPA/play per QB across their career (2020-2026)
    qb_prior = -0.09
    agg = (
        qbs.groupby("player_id", as_index=False)
        .agg(
            player_name=("player_display_name", "last"),
            latest_team=("team", "last"),
            latest_season=("season", "max"),
            latest_week=("week", "last"),
            games_played=("game_id", "nunique"),
            total_dropbacks=("dropbacks", "sum"),
            ewm_epa=("qb_epa_per_play", lambda s: float(s.ewm(span=10, min_periods=1).mean().iloc[-1])),
        )
    )
    w = agg["games_played"] / (agg["games_played"] + 4.0)
    agg["qb_rating"] = (w * agg["ewm_epa"] + (1.0 - w) * qb_prior).round(4)
    agg["player_key"] = agg["player_name"].str.lower().str.strip()

    # Load latest available depth charts (2025 or 2024) to get official QB1/QB2 ordering
    dc = fetch_seasonal_dataset("depth_charts", [2025, 2026])
    if dc.empty:
        dc = fetch_seasonal_dataset("depth_charts", [2024, 2025])

    rows = []
    # Also use 2026 player_stats to ensure current 2026 teams' QB1/QB2 are up to date
    recent_qbs = agg[agg["latest_season"] >= 2025].copy()
    rating_by_key = dict(zip(agg["player_key"], agg["qb_rating"]))
    games_by_key = dict(zip(agg["player_key"], agg["games_played"]))

    # Determine each team's recent QBs ordered by 2026 dropbacks (then 2025)
    qbs_26 = qbs[qbs["season"] == 2026]
    team_qb_26 = (
        qbs_26.groupby(["team", "player_id", "player_display_name"], as_index=False)["dropbacks"]
        .sum()
        .sort_values(["team", "dropbacks"], ascending=[True, False])
    )

    # Depth chart fallback for teams where backup QB hasn't thrown a pass in 2026 yet
    dc_qbs = pd.DataFrame()
    if not dc.empty:
        pos_col = "pos_abb" if "pos_abb" in dc.columns else ("position" if "position" in dc.columns else None)
        team_col = "team" if "team" in dc.columns else ("club_code" if "club_code" in dc.columns else None)
        name_col = "player_name" if "player_name" in dc.columns else ("full_name" if "full_name" in dc.columns else None)
        rank_col = "pos_rank" if "pos_rank" in dc.columns else ("depth_team" if "depth_team" in dc.columns else None)
        if pos_col and team_col and name_col:
            dc_q = dc[dc[pos_col] == "QB"].copy()
            dc_q["team"] = dc_q[team_col].replace(TEAM_ALIAS)
            dc_q["player_name"] = dc_q[name_col]
            if rank_col:
                dc_q["rank"] = pd.to_numeric(dc_q[rank_col], errors="coerce").fillna(9)
            else:
                dc_q["rank"] = 1
            if "dt" in dc_q.columns:
                dc_q = dc_q.sort_values(["team", "dt", "rank"], ascending=[True, False, True])
            elif "week" in dc_q.columns:
                dc_q = dc_q.sort_values(["team", "season", "week", "rank"], ascending=[True, False, False, True])
            dc_qbs = dc_q.drop_duplicates(subset=["team", "player_name"])[["team", "player_name", "rank"]]

    all_teams = sorted(set(team_qb_26["team"].unique()) | set(recent_qbs["latest_team"].unique()))
    for team in all_teams:
        seen: list[str] = []
        team_list = []

        # 1) QBs who took snaps for this team in 2026
        sub26 = team_qb_26[team_qb_26["team"] == team]
        for _, r in sub26.iterrows():
            name = str(r["player_display_name"])
            key = name.lower().strip()
            if key not in seen:
                seen.append(key)
                team_list.append(
                    {
                        "team": team,
                        "qb_name": name,
                        "player_key": key,
                        "depth_rank": len(team_list) + 1,
                        "qb_rating": float(rating_by_key.get(key, qb_prior)),
                        "career_games": int(games_by_key.get(key, 0)),
                    }
                )

        # 2) Fill backup QB from depth chart if needed
        if len(team_list) < 2 and not dc_qbs.empty:
            sub_dc = dc_qbs[dc_qbs["team"] == team].sort_values("rank")
            for _, r in sub_dc.iterrows():
                name = str(r["player_name"])
                key = name.lower().strip()
                if key not in seen:
                    seen.append(key)
                    team_list.append(
                        {
                            "team": team,
                            "qb_name": name,
                            "player_key": key,
                            "depth_rank": len(team_list) + 1,
                            "qb_rating": float(rating_by_key.get(key, qb_prior)),
                            "career_games": int(games_by_key.get(key, 0)),
                        }
                    )
                if len(team_list) >= 3:
                    break

        rows.extend(team_list[:3])

    out = pd.DataFrame(rows)
    dest = DATA_DIR / "qb_depth.parquet"
    out.to_parquet(dest, index=False)
    logger.info("Saved QB depth & ratings table (%d QBs across %d teams) to %s", len(out), out["team"].nunique(), dest)
    return out


if __name__ == "__main__":
    df = build_qb_depth_table()
    print(df[df["team"].isin(["BUF", "KC", "CIN", "BAL", "SF"])].to_string(index=False))
