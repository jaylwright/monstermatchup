"""One-command Tuesday weekly refresh for MonsterMatchup.

Clears only the current season's cached raw downloads (keeping 2020-2025 cached),
re-fetches the latest week's nflverse stats, retrains the v2 model, updates the
QB depth chart, and refreshes the Weeks 1-18 schedule with final scores.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .pipeline.features import TEAM_ALIAS
from .pipeline.qb_depth import build_qb_depth_table
from .pipeline.train import train_and_evaluate

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

CURRENT_SEASON = 2026
DATA_DIR = Path(__file__).resolve().parent / "data"


def refresh_weekly_data(season: int = CURRENT_SEASON) -> None:
    # 1. Remove only current-season cached raw files & schedules.csv so fresh data downloads
    to_clear = [
        DATA_DIR / "schedules.csv",
        DATA_DIR / f"team_stats_{season}.parquet",
        DATA_DIR / f"player_stats_{season}.parquet",
        DATA_DIR / f"snap_counts_{season}.parquet",
        DATA_DIR / f"injuries_{season}.parquet",
        DATA_DIR / f"pbp_{season}.parquet",
        DATA_DIR / f"depth_charts_{season}.parquet",
    ]
    for path in to_clear:
        if path.exists():
            path.unlink()
            logger.info("Cleared cached %s for fresh download", path.name)

    # 2. Re-download current season, retrain model & regenerate Time Machine predictions
    train_and_evaluate()

    # 3. Rebuild QB starter/backup depth & ratings table
    build_qb_depth_table()

    # 4. Refresh compact Weeks 1-18 schedule file with newly completed scores
    df = pd.read_csv(DATA_DIR / "schedules.csv", low_memory=False)
    s = df[(df["season"] == season) & (df["game_type"] == "REG")].copy()
    s["home_team"] = s["home_team"].replace(TEAM_ALIAS)
    s["away_team"] = s["away_team"].replace(TEAM_ALIAS)
    cols = [
        "game_id", "season", "week", "gameday", "gametime",
        "away_team", "home_team", "away_score", "home_score",
        "spread_line", "total_line", "div_game", "roof", "temp", "wind", "stadium",
    ]
    s = s[[c for c in cols if c in s.columns]].sort_values(["week", "gameday", "game_id"])
    s.to_parquet(DATA_DIR / f"schedule_{season}.parquet", index=False)
    logger.info("Weekly refresh complete! Ready to commit and push to redeploy.")


if __name__ == "__main__":
    refresh_weekly_data()
