"""Discover and catalog all NFL statistics available from nflverse and ESPN."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from .fetch import (
    DATA_DIR,
    fetch_espn_scoreboard,
    fetch_espn_team_injuries,
    fetch_espn_teams,
    fetch_schedules,
    fetch_seasonal_dataset,
    save_json,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _summarize_df(name: str, df: pd.DataFrame) -> dict:
    if df.empty:
        return {"name": name, "available": False, "rows": 0, "columns": []}
    null_pct = (df.isna().mean() * 100).round(1).to_dict()
    return {
        "name": name,
        "available": True,
        "rows": int(len(df)),
        "column_count": int(len(df.columns)),
        "seasons": sorted(df["season"].dropna().unique().astype(int).tolist())
        if "season" in df.columns
        else [],
        "columns": [
            {
                "name": col,
                "dtype": str(df[col].dtype),
                "null_pct": float(null_pct[col]),
            }
            for col in df.columns
        ],
    }


def build_stats_catalog(sample_seasons: list[int] | None = None) -> dict:
    """Fetch sample seasons + live ESPN endpoints and catalog available stats."""
    if sample_seasons is None:
        sample_seasons = [2024, 2025]

    catalog: dict = {"nflverse": {}, "espn_live": {}}

    # 1. Schedules
    sched = fetch_schedules()
    recent_sched = sched[sched["season"] >= 2019]
    catalog["nflverse"]["schedules"] = _summarize_df("schedules", recent_sched)
    catalog["nflverse"]["schedules"]["all_seasons_range"] = [
        int(sched["season"].min()),
        int(sched["season"].max()),
    ]

    # 2. Seasonal nflverse datasets
    for ds in [
        "pbp",
        "player_stats",
        "team_stats",
        "injuries",
        "snap_counts",
        "rosters_weekly",
        "depth_charts",
    ]:
        df = fetch_seasonal_dataset(ds, sample_seasons)
        catalog["nflverse"][ds] = _summarize_df(ds, df)

    # 3. ESPN live endpoints
    try:
        sb = fetch_espn_scoreboard()
        events = sb.get("events", [])
        sample_games = []
        for ev in events[:5]:
            comp = ev.get("competitions", [{}])[0]
            competitors = comp.get("competitors", [])
            teams = {c.get("homeAway"): c.get("team", {}).get("abbreviation") for c in competitors}
            sample_games.append(
                {
                    "name": ev.get("shortName"),
                    "date": ev.get("date"),
                    "status": ev.get("status", {}).get("type", {}).get("description"),
                    "home": teams.get("home"),
                    "away": teams.get("away"),
                    "venue": comp.get("venue", {}).get("fullName"),
                }
            )
        catalog["espn_live"]["scoreboard"] = {
            "available": True,
            "season": sb.get("season", {}),
            "week": sb.get("week", {}),
            "events_count": len(events),
            "sample_games": sample_games,
        }
    except Exception as exc:
        catalog["espn_live"]["scoreboard"] = {"available": False, "error": str(exc)}

    try:
        teams = fetch_espn_teams()
        sample_inj = fetch_espn_team_injuries(teams[0]["id"]) if teams else []
        catalog["espn_live"]["teams_and_injuries"] = {
            "available": True,
            "teams_count": len(teams),
            "sample_team": teams[0] if teams else None,
            "sample_injuries_count": len(sample_inj),
            "sample_injuries": sample_inj[:5],
        }
    except Exception as exc:
        catalog["espn_live"]["teams_and_injuries"] = {"available": False, "error": str(exc)}

    out_path = save_json(catalog, "stats_catalog.json")
    logger.info("Saved stats catalog to %s", out_path)
    return catalog


def print_catalog_summary(catalog: dict) -> None:
    print("\n=== NFLVERSE DATASETS ===")
    for name, info in catalog["nflverse"].items():
        if not info.get("available"):
            print(f"  - {name}: NOT AVAILABLE")
            continue
        extra = ""
        if "all_seasons_range" in info:
            extra = f" (full range: {info['all_seasons_range'][0]}-{info['all_seasons_range'][1]})"
        print(
            f"  - {name}: {info['rows']:,} rows, {info['column_count']} cols, "
            f"seasons={info['seasons']}{extra}"
        )
    print("\n=== ESPN LIVE FEEDS ===")
    sb = catalog["espn_live"].get("scoreboard", {})
    print(f"  - scoreboard: available={sb.get('available')}, week={sb.get('week')}, events={sb.get('events_count')}")
    ti = catalog["espn_live"].get("teams_and_injuries", {})
    print(
        f"  - teams_and_injuries: available={ti.get('available')}, teams={ti.get('teams_count')}, "
        f"sample_injuries={ti.get('sample_injuries_count')}"
    )


if __name__ == "__main__":
    cat = build_stats_catalog()
    print_catalog_summary(cat)
