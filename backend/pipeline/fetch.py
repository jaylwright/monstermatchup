"""Data fetching & local caching for nflverse historical data and ESPN live feeds."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Matchup-NFL-App/0.1"}

NFLVERSE_BASE = "https://github.com/nflverse/nflverse-data/releases/download"

# Candidate URL templates per dataset (nflverse occasionally updates release paths)
DATASET_URLS: dict[str, list[str]] = {
    "schedules": [
        "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv",
        f"{NFLVERSE_BASE}/schedules/games.csv",
    ],
    "pbp": [
        f"{NFLVERSE_BASE}/pbp/play_by_play_{{season}}.parquet",
    ],
    "player_stats": [
        f"{NFLVERSE_BASE}/stats_player/stats_player_week_{{season}}.parquet",
        f"{NFLVERSE_BASE}/player_stats/player_stats_{{season}}.parquet",
    ],
    "team_stats": [
        f"{NFLVERSE_BASE}/stats_team/stats_team_week_{{season}}.parquet",
    ],
    "injuries": [
        f"{NFLVERSE_BASE}/injuries/injuries_{{season}}.parquet",
    ],
    "snap_counts": [
        f"{NFLVERSE_BASE}/snap_counts/snap_counts_{{season}}.parquet",
    ],
    "rosters_weekly": [
        f"{NFLVERSE_BASE}/rosters_weekly/roster_weekly_{{season}}.parquet",
    ],
    "depth_charts": [
        f"{NFLVERSE_BASE}/depth_charts/depth_charts_{{season}}.parquet",
    ],
}


def _download_file(urls: list[str], dest: Path, force: bool = False) -> Path | None:
    """Download from the first working URL into dest (with caching)."""
    if dest.exists() and not force:
        return dest

    for url in urls:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=60, stream=True)
            if resp.status_code == 200:
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                with open(tmp, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                tmp.replace(dest)
                logger.info("Downloaded %s -> %s", url, dest.name)
                return dest
        except requests.RequestException as exc:
            logger.warning("Failed downloading %s: %s", url, exc)
    return None


def fetch_schedules(force: bool = False) -> pd.DataFrame:
    """Fetch NFL game schedules & historical scores (1999-present)."""
    dest = DATA_DIR / "schedules.csv"
    path = _download_file(DATASET_URLS["schedules"], dest, force=force)
    if path is None:
        raise RuntimeError("Could not download NFL schedules from nflverse.")
    return pd.read_csv(path, low_memory=False)


def fetch_seasonal_dataset(
    dataset: str,
    seasons: Iterable[int],
    force: bool = False,
) -> pd.DataFrame:
    """Fetch and concatenate a per-season parquet dataset from nflverse."""
    if dataset not in DATASET_URLS:
        raise ValueError(f"Unknown dataset: {dataset}")

    frames: list[pd.DataFrame] = []
    for season in seasons:
        urls = [u.format(season=season) for u in DATASET_URLS[dataset]]
        dest = DATA_DIR / f"{dataset}_{season}.parquet"
        path = _download_file(urls, dest, force=force)
        if path is not None:
            df = pd.read_parquet(path)
            if "season" not in df.columns:
                df["season"] = season
            frames.append(df)
        else:
            logger.warning("Dataset '%s' not available for season %s", dataset, season)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def fetch_espn_scoreboard(week: int | None = None, season: int | None = None) -> dict:
    """Fetch live NFL scoreboard, matchups, odds, and venue info from ESPN."""
    url = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
    params: dict[str, str | int] = {}
    if week is not None:
        params["week"] = week
    if season is not None:
        params["dates"] = season
    resp = requests.get(url, params=params, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    return resp.json()


def fetch_espn_teams() -> list[dict]:
    """Fetch all 32 NFL teams from ESPN."""
    url = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams"
    resp = requests.get(url, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    teams = []
    for item in data.get("sports", [{}])[0].get("leagues", [{}])[0].get("teams", []):
        t = item.get("team", {})
        teams.append(
            {
                "id": t.get("id"),
                "abbreviation": t.get("abbreviation"),
                "displayName": t.get("displayName"),
                "shortDisplayName": t.get("shortDisplayName"),
            }
        )
    return teams


def fetch_espn_team_injuries(team_id: str) -> list[dict]:
    """Fetch live injury report for a single ESPN team ID (parallelized for speed)."""
    url = f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams/{team_id}"
    resp = requests.get(url, params={"enable": "roster,projection,stats"}, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    team_abbr = resp.json().get("team", {}).get("abbreviation")

    inj_url = (
        f"https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/teams/{team_id}/injuries"
    )
    injuries: list[dict] = []

    def _fetch_one(ref: str) -> dict | None:
        try:
            detail = requests.get(ref, headers=HEADERS, timeout=8).json()
            athlete_name = None
            athlete_pos = None
            athlete_ref = detail.get("athlete", {}).get("$ref")
            if athlete_ref:
                ath = requests.get(athlete_ref, headers=HEADERS, timeout=8).json()
                athlete_name = ath.get("displayName")
                athlete_pos = ath.get("position", {}).get("abbreviation")
            return {
                "team": team_abbr,
                "player": athlete_name,
                "position": athlete_pos,
                "status": detail.get("status"),
                "short_comment": detail.get("shortComment"),
                "date": detail.get("date"),
            }
        except requests.RequestException:
            return None

    try:
        inj_resp = requests.get(inj_url, params={"limit": 100}, headers=HEADERS, timeout=15)
        if inj_resp.status_code == 200:
            refs = [
                item["$ref"]
                for item in inj_resp.json().get("items", [])[:25]
                if item.get("$ref")
            ]
            with ThreadPoolExecutor(max_workers=10) as pool:
                for res in pool.map(_fetch_one, refs):
                    if res is not None:
                        injuries.append(res)
    except requests.RequestException as exc:
        logger.warning("Failed fetching ESPN injuries for team %s: %s", team_id, exc)
    return injuries


def save_json(obj: dict | list, filename: str) -> Path:
    dest = DATA_DIR / filename
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
    return dest
