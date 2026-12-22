"""Build a clean, deduplicated 2026 lookup table of every NFL team's QB1/QB2/QB3 with real EPA/play ratings."""

from __future__ import annotations

import logging
import re

import pandas as pd

from .features import TEAM_ALIAS
from .fetch import DATA_DIR, fetch_seasonal_dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

_SUFFIX_RE = re.compile(r"\s+(jr\.?|sr\.?|ii|iii|iv)$", re.IGNORECASE)


def _canonical_key(name: str) -> str:
    s = _SUFFIX_RE.sub("", str(name).strip().lower())
    s = s.replace(".", "").replace("'", "")
    return " ".join(s.split())


def build_qb_depth_table(seasons: tuple[int, ...] = (2020, 2021, 2022, 2023, 2024, 2025, 2026)) -> pd.DataFrame:
    """Compute Bayesian-shrunk EPA/play for every NFL QB and assign each QB ONLY to their current 2026 team."""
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

    # Career shrunk EPA/play rating per QB (2020-2026)
    qb_prior = -0.09
    agg = (
        qbs.groupby("player_id", as_index=False)
        .agg(
            player_name=("player_display_name", "last"),
            latest_team=("team", "last"),
            latest_season=("season", "max"),
            latest_sort_key=("sort_key", "max"),
            games_played=("game_id", "nunique"),
            ewm_epa=("qb_epa_per_play", lambda s: float(s.ewm(span=10, min_periods=1).mean().iloc[-1])),
        )
    )
    w = agg["games_played"] / (agg["games_played"] + 4.0)
    agg["qb_rating"] = (w * agg["ewm_epa"] + (1.0 - w) * qb_prior).round(4)
    agg["canon_key"] = agg["player_name"].map(_canonical_key)

    rating_by_canon = dict(zip(agg["canon_key"], agg["qb_rating"]))
    games_by_canon = dict(zip(agg["canon_key"], agg["games_played"]))
    # Most recent 2026 team each QB actually played for
    qbs_26 = qbs[qbs["season"] == 2026].copy()
    qbs_26["canon_key"] = qbs_26["player_display_name"].map(_canonical_key)
    latest_played_team_26 = (
        qbs_26.sort_values("sort_key")
        .groupby("canon_key")["team"]
        .last()
        .to_dict()
    )
    dropbacks_26 = (
        qbs_26.groupby(["team", "canon_key"], as_index=False)
        .agg(qb_name=("player_display_name", "last"), dropbacks=("dropbacks", "sum"), last_wk=("week", "max"))
    )

    # Load ONLY the latest 2026 depth chart snapshot per team
    dc = fetch_seasonal_dataset("depth_charts", [2026])
    dc_qbs = pd.DataFrame()
    if not dc.empty:
        pos_col = "pos_abb" if "pos_abb" in dc.columns else ("position" if "position" in dc.columns else None)
        team_col = "team" if "team" in dc.columns else ("club_code" if "club_code" in dc.columns else None)
        name_col = "player_name" if "player_name" in dc.columns else ("full_name" if "full_name" in dc.columns else None)
        rank_col = "pos_rank" if "pos_rank" in dc.columns else ("depth_team" if "depth_team" in dc.columns else None)
        if pos_col and team_col and name_col:
            dc_q = dc[dc[pos_col] == "QB"].copy()
            dc_q["team"] = dc_q[team_col].replace(TEAM_ALIAS)
            dc_q["player_name"] = dc_q[name_col].astype(str)
            dc_q["canon_key"] = dc_q["player_name"].map(_canonical_key)
            dc_q["rank"] = pd.to_numeric(dc_q[rank_col], errors="coerce").fillna(9) if rank_col else 1
            # Keep only the latest date/week snapshot per team
            if "dt" in dc_q.columns:
                max_dt = dc_q.groupby("team")["dt"].transform("max")
                dc_q = dc_q[dc_q["dt"] == max_dt]
            elif "week" in dc_q.columns:
                max_wk = dc_q.groupby("team")["week"].transform("max")
                dc_q = dc_q[dc_q["week"] == max_wk]
            dc_qbs = (
                dc_q.sort_values(["team", "rank"])
                .drop_duplicates(subset=["team", "canon_key"])[["team", "player_name", "canon_key", "rank"]]
            )

    all_teams = sorted(set(dropbacks_26["team"].unique()) | (set(dc_qbs["team"].unique()) if not dc_qbs.empty else set()))
    rows = []
    assigned_global: set[str] = set()

    # Pass 1: Use latest 2026 depth chart order (respecting actual 2026 team transfers)
    for team in all_teams:
        team_list = []
        seen_canon: set[str] = set()

        if not dc_qbs.empty:
            sub_dc = dc_qbs[dc_qbs["team"] == team].sort_values("rank")
            for _, r in sub_dc.iterrows():
                ck = str(r["canon_key"])
                # Skip if player actually played more recently for a DIFFERENT team in 2026
                if ck in latest_played_team_26 and latest_played_team_26[ck] != team:
                    continue
                if ck in seen_canon or ck in assigned_global:
                    continue
                seen_canon.add(ck)
                assigned_global.add(ck)
                team_list.append(
                    {
                        "team": team,
                        "qb_name": str(r["player_name"]),
                        "player_key": str(r["player_name"]).lower().strip(),
                        "depth_rank": len(team_list) + 1,
                        "qb_rating": float(rating_by_canon.get(ck, qb_prior)),
                        "career_games": int(games_by_canon.get(ck, 0)),
                    }
                )
                if len(team_list) >= 3:
                    break

        # Supplement from 2026 dropbacks if fewer than 2 QBs listed on depth chart
        if len(team_list) < 2:
            sub26 = dropbacks_26[dropbacks_26["team"] == team].sort_values(
                ["last_wk", "dropbacks"], ascending=[False, False]
            )
            for _, r in sub26.iterrows():
                ck = str(r["canon_key"])
                if ck in latest_played_team_26 and latest_played_team_26[ck] != team:
                    continue
                if ck in seen_canon or ck in assigned_global:
                    continue
                seen_canon.add(ck)
                assigned_global.add(ck)
                team_list.append(
                    {
                        "team": team,
                        "qb_name": str(r["qb_name"]),
                        "player_key": str(r["qb_name"]).lower().strip(),
                        "depth_rank": len(team_list) + 1,
                        "qb_rating": float(rating_by_canon.get(ck, qb_prior)),
                        "career_games": int(games_by_canon.get(ck, 0)),
                    }
                )
                if len(team_list) >= 3:
                    break

        rows.extend(team_list)

    out = pd.DataFrame(rows)
    dest = DATA_DIR / "qb_depth.parquet"
    out.to_parquet(dest, index=False)
    logger.info("Saved clean 2026 QB depth table (%d QBs across %d teams) to %s", len(out), out["team"].nunique(), dest)
    return out


if __name__ == "__main__":
    df = build_qb_depth_table()
    print("Duplicates:", int(df["player_key"].duplicated().sum()))
    for team, g in df.groupby("team"):
        qbs = [f"{r['qb_name']} ({r['qb_rating']:+.2f})" for _, r in g.sort_values("depth_rank").head(2).iterrows()]
        print(f"{team:3s}: {' | '.join(qbs)}")
