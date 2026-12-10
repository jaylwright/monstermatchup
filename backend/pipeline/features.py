"""Feature engineering v2 for Matchup:
- Strictly-lagged team efficiency + Opponent-Adjusted EPA (Strength of Schedule)
- Garbage-time-filtered Play-by-Play stats (neutral EPA, success rate, red-zone TD%, 3rd-down %, explosive plays)
- Smarter Player Availability (QB rating & backup dropoff, weighted snap/EPA injury impact,
  returning-player bounce-back, and matchup-specific OL/Secondary injury interactions)
- Outdoor-appropriate Weather features (automatically zeroed for domes; wind x pass-rate & freezing effects)
"""

from __future__ import annotations

import logging
from typing import Iterable

import numpy as np
import pandas as pd

from .fetch import fetch_schedules, fetch_seasonal_dataset

logger = logging.getLogger(__name__)

INJURY_MISS_PROB: dict[str, float] = {
    "Out": 1.0,
    "IR": 1.0,
    "Injured Reserve": 1.0,
    "PUP": 1.0,
    "Suspended": 1.0,
    "Doubtful": 0.75,
    "Questionable": 0.25,
    "Probable": 0.05,
}

OFF_POS_WEIGHT: dict[str, float] = {
    "QB": 4.5,
    "WR": 1.4,
    "T": 1.2,
    "OT": 1.2,
    "TE": 0.9,
    "RB": 0.85,
    "G": 0.75,
    "C": 0.75,
    "OL": 0.85,
    "FB": 0.2,
}

DEF_POS_WEIGHT: dict[str, float] = {
    "DE": 1.35,
    "OLB": 1.25,
    "EDGE": 1.35,
    "CB": 1.35,
    "DT": 1.0,
    "NT": 0.85,
    "DL": 1.1,
    "LB": 1.0,
    "ILB": 1.0,
    "MLB": 1.0,
    "S": 1.05,
    "FS": 1.05,
    "SS": 1.0,
    "DB": 1.1,
}

OL_POSITIONS = {"T", "OT", "G", "C", "OL"}
SECONDARY_POSITIONS = {"CB", "S", "FS", "SS", "DB"}

TEAM_ALIAS: dict[str, str] = {
    "OAK": "LV",
    "STL": "LA",
    "SD": "LAC",
    "WSH": "WAS",
    "JAC": "JAX",
}


def _norm_team(series: pd.Series) -> pd.Series:
    return series.replace(TEAM_ALIAS)


def _compute_pbp_situational_stats(pbp: pd.DataFrame) -> pd.DataFrame:
    """Extract garbage-time-filtered efficiency, red-zone TD%, 3rd-down %, and explosive rate."""
    if pbp.empty:
        return pd.DataFrame(columns=["game_id", "team"])

    cols = [
        "game_id",
        "posteam",
        "defteam",
        "play_type",
        "epa",
        "success",
        "yards_gained",
        "down",
        "third_down_converted",
        "third_down_failed",
        "yardline_100",
        "touchdown",
        "fixed_drive",
        "wp",
        "qb_kneel",
        "qb_spike",
    ]
    avail = [c for c in cols if c in pbp.columns]
    p = pbp[avail].copy()
    p = p[p["play_type"].isin(["pass", "run"])].copy()
    if "qb_kneel" in p.columns:
        p = p[(p["qb_kneel"].fillna(0) == 0) & (p["qb_spike"].fillna(0) == 0)]

    p["posteam"] = _norm_team(p["posteam"])
    p["defteam"] = _norm_team(p["defteam"])

    # Competitive (non-garbage-time) plays: Win Probability between 5% and 95%
    if "wp" in p.columns:
        comp = p[(p["wp"] >= 0.05) & (p["wp"] <= 0.95)].copy()
    else:
        comp = p.copy()

    comp["is_pass"] = (comp["play_type"] == "pass").astype(float)
    comp["is_explosive"] = (comp["yards_gained"].fillna(0) >= 20).astype(float)

    # Offense competitive stats
    off_comp = comp.groupby(["game_id", "posteam"], as_index=False).agg(
        neutral_off_epa=("epa", "mean"),
        off_success_rate=("success", "mean"),
        off_explosive_rate=("is_explosive", "mean"),
        pass_rate=("is_pass", "mean"),
    ).rename(columns={"posteam": "team"})

    # Defense competitive stats allowed
    def_comp = comp.groupby(["game_id", "defteam"], as_index=False).agg(
        neutral_def_epa_allowed=("epa", "mean"),
        def_success_allowed=("success", "mean"),
        def_explosive_allowed=("is_explosive", "mean"),
    ).rename(columns={"defteam": "team"})

    # 3rd-down conversion rate (offense & defense allowed)
    third = p[p["down"] == 3].copy()
    if not third.empty and "third_down_converted" in third.columns:
        off_3rd = third.groupby(["game_id", "posteam"], as_index=False).agg(
            off_third_down_rate=("third_down_converted", "mean")
        ).rename(columns={"posteam": "team"})
        def_3rd = third.groupby(["game_id", "defteam"], as_index=False).agg(
            def_third_down_allowed=("third_down_converted", "mean")
        ).rename(columns={"defteam": "team"})
    else:
        off_3rd = pd.DataFrame(columns=["game_id", "team", "off_third_down_rate"])
        def_3rd = pd.DataFrame(columns=["game_id", "team", "def_third_down_allowed"])

    # Red-zone TD % (per red-zone drive)
    rz = p[p["yardline_100"].fillna(100) <= 20].copy()
    if not rz.empty and "fixed_drive" in rz.columns:
        rz_drives = rz.groupby(["game_id", "posteam", "defteam", "fixed_drive"], as_index=False).agg(
            rz_td=("touchdown", "max")
        )
        off_rz = rz_drives.groupby(["game_id", "posteam"], as_index=False).agg(
            off_rz_td_rate=("rz_td", "mean")
        ).rename(columns={"posteam": "team"})
        def_rz = rz_drives.groupby(["game_id", "defteam"], as_index=False).agg(
            def_rz_td_allowed=("rz_td", "mean")
        ).rename(columns={"defteam": "team"})
    else:
        off_rz = pd.DataFrame(columns=["game_id", "team", "off_rz_td_rate"])
        def_rz = pd.DataFrame(columns=["game_id", "team", "def_rz_td_allowed"])

    out = off_comp.merge(def_comp, on=["game_id", "team"], how="outer")
    out = out.merge(off_3rd, on=["game_id", "team"], how="left")
    out = out.merge(def_3rd, on=["game_id", "team"], how="left")
    out = out.merge(off_rz, on=["game_id", "team"], how="left")
    out = out.merge(def_rz, on=["game_id", "team"], how="left")
    return out


def _compute_team_rolling_features(
    schedules: pd.DataFrame,
    team_stats: pd.DataFrame,
    pbp: pd.DataFrame,
) -> pd.DataFrame:
    """Build strictly-lagged offensive, defensive, situational & SOS-adjusted rolling stats."""
    sched = schedules.copy()
    sched["home_team"] = _norm_team(sched["home_team"])
    sched["away_team"] = _norm_team(sched["away_team"])

    home_rows = sched[
        ["game_id", "season", "week", "home_team", "away_team", "home_score", "away_score"]
    ].rename(
        columns={
            "home_team": "team",
            "away_team": "opponent",
            "home_score": "points_for",
            "away_score": "points_against",
        }
    )
    away_rows = sched[
        ["game_id", "season", "week", "away_team", "home_team", "away_score", "home_score"]
    ].rename(
        columns={
            "away_team": "team",
            "home_team": "opponent",
            "away_score": "points_for",
            "home_score": "points_against",
        }
    )
    tg = pd.concat([home_rows, away_rows], ignore_index=True)

    # Merge team_stats
    ts = team_stats.copy()
    ts["team"] = _norm_team(ts["team"])
    ts["opponent_team"] = _norm_team(ts["opponent_team"])

    ts["total_plays"] = ts["attempts"].fillna(0) + ts["carries"].fillna(0) + ts["sacks_suffered"].fillna(0)
    ts["off_epa"] = ts["passing_epa"].fillna(0) + ts["rushing_epa"].fillna(0)
    ts["off_epa_per_play"] = np.where(ts["total_plays"] > 0, ts["off_epa"] / ts["total_plays"], 0.0)
    ts["pass_epa_per_att"] = np.where(
        (ts["attempts"].fillna(0) + ts["sacks_suffered"].fillna(0)) > 0,
        ts["passing_epa"].fillna(0) / (ts["attempts"].fillna(0) + ts["sacks_suffered"].fillna(0)),
        0.0,
    )
    ts["rush_epa_per_car"] = np.where(
        ts["carries"].fillna(0) > 0,
        ts["rushing_epa"].fillna(0) / ts["carries"].fillna(0),
        0.0,
    )
    ts["turnovers"] = ts["passing_interceptions"].fillna(0) + ts["fumbles_lost_total"].fillna(0)
    ts["total_yards"] = ts["passing_yards"].fillna(0) + ts["rushing_yards"].fillna(0)
    ts["yards_per_play"] = np.where(ts["total_plays"] > 0, ts["total_yards"] / ts["total_plays"], 0.0)
    ts["takeaways"] = ts["def_interceptions"].fillna(0) + ts["fumble_recovery_opp"].fillna(0)
    ts["sack_rate_def"] = ts["def_sacks"].fillna(0)

    ts_off = ts[
        [
            "game_id",
            "team",
            "off_epa_per_play",
            "pass_epa_per_att",
            "rush_epa_per_car",
            "passing_cpoe",
            "yards_per_play",
            "total_plays",
            "turnovers",
            "sacks_suffered",
            "takeaways",
            "sack_rate_def",
        ]
    ].drop_duplicates(subset=["game_id", "team"])

    ts_def = ts[
        ["game_id", "opponent_team", "off_epa_per_play", "pass_epa_per_att", "rush_epa_per_car", "yards_per_play"]
    ].rename(
        columns={
            "opponent_team": "team",
            "off_epa_per_play": "def_epa_allowed",
            "pass_epa_per_att": "def_pass_epa_allowed",
            "rush_epa_per_car": "def_rush_epa_allowed",
            "yards_per_play": "def_ypp_allowed",
        }
    ).drop_duplicates(subset=["game_id", "team"])

    pbp_sit = _compute_pbp_situational_stats(pbp)

    tg = tg.merge(ts_off, on=["game_id", "team"], how="left")
    tg = tg.merge(ts_def, on=["game_id", "team"], how="left")
    tg = tg.merge(pbp_sit, on=["game_id", "team"], how="left")
    tg = tg.sort_values(["team", "season", "week"]).reset_index(drop=True)

    # First-pass lagged raw EPA (needed to compute strictly-lagged opponent-adjusted EPA!)
    tg["raw_off_epa_lag"] = tg.groupby("team")["off_epa_per_play"].transform(
        lambda s: s.shift(1).ewm(span=12, min_periods=1).mean()
    )
    tg["raw_def_epa_lag"] = tg.groupby("team")["def_epa_allowed"].transform(
        lambda s: s.shift(1).ewm(span=12, min_periods=1).mean()
    )

    # Join opponent's pre-game defensive & offensive EPA into each game row
    opp_pre = tg[["game_id", "team", "raw_off_epa_lag", "raw_def_epa_lag"]].rename(
        columns={
            "team": "opponent",
            "raw_off_epa_lag": "opp_pre_off_epa",
            "raw_def_epa_lag": "opp_pre_def_epa",
        }
    )
    tg = tg.merge(opp_pre, on=["game_id", "opponent"], how="left")

    # Opponent-adjusted (SOS-adjusted) single-game EPA:
    # Offensive EPA over opponent's typical defense allowed; Defensive EPA allowed over opponent's typical offense
    tg["sos_off_epa"] = tg["off_epa_per_play"] - tg["opp_pre_def_epa"].fillna(0.0)
    tg["sos_def_epa_allowed"] = tg["def_epa_allowed"] - tg["opp_pre_off_epa"].fillna(0.0)

    metric_cols = [
        "points_for",
        "points_against",
        "off_epa_per_play",
        "pass_epa_per_att",
        "rush_epa_per_car",
        "passing_cpoe",
        "yards_per_play",
        "total_plays",
        "turnovers",
        "sacks_suffered",
        "takeaways",
        "sack_rate_def",
        "def_epa_allowed",
        "def_pass_epa_allowed",
        "def_rush_epa_allowed",
        "def_ypp_allowed",
        # v2: SOS-adjusted + garbage-time-filtered situational stats
        "sos_off_epa",
        "sos_def_epa_allowed",
        "neutral_off_epa",
        "neutral_def_epa_allowed",
        "off_success_rate",
        "def_success_allowed",
        "off_explosive_rate",
        "def_explosive_allowed",
        "pass_rate",
        "off_third_down_rate",
        "def_third_down_allowed",
        "off_rz_td_rate",
        "def_rz_td_allowed",
    ]

    # Build lagged rolling columns in a single dict to avoid DataFrame fragmentation
    new_cols: dict[str, pd.Series] = {}
    grp = tg.groupby("team", sort=False)
    for col in metric_cols:
        shifted = grp[col].shift(1)
        new_cols[f"{col}_ewm6"] = shifted.groupby(tg["team"]).transform(
            lambda s: s.ewm(span=6, min_periods=1).mean()
        )
        new_cols[f"{col}_ewm16"] = shifted.groupby(tg["team"]).transform(
            lambda s: s.ewm(span=16, min_periods=1).mean()
        )

    new_cols["season_games_played"] = tg.groupby(["team", "season"]).cumcount()

    base = tg[["game_id", "season", "week", "team"]].copy()
    return pd.concat([base, pd.DataFrame(new_cols, index=tg.index)], axis=1)


def _compute_player_availability_features(
    schedules: pd.DataFrame,
    player_stats: pd.DataFrame,
    snap_counts: pd.DataFrame,
    injuries: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute lagged QB ratings, injury impact, returning-player bounce-back & position-group losses."""
    ps = player_stats.copy()
    ps["team"] = _norm_team(ps["team"])
    qbs = ps[ps["position"] == "QB"].copy()
    qbs["dropbacks"] = qbs["attempts"].fillna(0) + qbs["sacks_suffered"].fillna(0)
    qbs = qbs[qbs["dropbacks"] >= 5].copy()
    qbs["qb_epa_per_play"] = (
        qbs["passing_epa"].fillna(0) + qbs["rushing_epa"].fillna(0)
    ) / (qbs["dropbacks"] + qbs["carries"].fillna(0))
    qbs = qbs.sort_values(["player_id", "season", "week"]).reset_index(drop=True)

    qb_prior = -0.08
    qb_history = qbs[["player_id", "season", "week", "qb_epa_per_play"]].copy()
    qb_history["sort_key"] = (
        qb_history["season"].astype("int64") * 100 + qb_history["week"].astype("int64")
    ).astype("int64")

    sched = schedules.copy()
    sched["home_team"] = _norm_team(sched["home_team"])
    sched["away_team"] = _norm_team(sched["away_team"])

    sched_qbs = pd.concat(
        [
            sched[["game_id", "season", "week", "home_team", "home_qb_id", "home_qb_name"]].rename(
                columns={"home_team": "team", "home_qb_id": "qb_id", "home_qb_name": "qb_name"}
            ),
            sched[["game_id", "season", "week", "away_team", "away_qb_id", "away_qb_name"]].rename(
                columns={"away_team": "team", "away_qb_id": "qb_id", "away_qb_name": "qb_name"}
            ),
        ],
        ignore_index=True,
    )
    sched_qbs["sort_key"] = (
        sched_qbs["season"].astype("int64") * 100 + sched_qbs["week"].astype("int64")
    ).astype("int64")

    qb_hist_sorted = qb_history.sort_values("sort_key")
    qb_hist_sorted["qb_cum_count"] = qb_hist_sorted.groupby("player_id").cumcount() + 1
    qb_hist_sorted["qb_ewm_after"] = qb_hist_sorted.groupby("player_id")[
        "qb_epa_per_play"
    ].transform(lambda s: s.ewm(span=10, min_periods=1).mean())
    w_after = qb_hist_sorted["qb_cum_count"] / (qb_hist_sorted["qb_cum_count"] + 4.0)
    qb_hist_sorted["qb_rating_after"] = (
        w_after * qb_hist_sorted["qb_ewm_after"] + (1.0 - w_after) * qb_prior
    )

    valid_sq = sched_qbs.dropna(subset=["qb_id"]).sort_values("sort_key")
    qb_merged = pd.merge_asof(
        valid_sq,
        qb_hist_sorted[["player_id", "sort_key", "qb_rating_after", "qb_cum_count"]].rename(
            columns={"player_id": "qb_id"}
        ),
        on="sort_key",
        by="qb_id",
        allow_exact_matches=False,
    )
    qb_merged["qb_rating"] = qb_merged["qb_rating_after"].fillna(qb_prior)
    qb_merged["qb_starts_prior"] = qb_merged["qb_cum_count"].fillna(0)
    qb_merged = qb_merged.sort_values(["team", "sort_key"])
    qb_merged["team_avg_qb_rating"] = qb_merged.groupby("team")["qb_rating"].transform(
        lambda s: s.shift(1).ewm(span=8, min_periods=1).mean()
    )
    qb_merged["qb_rating_delta"] = (
        qb_merged["qb_rating"] - qb_merged["team_avg_qb_rating"].fillna(qb_merged["qb_rating"])
    )

    # 2. Lagged snap counts & player value
    sc = snap_counts.copy()
    sc["team"] = _norm_team(sc["team"])
    sc["sort_key"] = (sc["season"].astype("int64") * 100 + sc["week"].astype("int64")).astype("int64")
    sc["player_key"] = sc["player"].str.lower().str.strip()
    sc = sc.sort_values(["player_key", "sort_key"])

    sc["off_pct_ewm"] = sc.groupby("player_key")["offense_pct"].transform(
        lambda s: s.ewm(span=8, min_periods=1).mean()
    )
    sc["def_pct_ewm"] = sc.groupby("player_key")["defense_pct"].transform(
        lambda s: s.ewm(span=8, min_periods=1).mean()
    )
    sc["off_weight"] = sc["position"].map(OFF_POS_WEIGHT).fillna(0.0)
    sc["def_weight"] = sc["position"].map(DEF_POS_WEIGHT).fillna(0.0)
    sc["off_value"] = sc["off_weight"] * sc["off_pct_ewm"].fillna(0.0)
    sc["def_value"] = sc["def_weight"] * sc["def_pct_ewm"].fillna(0.0)
    sc["ol_value"] = np.where(sc["position"].isin(OL_POSITIONS), sc["off_value"], 0.0)
    sc["sec_value"] = np.where(sc["position"].isin(SECONDARY_POSITIONS), sc["def_value"], 0.0)

    skill_ps = ps[
        ["player_display_name", "season", "week", "passing_epa", "rushing_epa", "receiving_epa"]
    ].copy()
    skill_ps["player_key"] = skill_ps["player_display_name"].str.lower().str.strip()
    skill_ps["sort_key"] = (
        skill_ps["season"].astype("int64") * 100 + skill_ps["week"].astype("int64")
    ).astype("int64")
    skill_ps["player_epa"] = (
        skill_ps["passing_epa"].fillna(0)
        + skill_ps["rushing_epa"].fillna(0)
        + skill_ps["receiving_epa"].fillna(0)
    )
    skill_ps = skill_ps.sort_values(["player_key", "sort_key"])
    skill_ps["epa_ewm"] = skill_ps.groupby("player_key")["player_epa"].transform(
        lambda s: s.ewm(span=8, min_periods=1).mean()
    )

    inj = injuries.copy()
    if not inj.empty:
        inj["team"] = _norm_team(inj["team"])
        inj["miss_prob"] = inj["report_status"].map(INJURY_MISS_PROB).fillna(0.0)
        inj = inj[inj["miss_prob"] > 0].copy()
        inj["player_key"] = inj["full_name"].str.lower().str.strip()
        inj["sort_key"] = (inj["season"].astype("int64") * 100 + inj["week"].astype("int64")).astype("int64")
        inj = inj.sort_values("sort_key")

        sc_for_merge = sc[
            ["player_key", "sort_key", "off_pct_ewm", "def_pct_ewm", "off_value", "def_value", "ol_value", "sec_value"]
        ].sort_values("sort_key")

        inj_val = pd.merge_asof(
            inj, sc_for_merge, on="sort_key", by="player_key", allow_exact_matches=False
        )
        skill_for_merge = skill_ps[["player_key", "sort_key", "epa_ewm"]].sort_values("sort_key")
        inj_val = pd.merge_asof(
            inj_val.sort_values("sort_key"),
            skill_for_merge,
            on="sort_key",
            by="player_key",
            allow_exact_matches=False,
        )

        inj_val["off_value"] = inj_val["off_value"].fillna(0.15)
        inj_val["def_value"] = inj_val["def_value"].fillna(0.15)
        inj_val["ol_value"] = inj_val["ol_value"].fillna(0.0)
        inj_val["sec_value"] = inj_val["sec_value"].fillna(0.0)
        inj_val["epa_bonus"] = inj_val["epa_ewm"].fillna(0.0).clip(lower=0.0, upper=8.0) * 0.25

        inj_val["weighted_off_miss"] = (inj_val["off_value"] + inj_val["epa_bonus"]) * inj_val["miss_prob"]
        inj_val["weighted_def_miss"] = inj_val["def_value"] * inj_val["miss_prob"]
        inj_val["weighted_ol_miss"] = inj_val["ol_value"] * inj_val["miss_prob"]
        inj_val["weighted_sec_miss"] = inj_val["sec_value"] * inj_val["miss_prob"]
        inj_val["is_off_starter_out"] = (
            (inj_val["off_pct_ewm"].fillna(0) >= 0.5) & (inj_val["miss_prob"] >= 0.75)
        ).astype(float)
        inj_val["is_def_starter_out"] = (
            (inj_val["def_pct_ewm"].fillna(0) >= 0.5) & (inj_val["miss_prob"] >= 0.75)
        ).astype(float)
        inj_val["is_qb_out"] = (
            (inj_val["position"] == "QB") & (inj_val["miss_prob"] >= 0.75)
        ).astype(float)

        team_inj = inj_val.groupby(["season", "week", "team"], as_index=False).agg(
            off_missing_value=("weighted_off_miss", "sum"),
            def_missing_value=("weighted_def_miss", "sum"),
            ol_missing_value=("weighted_ol_miss", "sum"),
            sec_missing_value=("weighted_sec_miss", "sum"),
            missing_starters_off=("is_off_starter_out", "sum"),
            missing_starters_def=("is_def_starter_out", "sum"),
            qb_injury_flag=("is_qb_out", "max"),
        )
    else:
        team_inj = pd.DataFrame(
            columns=[
                "season", "week", "team",
                "off_missing_value", "def_missing_value", "ol_missing_value", "sec_missing_value",
                "missing_starters_off", "missing_starters_def", "qb_injury_flag",
            ]
        )

    team_avail = qb_merged[
        ["game_id", "season", "week", "team", "qb_name", "qb_rating", "qb_rating_delta", "qb_starts_prior"]
    ].merge(team_inj, on=["season", "week", "team"], how="left")

    for col in [
        "off_missing_value", "def_missing_value", "ol_missing_value", "sec_missing_value",
        "missing_starters_off", "missing_starters_def", "qb_injury_flag",
    ]:
        team_avail[col] = team_avail[col].fillna(0.0)

    # Returning-player bounce-back: positive when key players return compared to recent 3-week avg missing value
    team_avail = team_avail.sort_values(["team", "season", "week"]).reset_index(drop=True)
    prev_off_miss = team_avail.groupby("team")["off_missing_value"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    ).fillna(0.0)
    prev_def_miss = team_avail.groupby("team")["def_missing_value"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    ).fillna(0.0)
    team_avail["returning_off_value"] = (prev_off_miss - team_avail["off_missing_value"]).clip(lower=0.0)
    team_avail["returning_def_value"] = (prev_def_miss - team_avail["def_missing_value"]).clip(lower=0.0)

    # Latest player value table for live app predictions & player In/Out toggling
    # Group by player_key ONLY so traded / free-agent players appear ONLY on their current team
    latest_snaps = (
        sc.sort_values("sort_key")
        .groupby("player_key", as_index=False)
        .last()[
            [
                "team", "player", "player_key", "position", "season", "week",
                "off_pct_ewm", "def_pct_ewm", "off_value", "def_value", "ol_value", "sec_value",
            ]
        ]
    )
    latest_epa = (
        skill_ps.sort_values("sort_key")
        .groupby("player_key", as_index=False)
        .last()[["player_key", "epa_ewm"]]
    )
    latest_players = latest_snaps.merge(latest_epa, on="player_key", how="left")
    latest_players["epa_ewm"] = latest_players["epa_ewm"].fillna(0.0)
    latest_players["off_impact"] = (
        latest_players["off_value"] + latest_players["epa_ewm"].clip(lower=0.0, upper=8.0) * 0.25
    )
    latest_players["def_impact"] = latest_players["def_value"]

    # Keep ONLY players who have appeared in the current active season (no stale prior-season rosters)
    max_s = int(latest_players["season"].max())
    latest_players = latest_players[latest_players["season"] == max_s].reset_index(drop=True)

    return team_avail, latest_players


def build_modeling_dataset(
    seasons: Iterable[int] = (2020, 2021, 2022, 2023, 2024, 2025, 2026),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Download datasets and build a unified team-perspective game dataset (v2)."""
    seasons = list(seasons)
    logger.info("Loading schedules, team_stats, player_stats, snap_counts, injuries, pbp for %s...", seasons)

    schedules = fetch_schedules()
    schedules = schedules[schedules["season"].isin(seasons)].copy()
    schedules["home_team"] = _norm_team(schedules["home_team"])
    schedules["away_team"] = _norm_team(schedules["away_team"])

    team_stats = fetch_seasonal_dataset("team_stats", seasons)
    player_stats = fetch_seasonal_dataset("player_stats", seasons)
    snap_counts = fetch_seasonal_dataset("snap_counts", seasons)
    injuries = fetch_seasonal_dataset("injuries", seasons)
    pbp = fetch_seasonal_dataset("pbp", seasons)

    logger.info(
        "Loaded: schedules=%d, team_stats=%d, player_stats=%d, snap_counts=%d, injuries=%d, pbp=%d",
        len(schedules), len(team_stats), len(player_stats), len(snap_counts), len(injuries), len(pbp),
    )

    team_rolling = _compute_team_rolling_features(schedules, team_stats, pbp)
    team_avail, latest_players = _compute_player_availability_features(
        schedules, player_stats, snap_counts, injuries
    )

    team_feats = team_rolling.merge(
        team_avail.drop(columns=["season", "week"]),
        on=["game_id", "team"],
        how="left",
    )

    base_cols = [
        "game_id", "season", "week", "game_type", "gameday", "div_game",
        "roof", "temp", "wind", "spread_line", "total_line", "location",
    ]

    home_side = schedules[
        base_cols + ["home_team", "away_team", "home_score", "away_score", "home_rest", "away_rest"]
    ].rename(
        columns={
            "home_team": "team",
            "away_team": "opponent",
            "home_score": "points_scored",
            "away_score": "opp_points_scored",
            "home_rest": "team_rest",
            "away_rest": "opp_rest",
        }
    )
    home_side["is_home"] = (home_side["location"] == "Home").astype(float)
    home_side["vegas_implied_pts"] = (home_side["total_line"] + home_side["spread_line"]) / 2.0

    away_side = schedules[
        base_cols + ["away_team", "home_team", "away_score", "home_score", "away_rest", "home_rest"]
    ].rename(
        columns={
            "away_team": "team",
            "home_team": "opponent",
            "away_score": "points_scored",
            "home_score": "opp_points_scored",
            "away_rest": "team_rest",
            "home_rest": "opp_rest",
        }
    )
    away_side["is_home"] = 0.0
    away_side["vegas_implied_pts"] = (away_side["total_line"] - away_side["spread_line"]) / 2.0

    df = pd.concat([home_side, away_side], ignore_index=True)

    # Join team and opponent features
    feat_cols = [c for c in team_feats.columns if c not in ("game_id", "season", "week", "team", "qb_name")]
    team_ren = {c: f"team_{c}" for c in feat_cols}
    opp_ren = {c: f"opp_{c}" for c in feat_cols}

    df = df.merge(
        team_feats[["game_id", "team", "qb_name"] + feat_cols].rename(columns={"qb_name": "team_qb_name", **team_ren}),
        on=["game_id", "team"],
        how="left",
    )
    df = df.merge(
        team_feats[["game_id", "team"] + feat_cols].rename(columns={"team": "opponent", **opp_ren}),
        on=["game_id", "opponent"],
        how="left",
    )

    # Context, weather (outdoor-aware!), and matchup interaction features in one concat
    is_dome = df["roof"].isin(["dome", "closed"]).astype(float)
    is_outdoor = 1.0 - is_dome
    temp_clean = np.where(is_dome == 1.0, 70.0, df["temp"].fillna(62.0))
    wind_clean = np.where(is_dome == 1.0, 0.0, df["wind"].fillna(7.0))

    derived = pd.DataFrame(
        {
            "rest_diff": df["team_rest"].fillna(7) - df["opp_rest"].fillna(7),
            "is_dome": is_dome,
            "is_outdoor": is_outdoor,
            "temp_clean": temp_clean,
            "wind_clean": wind_clean,
            "outdoor_freezing": is_outdoor * (temp_clean <= 32.0).astype(float),
            "outdoor_high_wind": is_outdoor * np.maximum(0.0, wind_clean - 12.0),
            "outdoor_wind_pass_penalty": is_outdoor * wind_clean * df["team_pass_rate_ewm16"].fillna(0.57),
            "is_playoff": (df["game_type"] != "REG").astype(float),
            "matchup_epa_edge_ewm6": df["team_off_epa_per_play_ewm6"] + df["opp_def_epa_allowed_ewm6"],
            "matchup_epa_edge_ewm16": df["team_off_epa_per_play_ewm16"] + df["opp_def_epa_allowed_ewm16"],
            "matchup_sos_epa_edge_ewm16": df["team_sos_off_epa_ewm16"] + df["opp_sos_def_epa_allowed_ewm16"],
            "matchup_neutral_epa_edge": df["team_neutral_off_epa_ewm16"] + df["opp_neutral_def_epa_allowed_ewm16"],
            "matchup_pass_edge_ewm6": df["team_pass_epa_per_att_ewm6"] + df["opp_def_pass_epa_allowed_ewm6"],
            "matchup_rush_edge_ewm6": df["team_rush_epa_per_car_ewm6"] + df["opp_def_rush_epa_allowed_ewm6"],
            "matchup_rz_edge": df["team_off_rz_td_rate_ewm16"] + df["opp_def_rz_td_allowed_ewm16"],
            "expected_pace_ewm6": (df["team_total_plays_ewm6"] + df["opp_total_plays_ewm6"]) / 2.0,
            "pts_matchup_ewm6": (df["team_points_for_ewm6"] + df["opp_points_against_ewm6"]) / 2.0,
            "pts_matchup_ewm16": (df["team_points_for_ewm16"] + df["opp_points_against_ewm16"]) / 2.0,
            "net_availability_edge": df["opp_def_missing_value"].fillna(0.0) - df["team_off_missing_value"].fillna(0.0),
            "ol_inj_vs_pass_rush": df["team_ol_missing_value"].fillna(0.0) * df["opp_sack_rate_def_ewm16"].fillna(2.3),
            "sec_inj_vs_pass_off": df["opp_sec_missing_value"].fillna(0.0) * df["team_pass_epa_per_att_ewm16"].fillna(0.0),
        },
        index=df.index,
    )
    df = pd.concat([df, derived], axis=1)

    # Latest team state (strictly from the most recent completed game per team!)
    completed_ids = set(schedules[schedules["home_score"].notna()]["game_id"])
    latest_team_state = (
        team_feats[team_feats["game_id"].isin(completed_ids)]
        .sort_values(["season", "week"])
        .groupby("team", as_index=False)
        .last()
    )

    completed_df = df[df["points_scored"].notna()].copy()
    completed_df = completed_df[completed_df["team_points_for_ewm16"].notna()].reset_index(drop=True)

    return completed_df, latest_team_state, latest_players
