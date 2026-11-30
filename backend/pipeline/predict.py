"""Interactive Matchup v2.1 predictor:
- Depth-chart backup QB rating lookup when a starting QB is toggled Out
- Side-by-side Team Stats Comparison (SOS EPA, Red Zone, 3rd Down, Pace, Success, Explosive)
- 5,000-trial Monte Carlo score distribution & most likely realistic NFL final scores
- Outdoor-appropriate weather & "Why This Score?" point-driver breakdowns
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd

from .features import INJURY_MISS_PROB
from .stadiums import NFL_STADIUMS

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

GROUP_LABELS: dict[str, str] = {
    "offense_defense": "Offense vs Defense",
    "quarterback": "Quarterback",
    "player_availability": "Player Availability",
    "home_field": "Home Field",
    "weather": "Outdoor Weather",
    "rest_context": "Rest & Context",
}

# Realistic NFL single-team score values (for snapping Monte Carlo draws to football scores)
NFL_SCORES = np.array([0, 3, 6, 7, 9, 10, 12, 13, 14, 16, 17, 19, 20, 21, 23, 24, 26, 27, 28, 30, 31, 33, 34, 35, 37, 38, 40, 41, 42, 44, 45, 48, 49, 51, 52])


def _snap_to_nfl_scores(raw: np.ndarray) -> np.ndarray:
    """Snap continuous simulated scores to nearest realistic NFL football scores."""
    clipped = np.clip(raw, 0, 52)
    idx = np.abs(clipped[:, None] - NFL_SCORES[None, :]).argmin(axis=1)
    return NFL_SCORES[idx]


class MatchupPredictor:
    """Predicts NFL game scores with real backup QB ratings, team stats, and Monte Carlo simulation."""

    def __init__(self) -> None:
        self.bundle = joblib.load(MODELS_DIR / "matchup_model.joblib")
        self.team_state = pd.read_parquet(DATA_DIR / "latest_team_state.parquet").set_index("team")
        self.players = pd.read_parquet(DATA_DIR / "latest_players.parquet")
        qb_path = DATA_DIR / "qb_depth.parquet"
        self.qb_depth = pd.read_parquet(qb_path) if qb_path.exists() else pd.DataFrame()
        self.features: list[str] = self.bundle["features"]
        self.feature_groups: dict[str, list[str]] = self.bundle["feature_groups"]
        self.score_std: float = float(self.bundle.get("score_std", 9.0))

    def get_team_roster(self, team: str, top_n: int = 28) -> list[dict]:
        team = team.upper()
        sub = self.players[self.players["team"] == team].copy()
        sub["total_impact"] = sub["off_impact"] + sub["def_impact"]
        sub = sub.sort_values("total_impact", ascending=False).head(top_n)

        roster = [
            {
                "player": str(row["player"]),
                "position": str(row["position"]),
                "side": "OFF" if float(row["off_impact"] or 0) >= float(row["def_impact"] or 0) else "DEF",
                "off_snap_pct": round(float(row["off_pct_ewm"] or 0.0) * 100, 0),
                "def_snap_pct": round(float(row["def_pct_ewm"] or 0.0) * 100, 0),
                "off_impact": round(float(row["off_impact"] or 0.0), 2),
                "def_impact": round(float(row["def_impact"] or 0.0), 2),
            }
            for _, row in sub.iterrows()
        ]

        # Ensure depth-chart QB1 & QB2 are always present in the roster list so UI matches BACKUP QB badge
        if not self.qb_depth.empty:
            existing_keys = {p["player"].lower().strip() for p in roster}
            team_qbs = self.qb_depth[self.qb_depth["team"] == team].sort_values("depth_rank").head(2)
            for _, qrow in team_qbs.iterrows():
                qkey = str(qrow["player_key"])
                if qkey not in existing_keys:
                    roster.insert(
                        1 if len(roster) > 0 else 0,
                        {
                            "player": str(qrow["qb_name"]),
                            "position": "QB",
                            "side": "OFF",
                            "off_snap_pct": 0.0,
                            "def_snap_pct": 0.0,
                            "off_impact": 0.5,
                            "def_impact": 0.0,
                        },
                    )
                    existing_keys.add(qkey)

        return roster[:top_n]

    def _resolve_active_qb(self, team: str, out_players: Iterable[str]) -> dict:
        """Pick the highest-ranked available QB from depth chart / stats and return their real rating."""
        team = team.upper()
        out_set = {p.lower().strip() for p in out_players}
        default_name = str(self.team_state.loc[team].get("qb_name", "Starter") or "Starter")
        default_rating = float(self.team_state.loc[team].get("qb_rating", 0.0) or 0.0)

        if not self.qb_depth.empty:
            sub = self.qb_depth[self.qb_depth["team"] == team].sort_values("depth_rank")
            if not sub.empty:
                qb1 = sub.iloc[0]
                for _, row in sub.iterrows():
                    if str(row["player_key"]) not in out_set:
                        is_backup = int(row["depth_rank"]) > 1
                        return {
                            "active_qb": str(row["qb_name"]),
                            "starter_qb": str(qb1["qb_name"]),
                            "active_rating": float(row["qb_rating"]),
                            "starter_rating": float(qb1["qb_rating"]),
                            "rating_delta": float(row["qb_rating"]) - float(qb1["qb_rating"]),
                            "is_backup": is_backup,
                            "career_games": int(row["career_games"]),
                        }
                # All listed QBs marked Out -> emergency replacement level
                return {
                    "active_qb": "Emergency Backup QB",
                    "starter_qb": str(qb1["qb_name"]),
                    "active_rating": -0.18,
                    "starter_rating": float(qb1["qb_rating"]),
                    "rating_delta": -0.18 - float(qb1["qb_rating"]),
                    "is_backup": True,
                    "career_games": 0,
                }

        # Fallback if qb_depth table wasn't built
        qb_is_out = default_name.lower().strip() in out_set
        active_r = min(default_rating - 0.14, -0.09) if qb_is_out else default_rating
        return {
            "active_qb": "Backup QB" if qb_is_out else default_name,
            "starter_qb": default_name,
            "active_rating": active_r,
            "starter_rating": default_rating,
            "rating_delta": active_r - default_rating,
            "is_backup": qb_is_out,
            "career_games": 0,
        }

    def _compute_override_availability(
        self,
        team: str,
        out_players: Iterable[str] = (),
        questionable_players: Iterable[str] = (),
    ) -> dict[str, float]:
        sub = self.players[self.players["team"] == team.upper()].copy()
        out_set = {p.lower().strip() for p in out_players}
        q_set = {p.lower().strip() for p in questionable_players}

        off_miss = 0.0
        def_miss = 0.0
        ol_miss = 0.0
        sec_miss = 0.0
        starters_off = 0.0
        starters_def = 0.0
        qb_out = 0.0

        for _, row in sub.iterrows():
            pkey = str(row["player_key"])
            if pkey in out_set:
                prob = INJURY_MISS_PROB["Out"]
            elif pkey in q_set:
                prob = INJURY_MISS_PROB["Questionable"]
            else:
                continue

            off_miss += float(row["off_impact"] or 0.0) * prob
            def_miss += float(row["def_impact"] or 0.0) * prob
            ol_miss += float(row.get("ol_value", 0.0) or 0.0) * prob
            sec_miss += float(row.get("sec_value", 0.0) or 0.0) * prob
            if float(row["off_pct_ewm"] or 0.0) >= 0.5 and prob >= 0.75:
                starters_off += 1.0
            if float(row["def_pct_ewm"] or 0.0) >= 0.5 and prob >= 0.75:
                starters_def += 1.0
            if str(row["position"]) == "QB" and prob >= 0.75:
                qb_out = 1.0

        prev_off = float(self.team_state.loc[team].get("off_missing_value", 0.0) or 0.0)
        prev_def = float(self.team_state.loc[team].get("def_missing_value", 0.0) or 0.0)

        return {
            "off_missing_value": round(off_miss, 3),
            "def_missing_value": round(def_miss, 3),
            "ol_missing_value": round(ol_miss, 3),
            "sec_missing_value": round(sec_miss, 3),
            "missing_starters_off": starters_off,
            "missing_starters_def": starters_def,
            "qb_injury_flag": qb_out,
            "returning_off_value": round(max(0.0, prev_off - off_miss), 3),
            "returning_def_value": round(max(0.0, prev_def - def_miss), 3),
        }

    def _build_side_row(
        self,
        team: str,
        opp: str,
        is_home: bool,
        team_avail_override: dict[str, float],
        opp_avail_override: dict[str, float],
        team_qb_info: dict,
        opp_qb_info: dict,
        is_dome: bool,
        temp: float,
        wind: float,
        div_game: bool = False,
        rest_diff: float = 0.0,
    ) -> pd.DataFrame:
        t = self.team_state.loc[team].to_dict()
        o = self.team_state.loc[opp].to_dict()

        t.update(team_avail_override)
        o.update(opp_avail_override)

        # Use real active QB rating from depth-chart lookup (reflects actual backup QB quality!)
        t["qb_rating"] = team_qb_info["active_rating"]
        t["qb_rating_delta"] = team_qb_info["rating_delta"]
        o["qb_rating"] = opp_qb_info["active_rating"]

        is_outdoor = 0.0 if is_dome else 1.0
        temp_clean = 70.0 if is_dome else float(temp)
        wind_clean = 0.0 if is_dome else float(wind)

        row: dict[str, float] = {
            "is_home": 1.0 if is_home else 0.0,
            "div_game": 1.0 if div_game else 0.0,
            "rest_diff": float(rest_diff),
            "is_dome": 1.0 if is_dome else 0.0,
            "is_outdoor": is_outdoor,
            "temp_clean": temp_clean,
            "wind_clean": wind_clean,
            "outdoor_freezing": is_outdoor * float(temp_clean <= 32.0),
            "outdoor_high_wind": is_outdoor * max(0.0, wind_clean - 12.0),
            "is_playoff": 0.0,
        }

        for k, v in t.items():
            if isinstance(v, (int, float, np.number)) and not pd.isna(v):
                row[f"team_{k}"] = float(v)
        for k, v in o.items():
            if isinstance(v, (int, float, np.number)) and not pd.isna(v):
                row[f"opp_{k}"] = float(v)

        pass_rate = row.get("team_pass_rate_ewm16", 0.57)
        row["outdoor_wind_pass_penalty"] = is_outdoor * wind_clean * pass_rate
        row["matchup_epa_edge_ewm6"] = row.get("team_off_epa_per_play_ewm6", 0.0) + row.get("opp_def_epa_allowed_ewm6", 0.0)
        row["matchup_epa_edge_ewm16"] = row.get("team_off_epa_per_play_ewm16", 0.0) + row.get("opp_def_epa_allowed_ewm16", 0.0)
        row["matchup_sos_epa_edge_ewm16"] = row.get("team_sos_off_epa_ewm16", 0.0) + row.get("opp_sos_def_epa_allowed_ewm16", 0.0)
        row["matchup_neutral_epa_edge"] = row.get("team_neutral_off_epa_ewm16", 0.0) + row.get("opp_neutral_def_epa_allowed_ewm16", 0.0)
        row["matchup_pass_edge_ewm6"] = row.get("team_pass_epa_per_att_ewm6", 0.0) + row.get("opp_def_pass_epa_allowed_ewm6", 0.0)
        row["matchup_rush_edge_ewm6"] = row.get("team_rush_epa_per_car_ewm6", 0.0) + row.get("opp_def_rush_epa_allowed_ewm6", 0.0)
        row["matchup_rz_edge"] = row.get("team_off_rz_td_rate_ewm16", 0.55) + row.get("opp_def_rz_td_allowed_ewm16", 0.55)
        row["expected_pace_ewm6"] = (row.get("team_total_plays_ewm6", 62.0) + row.get("opp_total_plays_ewm6", 62.0)) / 2.0
        row["pts_matchup_ewm6"] = (row.get("team_points_for_ewm6", 22.0) + row.get("opp_points_against_ewm6", 22.0)) / 2.0
        row["pts_matchup_ewm16"] = (row.get("team_points_for_ewm16", 22.0) + row.get("opp_points_against_ewm16", 22.0)) / 2.0
        row["net_availability_edge"] = row.get("opp_def_missing_value", 0.0) - row.get("team_off_missing_value", 0.0)
        row["ol_inj_vs_pass_rush"] = row.get("team_ol_missing_value", 0.0) * row.get("opp_sack_rate_def_ewm16", 2.3)
        row["sec_inj_vs_pass_off"] = row.get("opp_sec_missing_value", 0.0) * row.get("team_pass_epa_per_att_ewm16", 0.0)

        return pd.DataFrame([{f: row.get(f, np.nan) for f in self.features}])

    def _explain_side(self, X: pd.DataFrame, is_dome: bool) -> list[dict]:
        ridge_pipe = self.bundle["ridge"]
        X_imp = ridge_pipe.named_steps["imputer"].transform(X)
        X_std = ridge_pipe.named_steps["scaler"].transform(X_imp)[0]
        coefs = ridge_pipe.named_steps["model"].coef_
        contribs = dict(zip(self.features, X_std * coefs))

        drivers = []
        for group_key, cols in self.feature_groups.items():
            pts = sum(float(contribs.get(c, 0.0)) for c in cols)
            if group_key == "weather" and is_dome:
                pts = 0.0
            drivers.append(
                {
                    "key": group_key,
                    "label": GROUP_LABELS.get(group_key, group_key),
                    "points": round(pts, 2),
                }
            )
        return drivers

    def _build_team_comparison(
        self, home_team: str, away_team: str, home_qb: dict, away_qb: dict
    ) -> list[dict]:
        """Build side-by-side team stat comparison rows for the UI."""
        h = self.team_state.loc[home_team]
        a = self.team_state.loc[away_team]

        def _val(s: pd.Series, col: str, scale: float = 1.0, digits: int = 1, default: float = 0.0) -> float:
            v = s.get(col, default)
            if pd.isna(v):
                v = default
            return round(float(v) * scale, digits)

        return [
            {
                "key": "ppg",
                "label": "Points / Game (Recent)",
                "away": _val(a, "points_for_ewm6", 1.0, 1, 22.0),
                "home": _val(h, "points_for_ewm6", 1.0, 1, 22.0),
                "higher_better": True,
                "unit": "pts",
            },
            {
                "key": "papg",
                "label": "Points Allowed / Game",
                "away": _val(a, "points_against_ewm6", 1.0, 1, 22.0),
                "home": _val(h, "points_against_ewm6", 1.0, 1, 22.0),
                "higher_better": False,
                "unit": "pts",
            },
            {
                "key": "sos_off_epa",
                "label": "SOS-Adjusted Off EPA/Play",
                "away": _val(a, "sos_off_epa_ewm16", 1.0, 3, 0.0),
                "home": _val(h, "sos_off_epa_ewm16", 1.0, 3, 0.0),
                "higher_better": True,
                "unit": "",
            },
            {
                "key": "sos_def_epa",
                "label": "SOS-Adjusted Def EPA Allowed",
                "away": _val(a, "sos_def_epa_allowed_ewm16", 1.0, 3, 0.0),
                "home": _val(h, "sos_def_epa_allowed_ewm16", 1.0, 3, 0.0),
                "higher_better": False,
                "unit": "",
            },
            {
                "key": "qb_rating",
                "label": "Active QB EPA/Play",
                "away": round(float(away_qb["active_rating"]), 3),
                "home": round(float(home_qb["active_rating"]), 3),
                "higher_better": True,
                "unit": "",
            },
            {
                "key": "rz_td",
                "label": "Red-Zone TD %",
                "away": _val(a, "off_rz_td_rate_ewm16", 100.0, 1, 0.55),
                "home": _val(h, "off_rz_td_rate_ewm16", 100.0, 1, 0.55),
                "higher_better": True,
                "unit": "%",
            },
            {
                "key": "third_down",
                "label": "3rd-Down Conversion %",
                "away": _val(a, "off_third_down_rate_ewm16", 100.0, 1, 0.40),
                "home": _val(h, "off_third_down_rate_ewm16", 100.0, 1, 0.40),
                "higher_better": True,
                "unit": "%",
            },
            {
                "key": "success_rate",
                "label": "Offensive Success Rate",
                "away": _val(a, "off_success_rate_ewm16", 100.0, 1, 0.44),
                "home": _val(h, "off_success_rate_ewm16", 100.0, 1, 0.44),
                "higher_better": True,
                "unit": "%",
            },
            {
                "key": "explosive",
                "label": "Explosive Play Rate (20+ yd)",
                "away": _val(a, "off_explosive_rate_ewm16", 100.0, 1, 0.08),
                "home": _val(h, "off_explosive_rate_ewm16", 100.0, 1, 0.08),
                "higher_better": True,
                "unit": "%",
            },
            {
                "key": "pace",
                "label": "Offensive Pace (Plays/Gm)",
                "away": _val(a, "total_plays_ewm6", 1.0, 1, 62.0),
                "home": _val(h, "total_plays_ewm6", 1.0, 1, 62.0),
                "higher_better": True,
                "unit": "",
            },
        ]

    def _run_monte_carlo(
        self, home_mean: float, away_mean: float, home_team: str, away_team: str, n_sims: int = 5000
    ) -> dict:
        """Simulate 5,000 correlated NFL games to estimate margin distribution & top exact scores."""
        rng = np.random.default_rng(42)
        # Empirical NFL team score residual std ~9.0, slight positive correlation (0.12) due to pace/weather
        cov = np.array(
            [
                [self.score_std**2, 0.12 * (self.score_std**2)],
                [0.12 * (self.score_std**2), self.score_std**2],
            ]
        )
        draws = rng.multivariate_normal([home_mean, away_mean], cov, size=n_sims)
        h_sim = _snap_to_nfl_scores(draws[:, 0])
        a_sim = _snap_to_nfl_scores(draws[:, 1])
        margins = h_sim - a_sim  # positive = home wins

        buckets = [
            {"label": f"{away_team} 14+", "side": "away", "prob": round(float((margins <= -14).mean() * 100), 1)},
            {"label": f"{away_team} 7–13", "side": "away", "prob": round(float(((margins > -14) & (margins <= -7)).mean() * 100), 1)},
            {"label": f"{away_team} 1–6", "side": "away", "prob": round(float(((margins > -7) & (margins < 0)).mean() * 100), 1)},
            {"label": f"{home_team} 1–6", "side": "home", "prob": round(float(((margins > 0) & (margins < 7)).mean() * 100), 1)},
            {"label": f"{home_team} 7–13", "side": "home", "prob": round(float(((margins >= 7) & (margins < 14)).mean() * 100), 1)},
            {"label": f"{home_team} 14+", "side": "home", "prob": round(float((margins >= 14).mean() * 100), 1)},
        ]

        # Top 5 most likely non-tie realistic final scores
        pairs = [(int(a), int(h)) for a, h in zip(a_sim, h_sim) if a != h]
        top_counts = Counter(pairs).most_common(5)
        top_scores = [
            {
                "away_score": a,
                "home_score": h,
                "label": f"{away_team} {a} – {home_team} {h}",
                "prob": round(cnt / n_sims * 100, 1),
            }
            for (a, h), cnt in top_counts
        ]

        return {
            "simulations": n_sims,
            "margin_buckets": buckets,
            "close_game_prob": round(float((np.abs(margins) <= 7).mean() * 100), 1),
            "blowout_prob": round(float((np.abs(margins) >= 14).mean() * 100), 1),
            "top_scores": top_scores,
        }

    def _predict_points(self, X: pd.DataFrame) -> float:
        w = self.bundle["blend_weights"]
        p_ridge = float(self.bundle["ridge"].predict(X)[0])
        p_lgbm = float(self.bundle["lightgbm"].predict(X)[0])
        return max(3.0, w["ridge"] * p_ridge + w["lightgbm"] * p_lgbm)

    def predict_game(
        self,
        home_team: str,
        away_team: str,
        home_out: Iterable[str] = (),
        away_out: Iterable[str] = (),
        home_questionable: Iterable[str] = (),
        away_questionable: Iterable[str] = (),
        is_dome: bool | None = None,
        temp: float = 60.0,
        wind: float = 7.0,
        div_game: bool = False,
        rest_diff: float = 0.0,
    ) -> dict:
        home_team = home_team.upper()
        away_team = away_team.upper()

        if is_dome is None:
            is_dome = bool(NFL_STADIUMS.get(home_team, {}).get("is_dome", False))

        home_avail = self._compute_override_availability(home_team, home_out, home_questionable)
        away_avail = self._compute_override_availability(away_team, away_out, away_questionable)

        home_qb = self._resolve_active_qb(home_team, home_out)
        away_qb = self._resolve_active_qb(away_team, away_out)

        X_home = self._build_side_row(
            home_team, away_team, True, home_avail, away_avail, home_qb, away_qb, is_dome, temp, wind, div_game, rest_diff
        )
        X_away = self._build_side_row(
            away_team, home_team, False, away_avail, home_avail, away_qb, home_qb, is_dome, temp, wind, div_game, -rest_diff
        )

        home_pts = self._predict_points(X_home)
        away_pts = self._predict_points(X_away)
        margin = home_pts - away_pts

        iqr_half = 0.674 * self.score_std
        home_range = [max(0, round(home_pts - iqr_half)), round(home_pts + iqr_half)]
        away_range = [max(0, round(away_pts - iqr_half)), round(away_pts + iqr_half)]

        home_win_prob = float(1.0 / (1.0 + np.exp(-margin / 5.5)))

        return {
            "matchup": f"{away_team} @ {home_team}",
            "home_team": home_team,
            "away_team": away_team,
            "predicted_home_score": round(home_pts, 1),
            "predicted_away_score": round(away_pts, 1),
            "home_score_range": home_range,
            "away_score_range": away_range,
            "predicted_spread_home": round(-margin, 1),
            "predicted_total": round(home_pts + away_pts, 1),
            "home_win_probability": round(home_win_prob * 100, 1),
            "away_win_probability": round((1.0 - home_win_prob) * 100, 1),
            "qb_matchup": {
                "home": home_qb,
                "away": away_qb,
            },
            "team_comparison": self._build_team_comparison(home_team, away_team, home_qb, away_qb),
            "monte_carlo": self._run_monte_carlo(home_pts, away_pts, home_team, away_team),
            "weather": {
                "is_dome": is_dome,
                "weather_applies": not is_dome,
                "temp_f": 70.0 if is_dome else round(float(temp), 1),
                "wind_mph": 0.0 if is_dome else round(float(wind), 1),
            },
            "drivers": {
                "home": self._explain_side(X_home, is_dome),
                "away": self._explain_side(X_away, is_dome),
            },
            "availability_impact": {
                home_team: home_avail,
                away_team: away_avail,
            },
        }
