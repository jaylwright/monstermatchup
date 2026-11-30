"""Train, compare, ablate, and backtest Matchup v2 NFL score prediction models.

Generates strictly out-of-sample predictions for 2024, 2025, and 2026 completed games
to power the Past Games Time Machine without any data leakage.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import build_modeling_dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

FEATURE_GROUPS: dict[str, list[str]] = {
    "home_field": ["is_home"],
    "rest_context": ["div_game", "rest_diff", "is_playoff", "team_season_games_played"],
    "weather": [
        "is_dome",
        "is_outdoor",
        "temp_clean",
        "wind_clean",
        "outdoor_freezing",
        "outdoor_high_wind",
        "outdoor_wind_pass_penalty",
    ],
    "offense_defense": [
        "team_points_for_ewm6",
        "team_points_for_ewm16",
        "team_off_epa_per_play_ewm6",
        "team_off_epa_per_play_ewm16",
        "team_sos_off_epa_ewm6",
        "team_sos_off_epa_ewm16",
        "team_neutral_off_epa_ewm16",
        "team_off_success_rate_ewm16",
        "team_off_explosive_rate_ewm16",
        "team_off_third_down_rate_ewm16",
        "team_off_rz_td_rate_ewm16",
        "team_pass_epa_per_att_ewm6",
        "team_pass_epa_per_att_ewm16",
        "team_rush_epa_per_car_ewm6",
        "team_rush_epa_per_car_ewm16",
        "team_passing_cpoe_ewm6",
        "team_passing_cpoe_ewm16",
        "team_yards_per_play_ewm16",
        "team_total_plays_ewm6",
        "team_turnovers_ewm6",
        "team_sacks_suffered_ewm6",
        "opp_points_against_ewm6",
        "opp_points_against_ewm16",
        "opp_def_epa_allowed_ewm6",
        "opp_def_epa_allowed_ewm16",
        "opp_sos_def_epa_allowed_ewm6",
        "opp_sos_def_epa_allowed_ewm16",
        "opp_neutral_def_epa_allowed_ewm16",
        "opp_def_success_allowed_ewm16",
        "opp_def_explosive_allowed_ewm16",
        "opp_def_third_down_allowed_ewm16",
        "opp_def_rz_td_allowed_ewm16",
        "opp_def_pass_epa_allowed_ewm16",
        "opp_def_rush_epa_allowed_ewm16",
        "opp_def_ypp_allowed_ewm16",
        "opp_takeaways_ewm6",
        "opp_sack_rate_def_ewm16",
        "matchup_epa_edge_ewm6",
        "matchup_epa_edge_ewm16",
        "matchup_sos_epa_edge_ewm16",
        "matchup_neutral_epa_edge",
        "matchup_pass_edge_ewm6",
        "matchup_rush_edge_ewm6",
        "matchup_rz_edge",
        "expected_pace_ewm6",
        "pts_matchup_ewm6",
        "pts_matchup_ewm16",
    ],
    "quarterback": [
        "team_qb_rating",
        "team_qb_rating_delta",
        "team_qb_starts_prior",
        "opp_qb_rating",
    ],
    "player_availability": [
        "team_off_missing_value",
        "team_missing_starters_off",
        "team_qb_injury_flag",
        "team_returning_off_value",
        "opp_def_missing_value",
        "opp_missing_starters_def",
        "opp_returning_def_value",
        "net_availability_edge",
        "ol_inj_vs_pass_rush",
        "sec_inj_vs_pass_off",
    ],
}

TEAM_AND_CONTEXT_FEATURES = (
    FEATURE_GROUPS["home_field"]
    + FEATURE_GROUPS["rest_context"]
    + FEATURE_GROUPS["weather"]
    + FEATURE_GROUPS["offense_defense"]
)
PLAYER_AVAILABILITY_FEATURES = FEATURE_GROUPS["quarterback"] + FEATURE_GROUPS["player_availability"]
ALL_FEATURES = TEAM_AND_CONTEXT_FEATURES + PLAYER_AVAILABILITY_FEATURES


def _evaluate_game_level(df_split: pd.DataFrame, preds: np.ndarray) -> dict:
    eval_df = df_split[
        ["game_id", "is_home", "points_scored", "opp_points_scored", "vegas_implied_pts"]
    ].copy()
    eval_df["pred_pts"] = preds

    team_mae = float(mean_absolute_error(eval_df["points_scored"], eval_df["pred_pts"]))
    team_rmse = float(root_mean_squared_error(eval_df["points_scored"], eval_df["pred_pts"]))

    games = (
        eval_df.sort_values("is_home", ascending=False)
        .groupby("game_id")
        .agg(
            home_actual=("points_scored", "first"),
            away_actual=("points_scored", "last"),
            home_pred=("pred_pts", "first"),
            away_pred=("pred_pts", "last"),
            n_rows=("points_scored", "count"),
        )
    )
    games = games[games["n_rows"] == 2]

    actual_margin = games["home_actual"] - games["away_actual"]
    pred_margin = games["home_pred"] - games["away_pred"]
    actual_total = games["home_actual"] + games["away_actual"]
    pred_total = games["home_pred"] + games["away_pred"]

    non_ties = actual_margin != 0
    winner_acc = float(((pred_margin[non_ties] > 0) == (actual_margin[non_ties] > 0)).mean())
    margin_mae = float(mean_absolute_error(actual_margin, pred_margin))
    total_mae = float(mean_absolute_error(actual_total, pred_total))

    return {
        "games": int(len(games)),
        "team_score_mae": round(team_mae, 3),
        "team_score_rmse": round(team_rmse, 3),
        "spread_margin_mae": round(margin_mae, 3),
        "total_points_mae": round(total_mae, 3),
        "winner_accuracy": round(winner_acc * 100, 2),
    }


def _build_ridge(alpha: float = 120.0) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def _build_lgbm() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                LGBMRegressor(
                    n_estimators=220,
                    learning_rate=0.025,
                    num_leaves=15,
                    min_child_samples=40,
                    subsample=0.8,
                    colsample_bytree=0.75,
                    reg_alpha=1.5,
                    reg_lambda=8.0,
                    random_state=42,
                    verbose=-1,
                ),
            ),
        ]
    )


def _build_hgb() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=200,
                    learning_rate=0.025,
                    max_depth=4,
                    min_samples_leaf=35,
                    l2_regularization=8.0,
                    random_state=42,
                ),
            ),
        ]
    )


def _pair_historical_predictions(df_split: pd.DataFrame, preds: np.ndarray) -> pd.DataFrame:
    """Convert team-perspective out-of-sample predictions into game-level Time Machine rows."""
    tmp = df_split[
        [
            "game_id", "season", "week", "game_type", "gameday", "is_home",
            "team", "opponent", "points_scored", "vegas_implied_pts",
            "is_dome", "temp_clean", "wind_clean",
            "team_off_missing_value", "team_def_missing_value",
            "team_qb_injury_flag", "team_qb_name",
        ]
    ].copy()
    tmp["pred_pts"] = preds

    rows = []
    for gid, g in tmp.groupby("game_id"):
        if len(g) != 2:
            continue
        g = g.sort_values("is_home", ascending=False)
        h, a = g.iloc[0], g.iloc[1]
        pred_margin = float(h["pred_pts"] - a["pred_pts"])
        act_margin = float(h["points_scored"] - a["points_scored"])
        rows.append(
            {
                "game_id": gid,
                "season": int(h["season"]),
                "week": int(h["week"]),
                "game_type": str(h["game_type"]),
                "gameday": str(h["gameday"]),
                "home_team": str(h["team"]),
                "away_team": str(a["team"]),
                "home_qb": str(h["team_qb_name"]) if pd.notna(h["team_qb_name"]) else "",
                "away_qb": str(a["team_qb_name"]) if pd.notna(a["team_qb_name"]) else "",
                "pred_home": round(float(h["pred_pts"]), 1),
                "pred_away": round(float(a["pred_pts"]), 1),
                "actual_home": int(h["points_scored"]),
                "actual_away": int(a["points_scored"]),
                "vegas_home": round(float(h["vegas_implied_pts"]), 1) if pd.notna(h["vegas_implied_pts"]) else np.nan,
                "vegas_away": round(float(a["vegas_implied_pts"]), 1) if pd.notna(a["vegas_implied_pts"]) else np.nan,
                "is_dome": bool(h["is_dome"] == 1.0),
                "temp_f": round(float(h["temp_clean"]), 1),
                "wind_mph": round(float(h["wind_clean"]), 1),
                "home_off_missing": round(float(h["team_off_missing_value"]), 2),
                "away_off_missing": round(float(a["team_off_missing_value"]), 2),
                "picked_winner": bool(pred_margin * act_margin > 0) if act_margin != 0 else None,
                "margin_error": round(abs(pred_margin - act_margin), 1),
            }
        )
    return pd.DataFrame(rows)


def train_and_evaluate() -> dict:
    df, latest_team_state, latest_players = build_modeling_dataset(
        seasons=(2020, 2021, 2022, 2023, 2024, 2025, 2026)
    )

    train_df = df[df["season"].isin([2020, 2021, 2022, 2023])].copy()
    val_df = df[df["season"] == 2024].copy()
    test_2025 = df[df["season"] == 2025].copy()
    test_2026 = df[df["season"] == 2026].copy()

    logger.info(
        "Chronological splits: train=%d (2020-23), val=%d (2024), test_2025=%d, test_2026=%d",
        len(train_df), len(val_df), len(test_2025), len(test_2026),
    )

    y_train = train_df["points_scored"].values

    # Tune Ridge alpha on 2024 validation set
    best_alpha = 120.0
    best_alpha_mae = 999.0
    for alpha in [30.0, 60.0, 120.0, 250.0, 400.0]:
        r = _build_ridge(alpha).fit(train_df[ALL_FEATURES], y_train)
        mae = float(mean_absolute_error(val_df["points_scored"], r.predict(val_df[ALL_FEATURES])))
        if mae < best_alpha_mae:
            best_alpha_mae = mae
            best_alpha = alpha
    logger.info("Best Ridge alpha on 2024 validation: %.1f (MAE=%.3f)", best_alpha, best_alpha_mae)

    ridge_24 = _build_ridge(best_alpha).fit(train_df[ALL_FEATURES], y_train)
    lgbm_24 = _build_lgbm().fit(train_df[ALL_FEATURES], y_train)
    hgb_24 = _build_hgb().fit(train_df[ALL_FEATURES], y_train)

    p_ridge_24 = ridge_24.predict(val_df[ALL_FEATURES])
    p_lgbm_24 = lgbm_24.predict(val_df[ALL_FEATURES])
    p_hgb_24 = hgb_24.predict(val_df[ALL_FEATURES])
    p_blend_24 = 0.75 * p_ridge_24 + 0.25 * p_lgbm_24

    results: dict = {
        "version": "v2",
        "best_ridge_alpha": best_alpha,
        "splits": {
            "train_seasons": [2020, 2021, 2022, 2023],
            "val_season": 2024,
            "test_2025_rows": int(len(test_2025)),
            "test_2026_rows": int(len(test_2026)),
        },
        "validation_2024": {
            "naive_mean": _evaluate_game_level(val_df, np.full(len(val_df), float(y_train.mean()))),
            "vegas_benchmark": _evaluate_game_level(
                val_df, val_df["vegas_implied_pts"].fillna(float(y_train.mean())).values
            ),
            "ridge": _evaluate_game_level(val_df, p_ridge_24),
            "hist_gb": _evaluate_game_level(val_df, p_hgb_24),
            "lightgbm": _evaluate_game_level(val_df, p_lgbm_24),
            "blend_ridge_lgbm": _evaluate_game_level(val_df, p_blend_24),
        },
        "ablation_2024": {},
        "test_backtest_2025": {},
        "test_backtest_2026_ytd": {},
    }

    # Ablation: without player features vs with player features on 2024
    ridge_no_pl = _build_ridge(best_alpha).fit(train_df[TEAM_AND_CONTEXT_FEATURES], y_train)
    results["ablation_2024"]["ridge_without_players"] = _evaluate_game_level(
        val_df, ridge_no_pl.predict(val_df[TEAM_AND_CONTEXT_FEATURES])
    )
    results["ablation_2024"]["ridge_with_players"] = results["validation_2024"]["ridge"]

    # Out-of-sample 2025 holdout (trained on 2020-2024)
    tv_24 = df[df["season"] <= 2024]
    ridge_25 = _build_ridge(best_alpha).fit(tv_24[ALL_FEATURES], tv_24["points_scored"].values)
    lgbm_25 = _build_lgbm().fit(tv_24[ALL_FEATURES], tv_24["points_scored"].values)
    p_25 = 0.75 * ridge_25.predict(test_2025[ALL_FEATURES]) + 0.25 * lgbm_25.predict(test_2025[ALL_FEATURES])
    p_25_ridge = ridge_25.predict(test_2025[ALL_FEATURES])

    results["test_backtest_2025"]["ridge"] = _evaluate_game_level(test_2025, p_25_ridge)
    results["test_backtest_2025"]["blend_ridge_lgbm"] = _evaluate_game_level(test_2025, p_25)
    results["test_backtest_2025"]["vegas_benchmark"] = _evaluate_game_level(
        test_2025, test_2025["vegas_implied_pts"].fillna(float(tv_24["points_scored"].mean())).values
    )

    # Out-of-sample 2026 YTD (trained on 2020-2025)
    hist_frames = [
        _pair_historical_predictions(val_df, p_ridge_24),
        _pair_historical_predictions(test_2025, p_25_ridge),
    ]
    if not test_2026.empty:
        tv_25 = df[df["season"] <= 2025]
        ridge_26 = _build_ridge(best_alpha).fit(tv_25[ALL_FEATURES], tv_25["points_scored"].values)
        lgbm_26 = _build_lgbm().fit(tv_25[ALL_FEATURES], tv_25["points_scored"].values)
        p_26_ridge = ridge_26.predict(test_2026[ALL_FEATURES])
        p_26_blend = 0.75 * p_26_ridge + 0.25 * lgbm_26.predict(test_2026[ALL_FEATURES])
        results["test_backtest_2026_ytd"]["ridge"] = _evaluate_game_level(test_2026, p_26_ridge)
        results["test_backtest_2026_ytd"]["blend_ridge_lgbm"] = _evaluate_game_level(test_2026, p_26_blend)
        results["test_backtest_2026_ytd"]["vegas_benchmark"] = _evaluate_game_level(
            test_2026, test_2026["vegas_implied_pts"].fillna(float(tv_25["points_scored"].mean())).values
        )
        hist_frames.append(_pair_historical_predictions(test_2026, p_26_ridge))

    hist_df = pd.concat(hist_frames, ignore_index=True).sort_values(
        ["season", "week", "gameday"], ascending=[False, False, False]
    )
    hist_df.to_parquet(DATA_DIR / "historical_predictions.parquet", index=False)

    # Compute out-of-sample residual std dev for calibrated score intervals & win prob
    oos_residuals = np.concatenate([
        val_df["points_scored"].values - p_ridge_24,
        test_2025["points_scored"].values - p_25_ridge,
    ])
    score_std = float(np.std(oos_residuals))

    # Final production models trained on ALL completed games (2020-2026 YTD)
    prod_ridge = _build_ridge(best_alpha).fit(df[ALL_FEATURES], df["points_scored"].values)
    prod_lgbm = _build_lgbm().fit(df[ALL_FEATURES], df["points_scored"].values)

    ridge_coefs = prod_ridge.named_steps["model"].coef_
    results["top_ridge_drivers"] = sorted(
        [{"feature": f, "coef": round(float(c), 4)} for f, c in zip(ALL_FEATURES, ridge_coefs)],
        key=lambda x: abs(x["coef"]),
        reverse=True,
    )[:18]

    bundle = {
        "version": "v2",
        "features": ALL_FEATURES,
        "feature_groups": FEATURE_GROUPS,
        "ridge": prod_ridge,
        "lightgbm": prod_lgbm,
        "blend_weights": {"ridge": 0.85, "lightgbm": 0.15},
        "score_std": score_std,
        "league_avg_points": float(df["points_scored"].mean()),
        "metrics": results,
    }
    joblib.dump(bundle, MODELS_DIR / "matchup_model.joblib")
    latest_team_state.to_parquet(DATA_DIR / "latest_team_state.parquet", index=False)
    latest_players.to_parquet(DATA_DIR / "latest_players.parquet", index=False)

    with open(MODELS_DIR / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.info("Saved Matchup v2 bundle, Time Machine (%d games), and evaluation report.", len(hist_df))
    print("\n=== 2024 VALIDATION (v2) ===")
    print(json.dumps(results["validation_2024"], indent=2))
    print("\n=== 2025 HOLDOUT BACKTEST (v2) ===")
    print(json.dumps(results["test_backtest_2025"], indent=2))
    print("\n=== 2026 YTD OUT-OF-SAMPLE (v2) ===")
    print(json.dumps(results["test_backtest_2026_ytd"], indent=2))
    return results


if __name__ == "__main__":
    train_and_evaluate()
