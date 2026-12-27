"""2026 NFL Playoff Standings, Re-Seeding Bracket Predictor & 1,000-Sim Super Bowl Odds Engine."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from .predict import MatchupPredictor
from .stadiums import NFL_STADIUMS, TEAM_NAMES

NFL_DIVISIONS: dict[str, tuple[str, str]] = {
    # AFC East
    "BUF": ("AFC", "East"), "MIA": ("AFC", "East"), "NE": ("AFC", "East"), "NYJ": ("AFC", "East"),
    # AFC North
    "BAL": ("AFC", "North"), "CIN": ("AFC", "North"), "CLE": ("AFC", "North"), "PIT": ("AFC", "North"),
    # AFC South
    "HOU": ("AFC", "South"), "IND": ("AFC", "South"), "JAX": ("AFC", "South"), "TEN": ("AFC", "South"),
    # AFC West
    "DEN": ("AFC", "West"), "KC": ("AFC", "West"), "LAC": ("AFC", "West"), "LV": ("AFC", "West"),
    # NFC East
    "DAL": ("NFC", "East"), "NYG": ("NFC", "East"), "PHI": ("NFC", "East"), "WAS": ("NFC", "East"),
    # NFC North
    "CHI": ("NFC", "North"), "DET": ("NFC", "North"), "GB": ("NFC", "North"), "MIN": ("NFC", "North"),
    # NFC South
    "ATL": ("NFC", "South"), "CAR": ("NFC", "South"), "NO": ("NFC", "South"), "TB": ("NFC", "South"),
    # NFC West
    "ARI": ("NFC", "West"), "LA": ("NFC", "West"), "SEA": ("NFC", "West"), "SF": ("NFC", "West"),
}


def compute_2026_standings(sched_df: pd.DataFrame) -> dict[str, Any]:
    """Compute live 2026 W-L-T standings and official 1-7 playoff seeds per conference."""
    stats: dict[str, dict[str, Any]] = {
        t: {
            "team": t,
            "name": TEAM_NAMES.get(t, t),
            "conf": conf,
            "div": div,
            "wins": 0,
            "losses": 0,
            "ties": 0,
            "pf": 0,
            "pa": 0,
        }
        for t, (conf, div) in NFL_DIVISIONS.items()
    }

    completed = sched_df[sched_df["home_score"].notna() & sched_df["away_score"].notna()]
    for _, r in completed.iterrows():
        h, a = str(r["home_team"]), str(r["away_team"])
        hs, as_ = int(r["home_score"]), int(r["away_score"])
        if h not in stats or a not in stats:
            continue
        stats[h]["pf"] += hs
        stats[h]["pa"] += as_
        stats[a]["pf"] += as_
        stats[a]["pa"] += hs
        if hs > as_:
            stats[h]["wins"] += 1
            stats[a]["losses"] += 1
        elif as_ > hs:
            stats[a]["wins"] += 1
            stats[h]["losses"] += 1
        else:
            stats[h]["ties"] += 1
            stats[a]["ties"] += 1

    for t, s in stats.items():
        gp = s["wins"] + s["losses"] + s["ties"]
        s["win_pct"] = round((s["wins"] + 0.5 * s["ties"]) / gp, 4) if gp > 0 else 0.0
        s["point_diff"] = s["pf"] - s["pa"]
        s["record"] = f"{s['wins']}-{s['losses']}" + (f"-{s['ties']}" if s["ties"] else "")

    def _seed_conf(conf: str) -> list[dict[str, Any]]:
        conf_teams = [s for s in stats.values() if s["conf"] == conf]
        # 4 division winners (seeds 1-4)
        div_winners = []
        div_winner_codes = set()
        for div in ("East", "North", "South", "West"):
            div_t = [s for s in conf_teams if s["div"] == div]
            div_t.sort(key=lambda x: (x["win_pct"], x["point_diff"], x["pf"]), reverse=True)
            if div_t:
                div_winners.append(div_t[0])
                div_winner_codes.add(div_t[0]["team"])
        div_winners.sort(key=lambda x: (x["win_pct"], x["point_diff"], x["pf"]), reverse=True)

        # 3 wild cards (seeds 5-7)
        wildcards = [s for s in conf_teams if s["team"] not in div_winner_codes]
        wildcards.sort(key=lambda x: (x["win_pct"], x["point_diff"], x["pf"]), reverse=True)

        seeded = []
        for idx, item in enumerate(div_winners + wildcards[:3], start=1):
            seeded.append({**item, "seed": idx, "is_div_winner": idx <= 4})
        return seeded

    return {
        "season": 2026,
        "games_completed": int(len(completed)),
        "afc_seeds": _seed_conf("AFC"),
        "nfc_seeds": _seed_conf("NFC"),
        "all_teams": stats,
    }


def _matchup_eval(
    predictor: MatchupPredictor,
    home: str,
    away: str,
    neutral: bool,
    home_field_boost: float,
    chaos_level: float,
    weather_mode: str,
    cache: dict[tuple, dict],
) -> dict[str, Any]:
    """Evaluate a single playoff matchup with user-adjustable variables."""
    key = (home, away, neutral, round(home_field_boost, 2), round(chaos_level, 2), weather_mode)
    if key in cache:
        return cache[key]

    stad = NFL_STADIUMS.get(home, {})
    is_dome = True if neutral else bool(stad.get("is_dome", False))
    if weather_mode == "clear" or is_dome:
        is_dome_eff = True
        temp, wind = 70.0, 0.0
        weather_tag = "Neutral Dome" if neutral else ("Indoor" if is_dome else "Clear (Override)")
    elif weather_mode == "winter":
        is_dome_eff = False
        temp, wind = 26.0, 16.0
        weather_tag = "26°F · 16 mph (Jan Winter)"
    else:
        is_dome_eff = False
        temp, wind = 42.0, 9.0
        weather_tag = "42°F · 9 mph (Jan Outdoor)"

    res = predictor.predict_game(
        home_team=home,
        away_team=away,
        is_dome=is_dome_eff,
        temp=temp,
        wind=wind,
    )

    h_pts = float(res["predicted_home_score"])
    a_pts = float(res["predicted_away_score"])

    # For neutral site Super Bowl, strip home-field advantage by averaging both orientations
    if neutral:
        rev = predictor.predict_game(home_team=away, away_team=home, is_dome=True, temp=70.0, wind=0.0)
        h_pts = (h_pts + float(rev["predicted_away_score"])) / 2.0
        a_pts = (a_pts + float(rev["predicted_home_score"])) / 2.0
    else:
        # Apply user's extra playoff home-field boost (split evenly +/-)
        h_pts += home_field_boost * 0.65
        a_pts -= home_field_boost * 0.35

    margin = h_pts - a_pts
    # Chaos level scales the logistic temperature (lower chaos = chalkier, higher chaos = more upsets)
    temp_scale = max(1.5, 5.5 * chaos_level)
    home_win_prob = float(1.0 / (1.0 + np.exp(-margin / temp_scale)))

    out = {
        "home": home,
        "away": away,
        "home_score": round(max(3.0, h_pts), 1),
        "away_score": round(max(3.0, a_pts), 1),
        "home_win_prob": round(home_win_prob * 100, 1),
        "away_win_prob": round((1.0 - home_win_prob) * 100, 1),
        "model_winner": home if h_pts >= a_pts else away,
        "weather_tag": weather_tag,
        "neutral": neutral,
    }
    cache[key] = out
    return out


def simulate_playoffs(
    predictor: MatchupPredictor,
    sched_df: pd.DataFrame,
    picks: dict[str, str] | None = None,
    home_field_boost: float = 0.0,
    chaos_level: float = 1.0,
    weather_mode: str = "normal",
    n_sims: int = 1000,
) -> dict[str, Any]:
    """Build deterministic interactive playoff bracket (with user picks) + 1,000-sim odds."""
    picks = picks or {}
    standings = compute_2026_standings(sched_df)
    afc_seeds = standings["afc_seeds"]
    nfc_seeds = standings["nfc_seeds"]
    seed_map = {s["team"]: s["seed"] for s in afc_seeds + nfc_seeds}
    rec_map = {s["team"]: s["record"] for s in afc_seeds + nfc_seeds}

    eval_cache: dict[tuple, dict] = {}

    def _play_game(game_key: str, home: str, away: str, neutral: bool = False) -> dict[str, Any]:
        ev = _matchup_eval(predictor, home, away, neutral, home_field_boost, chaos_level, weather_mode, eval_cache)
        locked = picks.get(game_key)
        winner = locked if locked in (home, away) else ev["model_winner"]
        return {
            "id": game_key,
            "home_team": home,
            "away_team": away,
            "home_seed": seed_map.get(home, 0),
            "away_seed": seed_map.get(away, 0),
            "home_record": rec_map.get(home, ""),
            "away_record": rec_map.get(away, ""),
            "home_score": ev["home_score"],
            "away_score": ev["away_score"],
            "home_win_prob": ev["home_win_prob"],
            "away_win_prob": ev["away_win_prob"],
            "winner": winner,
            "is_user_pick": locked in (home, away),
            "weather_tag": ev["weather_tag"],
            "neutral": neutral,
        }

    def _build_conf_bracket(conf: str, seeds: list[dict[str, Any]]) -> dict[str, Any]:
        by_s = {s["seed"]: s["team"] for s in seeds}
        # Wild Card: 2v7, 3v6, 4v5 (1 gets BYE)
        wc1 = _play_game(f"{conf}_WC_1", by_s[2], by_s[7])
        wc2 = _play_game(f"{conf}_WC_2", by_s[3], by_s[6])
        wc3 = _play_game(f"{conf}_WC_3", by_s[4], by_s[5])

        # Re-seed for Divisional: #1 hosts lowest remaining seed; other two play with higher seed hosting
        wc_winners = sorted([wc1["winner"], wc2["winner"], wc3["winner"]], key=lambda t: seed_map[t])
        div1 = _play_game(f"{conf}_DIV_1", by_s[1], wc_winners[-1])  # #1 vs lowest seed
        div2 = _play_game(f"{conf}_DIV_2", wc_winners[0], wc_winners[1])

        # Conference Championship: higher seed hosts
        conf_pair = sorted([div1["winner"], div2["winner"]], key=lambda t: seed_map[t])
        champ = _play_game(f"{conf}_CONF", conf_pair[0], conf_pair[1])

        return {
            "bye_team": {"team": by_s[1], "seed": 1, "record": rec_map.get(by_s[1], "")},
            "wild_card": [wc1, wc2, wc3],
            "divisional": [div1, div2],
            "conference": champ,
        }

    afc_bracket = _build_conf_bracket("AFC", afc_seeds)
    nfc_bracket = _build_conf_bracket("NFC", nfc_seeds)
    super_bowl = _play_game(
        "SUPER_BOWL",
        afc_bracket["conference"]["winner"],
        nfc_bracket["conference"]["winner"],
        neutral=True,
    )

    # 1,000-trial Monte Carlo playoff simulation (respecting user's locked picks & variables!)
    rng = np.random.default_rng(2026)
    div_cnt: Counter[str] = Counter()
    conf_cnt: Counter[str] = Counter()
    sb_cnt: Counter[str] = Counter()
    win_cnt: Counter[str] = Counter()

    def _sim_game(game_key: str, home: str, away: str, neutral: bool = False) -> str:
        locked = picks.get(game_key)
        if locked in (home, away):
            return locked
        ev = _matchup_eval(predictor, home, away, neutral, home_field_boost, chaos_level, weather_mode, eval_cache)
        return home if rng.random() < (ev["home_win_prob"] / 100.0) else away

    afc_by_s = {s["seed"]: s["team"] for s in afc_seeds}
    nfc_by_s = {s["seed"]: s["team"] for s in nfc_seeds}

    for _ in range(n_sims):
        # AFC
        div_cnt[afc_by_s[1]] += 1
        aw = sorted(
            [
                _sim_game("AFC_WC_1", afc_by_s[2], afc_by_s[7]),
                _sim_game("AFC_WC_2", afc_by_s[3], afc_by_s[6]),
                _sim_game("AFC_WC_3", afc_by_s[4], afc_by_s[5]),
            ],
            key=lambda t: seed_map[t],
        )
        for t in aw:
            div_cnt[t] += 1
        ad = sorted(
            [
                _sim_game("AFC_DIV_1", afc_by_s[1], aw[-1]),
                _sim_game("AFC_DIV_2", aw[0], aw[1]),
            ],
            key=lambda t: seed_map[t],
        )
        for t in ad:
            conf_cnt[t] += 1
        afc_champ = _sim_game("AFC_CONF", ad[0], ad[1])
        sb_cnt[afc_champ] += 1

        # NFC
        div_cnt[nfc_by_s[1]] += 1
        nw = sorted(
            [
                _sim_game("NFC_WC_1", nfc_by_s[2], nfc_by_s[7]),
                _sim_game("NFC_WC_2", nfc_by_s[3], nfc_by_s[6]),
                _sim_game("NFC_WC_3", nfc_by_s[4], nfc_by_s[5]),
            ],
            key=lambda t: seed_map[t],
        )
        for t in nw:
            div_cnt[t] += 1
        nd = sorted(
            [
                _sim_game("NFC_DIV_1", nfc_by_s[1], nw[-1]),
                _sim_game("NFC_DIV_2", nw[0], nw[1]),
            ],
            key=lambda t: seed_map[t],
        )
        for t in nd:
            conf_cnt[t] += 1
        nfc_champ = _sim_game("NFC_CONF", nd[0], nd[1])
        sb_cnt[nfc_champ] += 1

        # Super Bowl
        champ = _sim_game("SUPER_BOWL", afc_champ, nfc_champ, neutral=True)
        win_cnt[champ] += 1

    odds_table = []
    for s in afc_seeds + nfc_seeds:
        t = s["team"]
        odds_table.append(
            {
                "team": t,
                "name": s["name"],
                "conf": s["conf"],
                "seed": s["seed"],
                "record": s["record"],
                "point_diff": s["point_diff"],
                "div_pct": round(div_cnt[t] / n_sims * 100, 1),
                "conf_pct": round(conf_cnt[t] / n_sims * 100, 1),
                "sb_pct": round(sb_cnt[t] / n_sims * 100, 1),
                "win_sb_pct": round(win_cnt[t] / n_sims * 100, 1),
            }
        )
    odds_table.sort(key=lambda x: (x["win_sb_pct"], x["sb_pct"], x["conf_pct"]), reverse=True)

    return {
        "season": 2026,
        "games_completed": standings["games_completed"],
        "simulations": n_sims,
        "variables": {
            "home_field_boost": home_field_boost,
            "chaos_level": chaos_level,
            "weather_mode": weather_mode,
        },
        "afc": afc_bracket,
        "nfc": nfc_bracket,
        "super_bowl": super_bowl,
        "odds_table": odds_table,
    }
