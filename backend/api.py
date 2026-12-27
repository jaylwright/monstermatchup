"""FastAPI backend for the Matchup NFL score prediction app."""

from __future__ import annotations

from collections import defaultdict
import json
import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .pipeline.fetch import fetch_espn_scoreboard, fetch_espn_team_injuries, fetch_espn_teams
from .pipeline.playoffs import compute_2026_standings, simulate_playoffs
from .pipeline.predict import MatchupPredictor
from .pipeline.stadiums import NFL_STADIUMS, TEAM_NAMES, get_stadium_weather
from .storage import (
    add_chat_message,
    add_sponsor_inquiry,
    add_subscriber,
    get_chat_messages,
    get_subscriber_count,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

# Map ESPN abbreviations to nflverse codes where they differ
ESPN_TO_NFLVERSE: dict[str, str] = {
    "WSH": "WAS",
    "LAR": "LA",
    "JAC": "JAX",
}

app = FastAPI(title="MonsterMatchup NFL Predictor API", version="2.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy-loaded singletons & lightweight TTL caches
_predictor: MatchupPredictor | None = None
_history_df: pd.DataFrame | None = None
_sched_2026_df: pd.DataFrame | None = None
_espn_teams_cache: dict[str, str] = {}  # nflverse_code -> espn_team_id
_injury_cache: dict[str, tuple[float, list[dict]]] = {}
_weather_cache: dict[str, tuple[float, dict]] = {}
_schedule_cache: tuple[float, dict] | None = None
CACHE_TTL_SEC = 600


def _get_predictor() -> MatchupPredictor:
    global _predictor
    if _predictor is None:
        _predictor = MatchupPredictor()
    return _predictor


def _get_history() -> pd.DataFrame:
    global _history_df
    if _history_df is None:
        path = DATA_DIR / "historical_predictions.parquet"
        _history_df = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    return _history_df


def _get_schedule_2026() -> pd.DataFrame:
    global _sched_2026_df
    if _sched_2026_df is None:
        path = DATA_DIR / "schedule_2026.parquet"
        _sched_2026_df = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    return _sched_2026_df


def _norm_espn_abbr(abbr: str | None) -> str:
    if not abbr:
        return ""
    abbr = abbr.upper()
    return ESPN_TO_NFLVERSE.get(abbr, abbr)


def _ensure_espn_team_map() -> dict[str, str]:
    global _espn_teams_cache
    if not _espn_teams_cache:
        try:
            for t in fetch_espn_teams():
                code = _norm_espn_abbr(t.get("abbreviation"))
                if code and t.get("id"):
                    _espn_teams_cache[code] = str(t["id"])
        except Exception as exc:
            logger.warning("Failed loading ESPN teams map: %s", exc)
    return _espn_teams_cache


def _get_live_injuries(team_code: str) -> list[dict]:
    team_code = team_code.upper()
    now = time.time()
    cached = _injury_cache.get(team_code)
    if cached and (now - cached[0]) < CACHE_TTL_SEC:
        return cached[1]

    tmap = _ensure_espn_team_map()
    espn_id = tmap.get(team_code)
    if not espn_id:
        return []
    try:
        inj = fetch_espn_team_injuries(espn_id)
    except Exception as exc:
        logger.warning("Live injuries lookup failed for %s: %s", team_code, exc)
        inj = []
    _injury_cache[team_code] = (now, inj)
    return inj


def _get_cached_weather(home_team: str) -> dict:
    home_team = home_team.upper()
    now = time.time()
    cached = _weather_cache.get(home_team)
    if cached and (now - cached[0]) < CACHE_TTL_SEC:
        return cached[1]
    w = get_stadium_weather(home_team)
    _weather_cache[home_team] = (now, w)
    return w


class PredictRequest(BaseModel):
    home_team: str
    away_team: str
    home_out: list[str] = Field(default_factory=list)
    away_out: list[str] = Field(default_factory=list)
    home_questionable: list[str] = Field(default_factory=list)
    away_questionable: list[str] = Field(default_factory=list)
    is_dome: bool | None = None
    temp_f: float | None = None
    wind_mph: float | None = None
    div_game: bool = False
    rest_diff: float = 0.0
    vegas_spread_home: float | None = None
    vegas_total: float | None = None


@app.get("/api/health")
def health() -> dict[str, Any]:
    pred = _get_predictor()
    return {
        "status": "ok",
        "model_version": pred.bundle.get("version", "v2"),
        "teams_loaded": int(len(pred.team_state)),
    }


@app.get("/api/teams")
def list_teams() -> list[dict[str, Any]]:
    pred = _get_predictor()
    teams = []
    for code in sorted(pred.team_state.index.tolist()):
        row = pred.team_state.loc[code]
        stad = NFL_STADIUMS.get(code, {})
        teams.append(
            {
                "code": code,
                "name": TEAM_NAMES.get(code, code),
                "stadium": stad.get("name", ""),
                "city": stad.get("city", ""),
                "is_dome": bool(stad.get("is_dome", False)),
                "qb_name": str(row.get("qb_name", "") or ""),
                "qb_rating": round(float(row.get("qb_rating", 0.0) or 0.0), 3),
                "ppg_ewm6": round(float(row.get("points_for_ewm6", 22.0) or 22.0), 1),
                "papg_ewm6": round(float(row.get("points_against_ewm6", 22.0) or 22.0), 1),
                "sos_off_epa": round(float(row.get("sos_off_epa_ewm16", 0.0) or 0.0), 3),
                "sos_def_epa": round(float(row.get("sos_def_epa_allowed_ewm16", 0.0) or 0.0), 3),
            }
        )
    return teams


@app.get("/api/schedule")
def get_live_schedule() -> dict[str, Any]:
    """Return current NFL week matchups from ESPN with live outdoor weather & Vegas odds."""
    global _schedule_cache
    now = time.time()
    if _schedule_cache and (now - _schedule_cache[0]) < CACHE_TTL_SEC:
        return _schedule_cache[1]

    pred = _get_predictor()
    try:
        sb = fetch_espn_scoreboard()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"ESPN scoreboard unavailable: {exc}")

    events = sb.get("events", [])
    games = []
    for ev in events:
        comp = ev.get("competitions", [{}])[0]
        competitors = comp.get("competitors", [])
        home_c = next((c for c in competitors if c.get("homeAway") == "home"), {})
        away_c = next((c for c in competitors if c.get("homeAway") == "away"), {})
        home_code = _norm_espn_abbr(home_c.get("team", {}).get("abbreviation"))
        away_code = _norm_espn_abbr(away_c.get("team", {}).get("abbreviation"))
        if home_code not in pred.team_state.index or away_code not in pred.team_state.index:
            continue

        # Parse Vegas odds if present in ESPN feed
        odds_list = comp.get("odds", [])
        vegas_total = None
        vegas_spread_home = None
        vegas_details = None
        if odds_list:
            o0 = odds_list[0]
            vegas_total = o0.get("overUnder")
            vegas_details = o0.get("details")
            # ESPN spread is relative to home team when spread is numeric
            if o0.get("spread") is not None:
                try:
                    vegas_spread_home = float(o0["spread"])
                except (TypeError, ValueError):
                    pass

        weather = _get_cached_weather(home_code)
        # Quick baseline prediction (healthy baseline; full injury load happens when game is opened)
        quick = pred.predict_game(
            home_team=home_code,
            away_team=away_code,
            is_dome=weather["is_dome"],
            temp=weather["temp_f"],
            wind=weather["wind_mph"],
        )

        status_obj = ev.get("status", {}).get("type", {})
        games.append(
            {
                "id": ev.get("id"),
                "short_name": ev.get("shortName"),
                "date": ev.get("date"),
                "status": status_obj.get("shortDetail") or status_obj.get("description"),
                "completed": bool(status_obj.get("completed", False)),
                "home_team": home_code,
                "away_team": away_code,
                "home_name": TEAM_NAMES.get(home_code, home_code),
                "away_name": TEAM_NAMES.get(away_code, away_code),
                "home_score_live": home_c.get("score"),
                "away_score_live": away_c.get("score"),
                "weather": weather,
                "vegas_total": vegas_total,
                "vegas_spread_home": vegas_spread_home,
                "vegas_details": vegas_details,
                "quick_pred_home": quick["predicted_home_score"],
                "quick_pred_away": quick["predicted_away_score"],
                "quick_home_win_prob": quick["home_win_probability"],
            }
        )

    payload = {
        "season": sb.get("season", {}).get("year"),
        "week": sb.get("week", {}).get("number"),
        "games": games,
    }
    _schedule_cache = (now, payload)
    return payload


@app.get("/api/schedule/week/{week}")
def get_schedule_by_week(week: int) -> dict[str, Any]:
    """Return all 2026 NFL games for any week (1-18) with quick predictions or final scores."""
    if week < 1 or week > 18:
        raise HTTPException(status_code=400, detail="Week must be between 1 and 18.")
    df = _get_schedule_2026()
    pred = _get_predictor()
    sub = df[df["week"] == week]

    games = []
    for _, row in sub.iterrows():
        home_code = str(row["home_team"])
        away_code = str(row["away_team"])
        if home_code not in pred.team_state.index or away_code not in pred.team_state.index:
            continue
        completed = pd.notna(row.get("home_score")) and pd.notna(row.get("away_score"))
        stad = NFL_STADIUMS.get(home_code, {})
        is_dome = bool(stad.get("is_dome", False))
        quick = pred.predict_game(home_team=home_code, away_team=away_code, is_dome=is_dome)
        vegas_total = float(row["total_line"]) if pd.notna(row.get("total_line")) else None
        # In nflverse, positive spread_line = home favored; flip sign to standard Vegas home spread
        vegas_spread_home = (
            round(-float(row["spread_line"]), 1) if pd.notna(row.get("spread_line")) else None
        )
        vegas_details = None
        if vegas_spread_home is not None:
            fav = home_code if vegas_spread_home < 0 else away_code
            vegas_details = f"{fav} -{abs(vegas_spread_home)}"

        games.append(
            {
                "id": str(row["game_id"]),
                "short_name": f"{away_code} @ {home_code}",
                "date": str(row.get("gameday") or ""),
                "status": "Final" if completed else str(row.get("gameday") or f"Wk {week}"),
                "completed": bool(completed),
                "home_team": home_code,
                "away_team": away_code,
                "home_name": TEAM_NAMES.get(home_code, home_code),
                "away_name": TEAM_NAMES.get(away_code, away_code),
                "home_score_live": int(row["home_score"]) if completed else None,
                "away_score_live": int(row["away_score"]) if completed else None,
                "weather": {
                    "stadium": stad.get("name", ""),
                    "city": stad.get("city", ""),
                    "is_dome": is_dome,
                    "temp_f": 70.0 if is_dome else 58.0,
                    "wind_mph": 0.0 if is_dome else 7.0,
                },
                "vegas_total": vegas_total,
                "vegas_spread_home": vegas_spread_home,
                "vegas_details": vegas_details,
                "quick_pred_home": quick["predicted_home_score"],
                "quick_pred_away": quick["predicted_away_score"],
                "quick_home_win_prob": quick["home_win_probability"],
            }
        )

    return {"season": 2026, "week": week, "games": games}


@app.get("/api/team-schedule/{team}")
def get_team_schedule(team: str) -> dict[str, Any]:
    """Return a single team's full 2026 Weeks 1-18 schedule (including BYE week)."""
    team = team.upper()
    df = _get_schedule_2026()
    sub = df[(df["home_team"] == team) | (df["away_team"] == team)]
    by_week = {int(r["week"]): r for _, r in sub.iterrows()}

    weeks = []
    for wk in range(1, 19):
        row = by_week.get(wk)
        if row is None:
            weeks.append({"week": wk, "is_bye": True, "label": f"Wk {wk} · BYE"})
            continue
        is_home = str(row["home_team"]) == team
        opp = str(row["away_team"]) if is_home else str(row["home_team"])
        prefix = "vs" if is_home else "@"
        completed = pd.notna(row.get("home_score")) and pd.notna(row.get("away_score"))
        score_txt = ""
        if completed:
            t_sc = int(row["home_score"]) if is_home else int(row["away_score"])
            o_sc = int(row["away_score"]) if is_home else int(row["home_score"])
            res = "W" if t_sc > o_sc else ("L" if t_sc < o_sc else "T")
            score_txt = f" ({res} {t_sc}-{o_sc})"

        vegas_total = float(row["total_line"]) if pd.notna(row.get("total_line")) else None
        vegas_spread_home = (
            round(-float(row["spread_line"]), 1) if pd.notna(row.get("spread_line")) else None
        )
        vegas_details = None
        if vegas_spread_home is not None:
            fav = str(row["home_team"]) if vegas_spread_home < 0 else str(row["away_team"])
            vegas_details = f"{fav} -{abs(vegas_spread_home)}"

        weeks.append(
            {
                "week": wk,
                "is_bye": False,
                "game_id": str(row["game_id"]),
                "gameday": str(row.get("gameday") or ""),
                "home_team": str(row["home_team"]),
                "away_team": str(row["away_team"]),
                "opponent": opp,
                "is_home": is_home,
                "completed": bool(completed),
                "vegas_total": vegas_total,
                "vegas_spread_home": vegas_spread_home,
                "vegas_details": vegas_details,
                "label": f"Wk {wk} · {prefix} {opp}{score_txt}",
            }
        )
    return {"team": team, "season": 2026, "weeks": weeks}


@app.get("/api/roster/{team}")
def get_roster_with_injuries(team: str) -> dict[str, Any]:
    """Return a team's top impact players merged with live ESPN injury statuses."""
    team = team.upper()
    pred = _get_predictor()
    if team not in pred.team_state.index:
        raise HTTPException(status_code=404, detail=f"Unknown team: {team}")

    roster = pred.get_team_roster(team, top_n=24)
    live_inj = _get_live_injuries(team)

    # Index live injuries by lowercased player name
    inj_map: dict[str, dict] = {}
    for item in live_inj:
        pname = (item.get("player") or "").lower().strip()
        if pname:
            inj_map[pname] = item

    enriched = []
    for p in roster:
        pkey = p["player"].lower().strip()
        inj = inj_map.get(pkey)
        raw_status = (inj.get("status") or "") if inj else ""
        # Normalize to app toggle states: Playing | Questionable | Out
        if raw_status in ("Out", "Injured Reserve", "IR", "PUP", "Suspended", "Doubtful"):
            status = "Out"
        elif raw_status == "Questionable":
            status = "Questionable"
        else:
            status = "Playing"

        enriched.append(
            {
                **p,
                "status": status,
                "injury_note": inj.get("short_comment") if inj else None,
                "espn_status": raw_status or None,
            }
        )

    return {
        "team": team,
        "team_name": TEAM_NAMES.get(team, team),
        "weather": _get_cached_weather(team),
        "players": enriched,
    }


@app.post("/api/predict")
def predict_matchup(req: PredictRequest) -> dict[str, Any]:
    pred = _get_predictor()
    home = req.home_team.upper()
    away = req.away_team.upper()
    if home not in pred.team_state.index or away not in pred.team_state.index:
        raise HTTPException(status_code=400, detail="Invalid home_team or away_team abbreviation.")

    weather = _get_cached_weather(home)
    is_dome = weather["is_dome"] if req.is_dome is None else req.is_dome
    temp_f = weather["temp_f"] if req.temp_f is None else req.temp_f
    wind_mph = weather["wind_mph"] if req.wind_mph is None else req.wind_mph

    result = pred.predict_game(
        home_team=home,
        away_team=away,
        home_out=req.home_out,
        away_out=req.away_out,
        home_questionable=req.home_questionable,
        away_questionable=req.away_questionable,
        is_dome=is_dome,
        temp=temp_f,
        wind=wind_mph,
        div_game=req.div_game,
        rest_diff=req.rest_diff,
    )
    result["stadium"] = weather["stadium"]
    result["city"] = weather["city"]
    result["weather"]["condition"] = "Indoor / Climate Controlled" if is_dome else weather["condition"]

    # Add Vegas comparison if provided
    if req.vegas_spread_home is not None or req.vegas_total is not None:
        result["vegas_comparison"] = {
            "vegas_spread_home": req.vegas_spread_home,
            "vegas_total": req.vegas_total,
            "spread_edge": round(result["predicted_spread_home"] - req.vegas_spread_home, 1)
            if req.vegas_spread_home is not None
            else None,
            "total_edge": round(result["predicted_total"] - req.vegas_total, 1)
            if req.vegas_total is not None
            else None,
        }
    return result


@app.get("/api/history")
def get_historical_predictions(
    season: int | None = Query(default=None),
    week: int | None = Query(default=None),
    team: str | None = Query(default=None),
    limit: int = Query(default=60, le=300),
) -> dict[str, Any]:
    """Past Games Time Machine: out-of-sample pre-game predictions vs actual scores."""
    df = _get_history()
    if df.empty:
        return {"summary": {}, "seasons": [], "games": []}

    seasons_avail = sorted(df["season"].unique().astype(int).tolist(), reverse=True)
    sub = df.copy()
    if season is not None:
        sub = sub[sub["season"] == season]
    if week is not None:
        sub = sub[sub["week"] == week]
    if team:
        t = team.upper()
        sub = sub[(sub["home_team"] == t) | (sub["away_team"] == t)]

    valid_winners = sub["picked_winner"].dropna()
    summary = {
        "games": int(len(sub)),
        "winner_accuracy": round(float(valid_winners.mean() * 100), 1) if len(valid_winners) else 0.0,
        "margin_mae": round(float(sub["margin_error"].mean()), 2) if len(sub) else 0.0,
    }

    records = sub.head(limit).where(pd.notna(sub.head(limit)), None).to_dict(orient="records")
    return {
        "seasons": seasons_avail,
        "summary": summary,
        "games": records,
    }


@app.get("/api/model-info")
def get_model_info() -> dict[str, Any]:
    eval_path = MODELS_DIR / "evaluation_report.json"
    cat_path = DATA_DIR / "stats_catalog.json"
    return {
        "evaluation": json.loads(eval_path.read_text()) if eval_path.exists() else {},
        "catalog_summary": {
            k: {"rows": v.get("rows", 0), "columns": v.get("column_count", 0)}
            for k, v in json.loads(cat_path.read_text()).get("nflverse", {}).items()
            if v.get("available")
        }
        if cat_path.exists()
        else {},
    }


# --- Email Signup Sheet & Per-Game Live Fan Chat ---
class SignupRequest(BaseModel):
    email: str
    name: str = ""
    favorite_team: str = ""


class ChatPostRequest(BaseModel):
    username: str
    message: str
    team_flair: str = ""


class SponsorInquiryRequest(BaseModel):
    name: str
    company: str = ""
    email: str
    message: str


class PlayoffSimRequest(BaseModel):
    picks: dict[str, str] = Field(default_factory=dict)
    home_field_boost: float = Field(default=0.0, ge=-2.0, le=3.5)
    chaos_level: float = Field(default=1.0, ge=0.4, le=1.8)
    weather_mode: str = Field(default="normal")
    n_sims: int = Field(default=1000, ge=200, le=3000)


class _ChatRoomManager:
    def __init__(self) -> None:
        self.rooms: dict[str, set[WebSocket]] = defaultdict(set)

    async def connect(self, room_id: str, ws: WebSocket) -> None:
        await ws.accept()
        self.rooms[room_id].add(ws)

    def disconnect(self, room_id: str, ws: WebSocket) -> None:
        self.rooms[room_id].discard(ws)

    async def broadcast(self, room_id: str, payload: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        for ws in list(self.rooms.get(room_id, ())):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.rooms[room_id].discard(ws)


_chat_manager = _ChatRoomManager()


@app.post("/api/signup")
def signup_newsletter(req: SignupRequest) -> dict[str, Any]:
    try:
        return add_subscriber(req.email, req.name, req.favorite_team)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/subscribers/count")
def subscriber_count() -> dict[str, int]:
    return {"subscriber_count": get_subscriber_count()}


@app.post("/api/sponsor-inquiry")
def submit_sponsor_inquiry(req: SponsorInquiryRequest) -> dict[str, Any]:
    try:
        return add_sponsor_inquiry(req.name, req.company, req.email, req.message)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/playoffs/standings")
def playoff_standings() -> dict[str, Any]:
    return compute_2026_standings(_get_schedule_2026())


@app.post("/api/playoffs/simulate")
def run_playoff_simulation(req: PlayoffSimRequest) -> dict[str, Any]:
    return simulate_playoffs(
        predictor=_get_predictor(),
        sched_df=_get_schedule_2026(),
        picks=req.picks,
        home_field_boost=req.home_field_boost,
        chaos_level=req.chaos_level,
        weather_mode=req.weather_mode,
        n_sims=req.n_sims,
    )


@app.get("/api/chat/{room_id}")
def list_chat(room_id: str, limit: int = Query(default=60, le=120)) -> dict[str, Any]:
    room_key = room_id.upper()
    return {
        "room_id": room_key,
        "online": len(_chat_manager.rooms.get(room_key, ())),
        "messages": get_chat_messages(room_key, limit=limit),
    }


@app.post("/api/chat/{room_id}")
async def post_chat(room_id: str, req: ChatPostRequest) -> dict[str, Any]:
    room_key = room_id.upper()
    try:
        msg = add_chat_message(room_key, req.username, req.message, req.team_flair)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    await _chat_manager.broadcast(room_key, {"type": "message", "data": msg})
    return msg


@app.websocket("/ws/chat/{room_id}")
async def websocket_chat(websocket: WebSocket, room_id: str) -> None:
    room_key = room_id.upper()
    await _chat_manager.connect(room_key, websocket)
    try:
        while True:
            raw = await websocket.receive_json()
            try:
                msg = add_chat_message(
                    room_key,
                    str(raw.get("username", "NFL Fan")),
                    str(raw.get("message", "")),
                    str(raw.get("team_flair", "")),
                )
                await _chat_manager.broadcast(room_key, {"type": "message", "data": msg})
            except ValueError:
                pass
    except WebSocketDisconnect:
        _chat_manager.disconnect(room_key, websocket)
    except Exception:
        _chat_manager.disconnect(room_key, websocket)


# Serve built React frontend automatically in production (single-container deployment)
FRONTEND_DIST = BASE_DIR.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")

