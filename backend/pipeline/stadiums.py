"""NFL stadium metadata (dome vs outdoor) & live Open-Meteo weather lookup for outdoor games."""

from __future__ import annotations

import logging
from typing import Any

import requests

logger = logging.getLogger(__name__)

# All 32 NFL teams: stadium name, dome/retractable-closed flag, and coordinates for outdoor weather
NFL_STADIUMS: dict[str, dict[str, Any]] = {
    "ARI": {"name": "State Farm Stadium", "city": "Glendale, AZ", "is_dome": True, "lat": 33.5276, "lon": -112.2626},
    "ATL": {"name": "Mercedes-Benz Stadium", "city": "Atlanta, GA", "is_dome": True, "lat": 33.7554, "lon": -84.4008},
    "BAL": {"name": "M&T Bank Stadium", "city": "Baltimore, MD", "is_dome": False, "lat": 39.2780, "lon": -76.6227},
    "BUF": {"name": "Highmark Stadium", "city": "Orchard Park, NY", "is_dome": False, "lat": 42.7738, "lon": -78.7870},
    "CAR": {"name": "Bank of America Stadium", "city": "Charlotte, NC", "is_dome": False, "lat": 35.2258, "lon": -80.8528},
    "CHI": {"name": "Soldier Field", "city": "Chicago, IL", "is_dome": False, "lat": 41.8623, "lon": -87.6167},
    "CIN": {"name": "Paycor Stadium", "city": "Cincinnati, OH", "is_dome": False, "lat": 39.0955, "lon": -84.5161},
    "CLE": {"name": "Huntington Bank Field", "city": "Cleveland, OH", "is_dome": False, "lat": 41.5061, "lon": -81.6995},
    "DAL": {"name": "AT&T Stadium", "city": "Arlington, TX", "is_dome": True, "lat": 32.7473, "lon": -97.0945},
    "DEN": {"name": "Empower Field at Mile High", "city": "Denver, CO", "is_dome": False, "lat": 39.7439, "lon": -105.0201},
    "DET": {"name": "Ford Field", "city": "Detroit, MI", "is_dome": True, "lat": 42.3400, "lon": -83.0456},
    "GB": {"name": "Lambeau Field", "city": "Green Bay, WI", "is_dome": False, "lat": 44.5013, "lon": -88.0622},
    "HOU": {"name": "NRG Stadium", "city": "Houston, TX", "is_dome": True, "lat": 29.6847, "lon": -95.4107},
    "IND": {"name": "Lucas Oil Stadium", "city": "Indianapolis, IN", "is_dome": True, "lat": 39.7601, "lon": -86.1639},
    "JAX": {"name": "EverBank Stadium", "city": "Jacksonville, FL", "is_dome": False, "lat": 30.3239, "lon": -81.6373},
    "KC": {"name": "GEHA Field at Arrowhead", "city": "Kansas City, MO", "is_dome": False, "lat": 39.0489, "lon": -94.4839},
    "LA": {"name": "SoFi Stadium", "city": "Inglewood, CA", "is_dome": True, "lat": 33.9535, "lon": -118.3392},
    "LAC": {"name": "SoFi Stadium", "city": "Inglewood, CA", "is_dome": True, "lat": 33.9535, "lon": -118.3392},
    "LV": {"name": "Allegiant Stadium", "city": "Las Vegas, NV", "is_dome": True, "lat": 36.0909, "lon": -115.1833},
    "MIA": {"name": "Hard Rock Stadium", "city": "Miami Gardens, FL", "is_dome": False, "lat": 25.9580, "lon": -80.2389},
    "MIN": {"name": "U.S. Bank Stadium", "city": "Minneapolis, MN", "is_dome": True, "lat": 44.9736, "lon": -93.2575},
    "NE": {"name": "Gillette Stadium", "city": "Foxborough, MA", "is_dome": False, "lat": 42.0909, "lon": -71.2643},
    "NO": {"name": "Caesars Superdome", "city": "New Orleans, LA", "is_dome": True, "lat": 29.9511, "lon": -90.0812},
    "NYG": {"name": "MetLife Stadium", "city": "East Rutherford, NJ", "is_dome": False, "lat": 40.8128, "lon": -74.0742},
    "NYJ": {"name": "MetLife Stadium", "city": "East Rutherford, NJ", "is_dome": False, "lat": 40.8128, "lon": -74.0742},
    "PHI": {"name": "Lincoln Financial Field", "city": "Philadelphia, PA", "is_dome": False, "lat": 39.9008, "lon": -75.1675},
    "PIT": {"name": "Acrisure Stadium", "city": "Pittsburgh, PA", "is_dome": False, "lat": 40.4468, "lon": -80.0158},
    "SEA": {"name": "Lumen Field", "city": "Seattle, WA", "is_dome": False, "lat": 47.5952, "lon": -122.3316},
    "SF": {"name": "Levi's Stadium", "city": "Santa Clara, CA", "is_dome": False, "lat": 37.4033, "lon": -121.9694},
    "TB": {"name": "Raymond James Stadium", "city": "Tampa, FL", "is_dome": False, "lat": 27.9759, "lon": -82.5033},
    "TEN": {"name": "Nissan Stadium", "city": "Nashville, TN", "is_dome": False, "lat": 36.1665, "lon": -86.7713},
    "WAS": {"name": "Northwest Stadium", "city": "Landover, MD", "is_dome": False, "lat": 38.9076, "lon": -76.8645},
}

TEAM_NAMES: dict[str, str] = {
    "ARI": "Arizona Cardinals",
    "ATL": "Atlanta Falcons",
    "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills",
    "CAR": "Carolina Panthers",
    "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals",
    "CLE": "Cleveland Browns",
    "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos",
    "DET": "Detroit Lions",
    "GB": "Green Bay Packers",
    "HOU": "Houston Texans",
    "IND": "Indianapolis Colts",
    "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs",
    "LA": "Los Angeles Rams",
    "LAC": "Los Angeles Chargers",
    "LV": "Las Vegas Raiders",
    "MIA": "Miami Dolphins",
    "MIN": "Minnesota Vikings",
    "NE": "New England Patriots",
    "NO": "New Orleans Saints",
    "NYG": "New York Giants",
    "NYJ": "New York Jets",
    "PHI": "Philadelphia Eagles",
    "PIT": "Pittsburgh Steelers",
    "SEA": "Seattle Seahawks",
    "SF": "San Francisco 49ers",
    "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans",
    "WAS": "Washington Commanders",
}


def get_stadium_weather(home_team: str) -> dict[str, Any]:
    """Fetch live weather from Open-Meteo for outdoor NFL stadiums; return indoor defaults for domes."""
    code = home_team.upper()
    info = NFL_STADIUMS.get(code, {"name": "NFL Stadium", "city": "", "is_dome": False, "lat": 39.8, "lon": -98.5})

    if info["is_dome"]:
        return {
            "stadium": info["name"],
            "city": info["city"],
            "is_dome": True,
            "temp_f": 70.0,
            "wind_mph": 0.0,
            "precip_mm": 0.0,
            "condition": "Indoor / Climate Controlled",
            "weather_applies": False,
        }

    # Outdoor stadium: query free Open-Meteo API (no key required)
    try:
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": info["lat"],
                "longitude": info["lon"],
                "current": "temperature_2m,wind_speed_10m,precipitation,weather_code",
                "temperature_unit": "fahrenheit",
                "wind_speed_unit": "mph",
            },
            timeout=6,
        )
        if resp.status_code == 200:
            cur = resp.json().get("current", {})
            temp_f = float(cur.get("temperature_2m", 58.0))
            wind_mph = float(cur.get("wind_speed_10m", 7.0))
            precip = float(cur.get("precipitation", 0.0))
            wcode = int(cur.get("weather_code", 0))
            condition = _wmo_to_label(wcode)
            return {
                "stadium": info["name"],
                "city": info["city"],
                "is_dome": False,
                "temp_f": round(temp_f, 1),
                "wind_mph": round(wind_mph, 1),
                "precip_mm": round(precip, 2),
                "condition": condition,
                "weather_applies": True,
            }
    except Exception as exc:
        logger.warning("Open-Meteo weather lookup failed for %s: %s", code, exc)

    return {
        "stadium": info["name"],
        "city": info["city"],
        "is_dome": False,
        "temp_f": 55.0,
        "wind_mph": 8.0,
        "precip_mm": 0.0,
        "condition": "Outdoor (Default)",
        "weather_applies": True,
    }


def _wmo_to_label(code: int) -> str:
    if code == 0:
        return "Clear"
    if code in (1, 2, 3):
        return "Partly Cloudy"
    if code in (45, 48):
        return "Fog"
    if code in (51, 53, 55, 61, 63, 65, 80, 81, 82):
        return "Rain"
    if code in (71, 73, 75, 77, 85, 86):
        return "Snow"
    if code in (95, 96, 99):
        return "Thunderstorm"
    return "Cloudy"
