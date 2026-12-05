"""Loads F1 session data from the OpenF1 API, with caching and graceful errors.

OpenF1 (https://openf1.org) is used instead of FastF1 for lap/telemetry data
because, as of October 2026, Formula 1 requires a paid F1TV subscription to
access the live-timing archive that FastF1 depends on. OpenF1 mirrors the
same underlying data (from 2023 onwards) without any login.

Corner numbers additionally come from the MultiViewer circuit API, which is
the same reference data the official F1 viewer uses; when unavailable, the
app falls back to algorithmic corner detection (see ``src/analysis.py``).

Everything here returns plain pandas DataFrames so the rest of the app
(analysis, plotting) never has to deal with network calls or raw JSON.
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests
import streamlit as st

from src.utils import normalize_hex_color

OPENF1_BASE = "https://api.openf1.org/v1"
MULTIVIEWER_BASE = "https://api.multiviewer.app/api/v1"
REQUEST_TIMEOUT = 20
EARLIEST_SEASON = 2023

# A browser-like UA avoids bot-protection challenges on the MultiViewer API;
# used for every outgoing request for consistency.
HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

PRECACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "precache"
TELEMETRY_BUFFER_SECONDS = 1.0  # margin added around a lap's time window


class DataLoaderError(Exception):
    """Raised when session data cannot be retrieved or is unavailable."""


MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2.0


def _request(endpoint: str, params: dict | None = None, extra_query: str = "") -> list[dict]:
    """GET an OpenF1 endpoint and return the parsed JSON list.

    ``extra_query`` carries raw ``field>value`` / ``field<value`` range
    filters, which OpenF1 expects un-escaped in the query string. Retries
    with backoff on HTTP 429 (OpenF1 is free and shared, so rate limiting
    under heavy use is expected, not exceptional).
    """
    url = f"{OPENF1_BASE}/{endpoint}"
    parts = []
    if params:
        parts.append(urlencode(params))
    if extra_query:
        parts.append(extra_query)
    if parts:
        url += "?" + "&".join(parts)

    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = requests.get(url, timeout=REQUEST_TIMEOUT, headers=HTTP_HEADERS)
            if resp.status_code == 429 and attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
                continue
            resp.raise_for_status()
            break
        except requests.Timeout as exc:
            raise DataLoaderError(
                "The F1 data service took too long to respond. Please try again."
            ) from exc
        except requests.RequestException as exc:
            if "429" in str(exc) and attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
                continue
            raise DataLoaderError(f"Could not reach the F1 data service: {exc}") from exc
    try:
        return resp.json()
    except ValueError as exc:
        raise DataLoaderError("The F1 data service returned an unexpected response.") from exc


def get_available_seasons() -> list[int]:
    """List seasons with real OpenF1 coverage, most recent first."""
    current_year = dt.datetime.now(dt.timezone.utc).year
    return list(range(current_year, EARLIEST_SEASON - 1, -1))


def list_precached_sessions() -> list[dict]:
    """List metadata for every session that has been pre-cached for the demo."""
    if not PRECACHE_DIR.exists():
        return []
    sessions = []
    for meta_path in sorted(PRECACHE_DIR.glob("*/meta.json")):
        try:
            sessions.append(json.loads(meta_path.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    return sessions


def _load_precached_table(session_dir: Path, name: str) -> pd.DataFrame | None:
    path = session_dir / f"{name}.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_meetings(year: int) -> pd.DataFrame:
    """Grand Prix weekends (meetings) for a season, excluding pre-season testing."""
    data = _request("meetings", params={"year": year})
    if not data:
        raise DataLoaderError(f"No Grand Prix weekends found for {year}.")
    df = pd.DataFrame(data)
    df = df[~df["meeting_name"].str.contains("Testing", case=False, na=False)]
    if df.empty:
        raise DataLoaderError(f"No Grand Prix weekends found for {year}.")
    return df.sort_values("date_start").reset_index(drop=True)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_sessions(meeting_key: int) -> pd.DataFrame:
    """Sessions (Practice/Qualifying/Sprint/Race) for a Grand Prix weekend."""
    data = _request("sessions", params={"meeting_key": meeting_key})
    if not data:
        raise DataLoaderError("No sessions found for this Grand Prix weekend.")
    df = pd.DataFrame(data)
    return df.sort_values("date_start").reset_index(drop=True)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_drivers(session_key: int) -> pd.DataFrame:
    """Driver roster (number, name, team, team color) for a session."""
    precached = _try_precached(session_key, "drivers")
    if precached is not None:
        return precached
    data = _request("drivers", params={"session_key": session_key})
    if not data:
        raise DataLoaderError("No driver information available for this session.")
    df = pd.DataFrame(data).drop_duplicates(subset="driver_number")
    df["team_colour"] = df["team_colour"].apply(normalize_hex_color)
    return df.sort_values("name_acronym").reset_index(drop=True)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_laps(session_key: int) -> pd.DataFrame:
    """All laps for all drivers in a session, with invalid laps (NaN duration) kept."""
    precached = _try_precached(session_key, "laps")
    if precached is not None:
        return precached
    data = _request("laps", params={"session_key": session_key})
    if not data:
        raise DataLoaderError("No lap data available for this session.")
    df = pd.DataFrame(data)
    df["date_start"] = pd.to_datetime(df["date_start"], utc=True, format="ISO8601", errors="coerce")
    return df.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_stints(session_key: int) -> pd.DataFrame:
    """Tyre stints per driver. Returns an empty frame if none are published."""
    precached = _try_precached(session_key, "stints")
    if precached is not None:
        return precached
    data = _request("stints", params={"session_key": session_key})
    columns = ["driver_number", "stint_number", "compound", "lap_start", "lap_end", "tyre_age_at_start"]
    return pd.DataFrame(data) if data else pd.DataFrame(columns=columns)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_pit_stops(session_key: int) -> pd.DataFrame:
    """Pit stop events per driver. Returns an empty frame if none are published."""
    precached = _try_precached(session_key, "pit_stops")
    if precached is not None:
        return precached
    data = _request("pit", params={"session_key": session_key})
    columns = ["driver_number", "lap_number", "pit_duration", "date"]
    df = pd.DataFrame(data) if data else pd.DataFrame(columns=columns)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"], utc=True, format="ISO8601", errors="coerce")
    return df


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_position(session_key: int) -> pd.DataFrame:
    """Time series of race position per driver. Returns an empty frame if unavailable."""
    precached = _try_precached(session_key, "position")
    if precached is not None:
        return precached
    data = _request("position", params={"session_key": session_key})
    columns = ["driver_number", "date", "position"]
    df = pd.DataFrame(data) if data else pd.DataFrame(columns=columns)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"], utc=True, format="ISO8601", errors="coerce")
    return df


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_race_control(session_key: int) -> pd.DataFrame:
    """Race control messages (flags, safety car, etc). Returns an empty frame if unavailable."""
    precached = _try_precached(session_key, "race_control")
    if precached is not None:
        return precached
    data = _request("race_control", params={"session_key": session_key})
    columns = ["date", "flag", "category", "message", "lap_number", "scope"]
    df = pd.DataFrame(data) if data else pd.DataFrame(columns=columns)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"], utc=True, format="ISO8601", errors="coerce")
    return df


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_circuit_corners(circuit_key: int, year: int) -> pd.DataFrame | None:
    """Official corner numbers/positions/rotation from the MultiViewer circuit API.

    Returns None (never raises) when unavailable, so callers can fall back
    to algorithmic corner detection.
    """
    precached = _try_precached_corners(circuit_key, year)
    if precached is not None:
        return precached
    try:
        resp = requests.get(
            f"{MULTIVIEWER_BASE}/circuits/{circuit_key}/{year}", timeout=REQUEST_TIMEOUT, headers=HTTP_HEADERS
        )
        resp.raise_for_status()
        payload = resp.json()
    except (requests.RequestException, ValueError):
        return None
    corners = payload.get("corners")
    if not corners:
        return None
    df = pd.DataFrame(corners)
    df["x"] = df["trackPosition"].apply(lambda p: p["x"])
    df["y"] = df["trackPosition"].apply(lambda p: p["y"])
    df = df.drop(columns=["trackPosition"])
    df.attrs["rotation"] = payload.get("rotation", 0)
    return df[["number", "x", "y", "angle", "length"]]


def _try_precached(session_key: int, table: str) -> pd.DataFrame | None:
    """Look up a table for ``session_key`` across all pre-cached sessions."""
    for meta in list_precached_sessions():
        if meta.get("session_key") == session_key:
            session_dir = PRECACHE_DIR / meta["slug"]
            return _load_precached_table(session_dir, table)
    return None


def _try_precached_corners(circuit_key: int, year: int) -> pd.DataFrame | None:
    """Look up circuit corners by (circuit, year) rather than session_key."""
    for meta in list_precached_sessions():
        if meta.get("circuit_key") == circuit_key and meta.get("year") == year:
            session_dir = PRECACHE_DIR / meta["slug"]
            return _load_precached_table(session_dir, "circuit_corners")
    return None


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_lap_telemetry(session_key: int, driver_number: int, lap_number: int) -> pd.DataFrame:
    """Telemetry (speed/throttle/brake/gear/rpm/X/Y) for one driver's lap.

    Combines the ``car_data`` and ``location`` OpenF1 streams (sampled at
    different rates) by nearest timestamp, and derives cumulative track
    distance by integrating speed over time.
    """
    precached = _try_precached_telemetry(session_key, driver_number, lap_number)
    if precached is not None:
        return precached

    laps = get_laps(session_key)
    lap_row = laps[(laps["driver_number"] == driver_number) & (laps["lap_number"] == lap_number)]
    if lap_row.empty:
        raise DataLoaderError(f"Lap {lap_number} not found for driver #{driver_number}.")
    lap_row = lap_row.iloc[0]
    if pd.isna(lap_row["date_start"]) or pd.isna(lap_row["lap_duration"]):
        raise DataLoaderError(
            f"Lap {lap_number} has no recorded time (invalid/deleted lap or not completed)."
        )

    start = lap_row["date_start"] - pd.Timedelta(seconds=TELEMETRY_BUFFER_SECONDS)
    end = lap_row["date_start"] + pd.Timedelta(seconds=float(lap_row["lap_duration"]) + TELEMETRY_BUFFER_SECONDS)
    telemetry = _fetch_and_merge_telemetry(session_key, driver_number, start, end)
    if telemetry.empty:
        raise DataLoaderError(
            f"No telemetry available for driver #{driver_number}, lap {lap_number}."
        )
    return telemetry


def _fetch_and_merge_telemetry(
    session_key: int, driver_number: int, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    start_iso = start.strftime("%Y-%m-%dT%H:%M:%S.%f")
    end_iso = end.strftime("%Y-%m-%dT%H:%M:%S.%f")
    extra = f"date>{start_iso}&date<{end_iso}"
    params = {"session_key": session_key, "driver_number": driver_number}

    car_data = _request("car_data", params=params, extra_query=extra)
    location_data = _request("location", params=params, extra_query=extra)
    if not car_data:
        return pd.DataFrame()

    car_df = pd.DataFrame(car_data)
    car_df["date"] = pd.to_datetime(car_df["date"], utc=True, format="ISO8601")
    car_df = car_df.sort_values("date").drop_duplicates(subset="date").reset_index(drop=True)

    car_df["Time"] = (car_df["date"] - car_df["date"].iloc[0]).dt.total_seconds()
    from src.analysis import compute_distance_from_speed  # local import avoids a cycle

    car_df["Distance"] = compute_distance_from_speed(car_df["Time"].to_numpy(), car_df["speed"].to_numpy())

    if location_data:
        loc_df = pd.DataFrame(location_data)
        loc_df["date"] = pd.to_datetime(loc_df["date"], utc=True, format="ISO8601")
        loc_df = loc_df.sort_values("date").drop_duplicates(subset="date").reset_index(drop=True)
        merged = pd.merge_asof(
            car_df,
            loc_df[["date", "x", "y", "z"]],
            on="date",
            direction="nearest",
            tolerance=pd.Timedelta("0.3s"),
        )
    else:
        merged = car_df
        merged["x"] = np.nan
        merged["y"] = np.nan
        merged["z"] = np.nan

    merged = merged.rename(
        columns={
            "speed": "Speed",
            "throttle": "Throttle",
            "brake": "Brake",
            "n_gear": "Gear",
            "rpm": "RPM",
            "drs": "DRS",
            "x": "X",
            "y": "Y",
            "z": "Z",
        }
    )
    return merged[["Time", "Distance", "Speed", "Throttle", "Brake", "Gear", "RPM", "DRS", "X", "Y", "Z"]]


def _try_precached_telemetry(session_key: int, driver_number: int, lap_number: int) -> pd.DataFrame | None:
    for meta in list_precached_sessions():
        if meta.get("session_key") != session_key:
            continue
        session_dir = PRECACHE_DIR / meta["slug"]
        telemetry = _load_precached_table(session_dir, "telemetry_fastest")
        if telemetry is None:
            return None
        subset = telemetry[
            (telemetry["driver_number"] == driver_number) & (telemetry["lap_number"] == lap_number)
        ]
        if subset.empty:
            return None  # fall back to a live fetch for laps outside the pre-cached fastest lap
        return subset.drop(columns=["driver_number", "lap_number"]).reset_index(drop=True)
    return None


def get_fastest_lap_number(laps: pd.DataFrame, driver_number: int) -> int:
    """Return the lap number of a driver's fastest valid lap."""
    driver_laps = laps[(laps["driver_number"] == driver_number) & laps["lap_duration"].notna()]
    if driver_laps.empty:
        raise DataLoaderError(f"Driver #{driver_number} has no completed laps in this session.")
    return int(driver_laps.loc[driver_laps["lap_duration"].idxmin(), "lap_number"])
