"""Pre-fetch a handful of recent races so the deployed demo opens instantly.

OpenF1 has no authentication, but a session's full data (laps, stints,
position, every driver's telemetry) still takes a few seconds to assemble on
first load. This script fetches a small, fixed set of sessions once and
writes them as parquet under ``data/precache/<slug>/``, which
``src/data_loader.py`` reads before ever calling the network. Any session NOT
listed here is simply fetched live from OpenF1 as usual.

Run locally (not on Streamlit Cloud):

    source .venv/bin/activate
    python scripts/precache.py

Re-run any time to refresh/add sessions, then commit the resulting
``data/precache/`` files.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data_loader as dl  # noqa: E402

# (year, substring of the Grand Prix name, session name). Edit this to change
# which sessions ship pre-cached with the app.
SESSIONS_TO_CACHE = [
    (2026, "Las Vegas", "Race"),
    (2026, "São Paulo", "Race"),
    (2026, "Mexico City", "Race"),
]

PRECACHE_ROOT = Path(__file__).resolve().parent.parent / "data" / "precache"


def _slug(year: int, meeting_name: str, session_name: str) -> str:
    return f"{year}_{meeting_name}_{session_name}".lower().replace(" ", "_")


def precache_session(year: int, gp_query: str, session_name: str) -> None:
    print(f"\n=== {year} {gp_query} — {session_name} ===")
    meetings = dl.get_meetings(year)
    matches = meetings[meetings["meeting_name"].str.contains(gp_query, case=False, na=False)]
    if matches.empty:
        print(f"  Skipping: no meeting matching '{gp_query}' in {year}.")
        return
    meeting = matches.iloc[0]

    sessions = dl.get_sessions(int(meeting["meeting_key"]))
    session_matches = sessions[sessions["session_name"] == session_name]
    if session_matches.empty:
        print(f"  Skipping: no '{session_name}' session for {meeting['meeting_name']} {year}.")
        return
    session = session_matches.iloc[0]
    session_key = int(session["session_key"])

    slug = _slug(year, meeting["meeting_name"], session_name)
    out_dir = PRECACHE_ROOT / slug
    out_dir.mkdir(parents=True, exist_ok=True)

    print("  Fetching drivers, laps, stints, pit stops, position, race control...")
    drivers = dl.get_drivers(session_key)
    laps = dl.get_laps(session_key)
    stints = dl.get_stints(session_key)
    pit_stops = dl.get_pit_stops(session_key)
    position = dl.get_position(session_key)
    race_control = dl.get_race_control(session_key)

    drivers.to_parquet(out_dir / "drivers.parquet", index=False)
    laps.to_parquet(out_dir / "laps.parquet", index=False)
    stints.to_parquet(out_dir / "stints.parquet", index=False)
    pit_stops.to_parquet(out_dir / "pit_stops.parquet", index=False)
    position.to_parquet(out_dir / "position.parquet", index=False)
    race_control.to_parquet(out_dir / "race_control.parquet", index=False)

    print(f"  Fetching fastest-lap telemetry for {len(drivers)} drivers...")
    telemetry_frames = []
    for _, driver in drivers.iterrows():
        driver_number = int(driver["driver_number"])
        try:
            lap_number = dl.get_fastest_lap_number(laps, driver_number)
            telemetry = dl.get_lap_telemetry(session_key, driver_number, lap_number)
        except dl.DataLoaderError as exc:
            print(f"    {driver['name_acronym']}: skipped ({exc})")
            continue
        telemetry = telemetry.copy()
        telemetry["driver_number"] = driver_number
        telemetry["lap_number"] = lap_number
        telemetry_frames.append(telemetry)
        time.sleep(0.5)  # stay well under OpenF1's rate limit on a free, shared API

    if telemetry_frames:
        pd.concat(telemetry_frames, ignore_index=True).to_parquet(
            out_dir / "telemetry_fastest.parquet", index=False
        )

    circuit_key = int(meeting["circuit_key"]) if pd.notna(meeting.get("circuit_key")) else None
    if circuit_key is not None:
        corners = dl.get_circuit_corners(circuit_key, year)
        if corners is not None:
            corners.to_parquet(out_dir / "circuit_corners.parquet", index=False)

    meta = {
        "slug": slug,
        "session_key": session_key,
        "year": year,
        "meeting_name": meeting["meeting_name"],
        "session_name": session_name,
        "circuit_key": circuit_key,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"  Done -> data/precache/{slug}/")


def main() -> None:
    PRECACHE_ROOT.mkdir(parents=True, exist_ok=True)
    for year, gp_query, session_name in SESSIONS_TO_CACHE:
        precache_session(year, gp_query, session_name)
        time.sleep(2)  # brief pause between sessions, on top of per-request retry/backoff
    print("\nAll sessions processed. Commit the data/precache/ folder to ship it with the app.")


if __name__ == "__main__":
    main()
