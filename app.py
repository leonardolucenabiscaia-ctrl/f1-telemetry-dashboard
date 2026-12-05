"""F1 Telemetry Dashboard — Streamlit entry point and tab navigation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src import analysis as an
from src import data_loader as dl
from src import plots as pl
from src.utils import format_gap, format_laptime, format_speed, get_driver_colors

st.set_page_config(page_title="F1 Telemetry Dashboard", layout="wide", page_icon="🏎️")


def _driver_row(drivers: pd.DataFrame, acronym: str) -> pd.Series:
    return drivers[drivers["name_acronym"] == acronym].iloc[0]


def _lap_options(laps: pd.DataFrame, driver_number: int) -> list[str]:
    driver_laps = laps[(laps["driver_number"] == driver_number) & laps["lap_duration"].notna()]
    options = ["Fastest lap"] + [str(n) for n in sorted(driver_laps["lap_number"].tolist())]
    return options


def _resolve_lap_number(laps: pd.DataFrame, driver_number: int, selection: str) -> int:
    if selection == "Fastest lap":
        return dl.get_fastest_lap_number(laps, driver_number)
    return int(selection)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _load_lap_telemetry_cached(session_key: int, driver_number: int, lap_number: int) -> pd.DataFrame:
    return dl.get_lap_telemetry(session_key, driver_number, lap_number)


def render_sidebar() -> dict | None:
    """Session + driver selectors shared by every tab. Returns None if blocked on an error."""
    with st.sidebar:
        st.header("Session")
        year = st.selectbox("Year", dl.get_available_seasons())

        try:
            with st.spinner("Loading Grand Prix calendar..."):
                meetings = dl.get_meetings(year)
        except dl.DataLoaderError as exc:
            st.error(str(exc))
            return None

        gp_name = st.selectbox("Grand Prix", meetings["meeting_name"].tolist())
        meeting_key = int(meetings[meetings["meeting_name"] == gp_name].iloc[0]["meeting_key"])

        try:
            with st.spinner("Loading sessions..."):
                sessions = dl.get_sessions(meeting_key)
        except dl.DataLoaderError as exc:
            st.error(str(exc))
            return None

        session_names = sessions["session_name"].tolist()
        default_session_idx = next(
            (i for pref in ("Race", "Qualifying", "Sprint") for i, s in enumerate(session_names) if s == pref),
            0,
        )
        session_name = st.selectbox("Session", session_names, index=default_session_idx)
        session_key = int(sessions[sessions["session_name"] == session_name].iloc[0]["session_key"])

        try:
            with st.spinner("Loading drivers..."):
                drivers = dl.get_drivers(session_key)
            with st.spinner("Loading laps..."):
                laps = dl.get_laps(session_key)
        except dl.DataLoaderError as exc:
            st.error(str(exc))
            return None

        driver_acronyms = drivers["name_acronym"].tolist()
        if len(driver_acronyms) < 2:
            st.error("Not enough driver data available for this session.")
            return None

        # Default to the two drivers with the most valid laps, so the demo
        # doesn't land on a driver who never set a timed lap in this session.
        lap_counts = laps[laps["lap_duration"].notna()].groupby("driver_number").size()
        ranked_numbers = lap_counts.sort_values(ascending=False).index.tolist()
        number_to_acronym = dict(zip(drivers["driver_number"], drivers["name_acronym"]))
        ranked_acronyms = [number_to_acronym[n] for n in ranked_numbers if n in number_to_acronym]
        default1 = ranked_acronyms[0] if ranked_acronyms else driver_acronyms[0]
        default2 = ranked_acronyms[1] if len(ranked_acronyms) > 1 else driver_acronyms[min(1, len(driver_acronyms) - 1)]

        st.header("Drivers")
        driver1_acronym = st.selectbox(
            "Driver 1", driver_acronyms, index=driver_acronyms.index(default1), key="driver1"
        )
        driver2_acronym = st.selectbox(
            "Driver 2", driver_acronyms, index=driver_acronyms.index(default2), key="driver2"
        )

        row1 = _driver_row(drivers, driver1_acronym)
        row2 = _driver_row(drivers, driver2_acronym)

        lap1_selection = st.selectbox(
            f"{driver1_acronym} lap", _lap_options(laps, int(row1["driver_number"])), key="lap1"
        )
        lap2_selection = st.selectbox(
            f"{driver2_acronym} lap", _lap_options(laps, int(row2["driver_number"])), key="lap2"
        )

        st.header("Corner Analysis")
        corner_window_m = st.slider(
            "Corner window (± m)", min_value=50, max_value=300, value=150, step=10, key="corner_window_m"
        )

        meeting_row = meetings[meetings["meeting_name"] == gp_name].iloc[0]

        return {
            "year": year,
            "meeting": meeting_row,
            "session_name": session_name,
            "session_key": session_key,
            "drivers": drivers,
            "laps": laps,
            "driver1": row1,
            "driver2": row2,
            "lap1_selection": lap1_selection,
            "lap2_selection": lap2_selection,
            "corner_window_m": float(corner_window_m),
        }


def _load_comparison_telemetry(ctx: dict) -> tuple | None:
    """Resolve lap numbers and fetch telemetry for the two sidebar-selected drivers.

    Shared by the Lap Comparison and Track Map tabs so a lap is only
    fetched once (subsequent calls hit Streamlit's cache).
    """
    laps = ctx["laps"]
    driver1, driver2 = ctx["driver1"], ctx["driver2"]
    label1, label2 = driver1["name_acronym"], driver2["name_acronym"]
    try:
        lap1 = _resolve_lap_number(laps, int(driver1["driver_number"]), ctx["lap1_selection"])
        lap2 = _resolve_lap_number(laps, int(driver2["driver_number"]), ctx["lap2_selection"])
    except dl.DataLoaderError as exc:
        st.error(str(exc))
        return None
    try:
        with st.spinner(f"Loading telemetry for {label1} (lap {lap1}) and {label2} (lap {lap2})..."):
            tel1 = _load_lap_telemetry_cached(ctx["session_key"], int(driver1["driver_number"]), lap1)
            tel2 = _load_lap_telemetry_cached(ctx["session_key"], int(driver2["driver_number"]), lap2)
    except dl.DataLoaderError as exc:
        st.error(str(exc))
        return None
    return lap1, lap2, tel1, tel2


def render_lap_comparison(ctx: dict) -> None:
    laps = ctx["laps"]
    driver1, driver2 = ctx["driver1"], ctx["driver2"]
    label1, label2 = driver1["name_acronym"], driver2["name_acronym"]
    color1, color2 = get_driver_colors(driver1["team_colour"], driver2["team_colour"])

    loaded = _load_comparison_telemetry(ctx)
    if loaded is None:
        return
    lap1, lap2, tel1, tel2 = loaded

    lap_time1 = laps[(laps["driver_number"] == driver1["driver_number"]) & (laps["lap_number"] == lap1)][
        "lap_duration"
    ].iloc[0]
    lap_time2 = laps[(laps["driver_number"] == driver2["driver_number"]) & (laps["lap_number"] == lap2)][
        "lap_duration"
    ].iloc[0]
    summary1 = an.compute_lap_summary(tel1, lap_time1)
    summary2 = an.compute_lap_summary(tel2, lap_time2)

    cols = st.columns(6)
    cols[0].metric(f"{label1} lap time", format_laptime(lap_time1))
    cols[1].metric(f"{label2} lap time", format_laptime(lap_time2))
    gap = (lap_time2 - lap_time1) if pd.notna(lap_time1) and pd.notna(lap_time2) else None
    cols[2].metric(f"Gap ({label2} vs {label1})", format_gap(gap) if gap is not None else "N/A")
    cols[3].metric(f"{label1} top speed", format_speed(summary1.top_speed_kmh))
    cols[4].metric(f"{label2} top speed", format_speed(summary2.top_speed_kmh))
    cols[5].metric(
        "Min corner speed",
        f"{format_speed(summary1.min_corner_speed_kmh)} / {format_speed(summary2.min_corner_speed_kmh)}",
    )

    delta = an.compute_delta_time(tel1, tel2)
    if delta.empty:
        st.warning("Could not compute a delta time comparison for these laps.")
    else:
        st.plotly_chart(pl.plot_delta_time(delta, label1, label2), width="stretch")

    st.plotly_chart(
        pl.plot_telemetry_comparison(tel1, tel2, label1, label2, color1, color2),
        width="stretch",
    )


def _resolve_corners(ctx: dict, reference_telemetry: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Official MultiViewer corners (with a lap-distance column attached) when
    available, else algorithmically detected ones. Never raises."""
    meeting = ctx["meeting"]
    corners = None
    if pd.notna(meeting.get("circuit_key")):
        corners = dl.get_circuit_corners(int(meeting["circuit_key"]), ctx["year"])
    if corners is None or corners.empty:
        corners = an.detect_corners_from_speed(reference_telemetry)
        source = "algorithmically detected (official data unavailable for this circuit/year)"
    else:
        corners = an.locate_corners_on_distance(corners, reference_telemetry)
        source = "official numbering (MultiViewer circuit reference)"
    return corners, source


def render_track_map(ctx: dict) -> None:
    driver1, driver2 = ctx["driver1"], ctx["driver2"]
    label1, label2 = driver1["name_acronym"], driver2["name_acronym"]
    color1, color2 = get_driver_colors(driver1["team_colour"], driver2["team_colour"])

    loaded = _load_comparison_telemetry(ctx)
    if loaded is None:
        return
    _, _, tel1, tel2 = loaded

    col_a, col_b = st.columns([1, 1])
    color_by = col_a.radio("Color track by", ["Speed", "Gear", "Throttle/Brake"], horizontal=True)
    reference_label = col_b.radio("Reference lap for coloring", [label1, label2], horizontal=True)
    reference_telemetry = tel1 if reference_label == label1 else tel2

    corners, corner_source = _resolve_corners(ctx, reference_telemetry)

    st.caption(f"Corner numbers: {corner_source}.")
    track_fig = pl.plot_track_map(reference_telemetry, color_by=color_by)
    pl.plot_corner_markers(track_fig, corners)
    st.plotly_chart(track_fig, width="stretch")

    st.subheader("Sector dominance")
    st.caption(f"Fastest of {label1} / {label2} through each mini-sector of the lap.")
    dominance = an.compute_sector_dominance({label1: tel1, label2: tel2}, n_segments=40)
    if dominance.empty or dominance["fastest_driver"].isna().all():
        st.warning("Not enough overlapping telemetry to compute sector dominance.")
    else:
        driver_colors = {label1: color1, label2: color2}
        st.plotly_chart(
            pl.plot_dominance_map(reference_telemetry, dominance, driver_colors), width="stretch"
        )


def _best_driver_for_team(drivers: pd.DataFrame, laps: pd.DataFrame, team_name: str) -> pd.Series:
    """The driver with the fastest valid lap for a given team in this session."""
    team_drivers = drivers[drivers["team_name"] == team_name]
    best_time, best_number = np.inf, None
    for number in team_drivers["driver_number"]:
        driver_laps = laps[(laps["driver_number"] == number) & laps["lap_duration"].notna()]
        if driver_laps.empty:
            continue
        fastest = driver_laps["lap_duration"].min()
        if fastest < best_time:
            best_time, best_number = fastest, number
    if best_number is None:
        raise dl.DataLoaderError(f"No completed laps for any {team_name} driver in this session.")
    return team_drivers[team_drivers["driver_number"] == best_number].iloc[0]


def _load_team_comparison_telemetry(ctx: dict) -> tuple | None:
    """Team-mode equivalent of ``_load_comparison_telemetry``: lets the user
    pick two teams and compares each team's fastest driver's fastest lap."""
    drivers, laps = ctx["drivers"], ctx["laps"]
    team_names = sorted(drivers["team_name"].dropna().unique().tolist())
    if len(team_names) < 2:
        st.warning("Not enough team data to compare by team.")
        return None

    col_a, col_b = st.columns(2)
    team_a = col_a.selectbox("Team A", team_names, index=0, key="corner_team_a")
    team_b = col_b.selectbox("Team B", team_names, index=min(1, len(team_names) - 1), key="corner_team_b")

    try:
        row_a = _best_driver_for_team(drivers, laps, team_a)
        row_b = _best_driver_for_team(drivers, laps, team_b)
        lap_a = dl.get_fastest_lap_number(laps, int(row_a["driver_number"]))
        lap_b = dl.get_fastest_lap_number(laps, int(row_b["driver_number"]))
        with st.spinner(f"Loading telemetry for {row_a['name_acronym']} and {row_b['name_acronym']}..."):
            tel_a = _load_lap_telemetry_cached(ctx["session_key"], int(row_a["driver_number"]), lap_a)
            tel_b = _load_lap_telemetry_cached(ctx["session_key"], int(row_b["driver_number"]), lap_b)
    except dl.DataLoaderError as exc:
        st.error(str(exc))
        return None

    return row_a, row_b, tel_a, tel_b


def render_corner_analysis(ctx: dict) -> None:
    window_m = ctx["corner_window_m"]
    use_team_mode = st.checkbox("Compare best driver of each team instead", key="corner_team_mode")

    if use_team_mode:
        loaded = _load_team_comparison_telemetry(ctx)
        if loaded is None:
            return
        row1, row2, tel1, tel2 = loaded
        label1, label2 = row1["name_acronym"], row2["name_acronym"]
        color1, color2 = get_driver_colors(row1["team_colour"], row2["team_colour"])
    else:
        driver1, driver2 = ctx["driver1"], ctx["driver2"]
        label1, label2 = driver1["name_acronym"], driver2["name_acronym"]
        color1, color2 = get_driver_colors(driver1["team_colour"], driver2["team_colour"])
        loaded = _load_comparison_telemetry(ctx)
        if loaded is None:
            return
        _, _, tel1, tel2 = loaded

    corners, corner_source = _resolve_corners(ctx, tel1)
    if corners.empty:
        st.warning("No corner data could be determined for this circuit/lap.")
        return

    st.caption(f"Corner numbers: {corner_source}. Analysis window: ±{window_m:.0f} m around each corner.")

    corner_options = [f"Turn {int(n)}" for n in corners["number"]]
    default_idx = 0
    clicked_number = st.session_state.get("_corner_clicked_number")
    if clicked_number is not None and f"Turn {clicked_number}" in corner_options:
        default_idx = corner_options.index(f"Turn {clicked_number}")
    selected_label = st.selectbox("Corner", corner_options, index=default_idx, key="corner_select")
    selected_number = int(selected_label.replace("Turn ", ""))
    corner_distance = float(corners.loc[corners["number"] == selected_number, "distance"].iloc[0])

    comparison = an.compare_corner(tel1, tel2, selected_number, corner_distance, window_m)
    if not (comparison.metrics_a.valid and comparison.metrics_b.valid):
        st.warning(
            f"Turn {selected_number}'s ±{window_m:.0f} m window isn't fully covered by telemetry for this lap "
            "(most often because the corner sits right at the start/finish line, or the lap has a telemetry "
            "gap). Try a smaller window or a different corner/lap."
        )
    else:
        st.plotly_chart(
            pl.plot_corner_zoom(tel1, tel2, corner_distance, window_m, label1, label2, color1, color2),
            width="stretch",
        )
        st.info(an.generate_corner_insight(comparison, label1, label2))

        m1, m2 = comparison.metrics_a, comparison.metrics_b

        def _fmt_m(value: float) -> str:
            return f"{value:.0f} m" if np.isfinite(value) else "N/A"

        col1, col2 = st.columns(2)
        for col, label, metrics in ((col1, label1, m1), (col2, label2, m2)):
            with col:
                st.markdown(f"**{label}**")
                st.metric("Entry speed", format_speed(metrics.entry_speed_kmh))
                st.metric("Braking point (before corner)", _fmt_m(metrics.braking_distance_m))
                st.metric("Apex speed", format_speed(metrics.apex_speed_kmh))
                st.metric("Full throttle (after corner)", _fmt_m(metrics.throttle_full_offset_m))
                st.metric("Exit speed", format_speed(metrics.exit_speed_kmh))

    st.subheader("Which driver gains time in each corner")
    summary = an.build_corner_summary_table(corners, tel1, tel2, label1, label2, window_m)
    valid_summary = summary[summary["valid"]]
    if valid_summary.empty:
        st.warning("Not enough valid corner windows to build the dominance map.")
    else:
        corner_results = valid_summary.merge(corners[["number", "x", "y"]], left_on="Corner", right_on="number")
        corner_results["winner"] = np.where(
            corner_results["Delta (s)"] > 0, label1, np.where(corner_results["Delta (s)"] < 0, label2, "Even")
        )
        driver_colors = {label1: color1, label2: color2, "Even": "#808080"}
        dominance_fig = pl.plot_corner_dominance_track(tel1, corner_results, driver_colors)
        selection_state = st.plotly_chart(
            dominance_fig, width="stretch", on_select="rerun", key="corner_dominance_map"
        )
        points = (selection_state or {}).get("selection", {}).get("points", [])
        if points:
            customdata = points[0].get("customdata")
            if customdata:
                clicked = int(customdata[0])
                if clicked != st.session_state.get("_corner_clicked_number"):
                    st.session_state["_corner_clicked_number"] = clicked
                    st.rerun()

    st.subheader("Corner summary")
    st.caption("Click a column header to sort.")
    st.dataframe(summary.drop(columns=["valid"]), width="stretch", hide_index=True)

    with st.expander("How these metrics are calculated", expanded=False):
        st.markdown(
            "- **Entry / exit speed** — speed at the start/end of the ± window around the corner.\n"
            "- **Braking point** — distance before the corner where the brake first engages. OpenF1's brake "
            "channel (like FastF1's) is effectively on/off, not a pressure value, so this is a single "
            "on-point rather than a brake-pressure curve.\n"
            "- **Apex** — the minimum-speed point inside the window.\n"
            "- **Full throttle** — distance after the corner where throttle first reaches 100%.\n"
            "- **Delta** — time to cross the whole window, second driver minus first — positive means the "
            "first driver is faster through this corner.\n"
            "- A corner is skipped, with a warning, rather than estimated, when its window isn't fully "
            "covered by telemetry — most commonly a corner sitting right at the start/finish line."
        )


def render_race_strategy(ctx: dict) -> None:
    session_key = ctx["session_key"]
    drivers = ctx["drivers"]
    laps = ctx["laps"]

    try:
        with st.spinner("Loading stints, pit stops and position data..."):
            stints = dl.get_stints(session_key)
            pits = dl.get_pit_stops(session_key)
            position = dl.get_position(session_key)
            race_control = dl.get_race_control(session_key)
    except dl.DataLoaderError as exc:
        st.error(str(exc))
        return

    number_to_label = dict(zip(drivers["driver_number"], drivers["name_acronym"]))
    number_to_color = dict(zip(drivers["driver_number"], drivers["team_colour"]))

    laps_with_position = an.merge_position_at_lap_end(laps, position)
    final_position = laps_with_position.sort_values("lap_number").groupby("driver_number")["position"].last()
    driver_order = final_position.sort_values().index.tolist()
    for number in drivers["driver_number"]:
        if number not in driver_order:
            driver_order.append(number)

    st.subheader("Tyre stints")
    if stints.empty:
        st.info("No tyre stint data published for this session.")
    else:
        st.plotly_chart(pl.plot_tyre_stints(stints, driver_order, number_to_label), width="stretch")

    st.subheader("Lap times")
    col_a, col_b = st.columns([2, 1])
    selected_label = col_a.selectbox("Driver", drivers["name_acronym"].tolist(), key="strategy_driver")
    show_filtered = col_b.toggle("Hide pit / caution laps", value=True)
    selected_number = int(drivers[drivers["name_acronym"] == selected_label].iloc[0]["driver_number"])
    flagged_laps = an.flag_pit_and_caution_laps(laps, pits, race_control)
    driver_laps = flagged_laps[flagged_laps["driver_number"] == selected_number]
    if driver_laps["lap_duration"].notna().sum() == 0:
        st.warning(f"{selected_label} has no valid lap times in this session.")
    else:
        st.plotly_chart(
            pl.plot_lap_times(
                driver_laps, selected_label, number_to_color.get(selected_number, "#808080"), show_filtered
            ),
            width="stretch",
        )

    st.subheader("Pit stops")
    pit_table = an.build_pit_stop_summary(pits, stints)
    if pit_table.empty:
        st.info("No pit stop data published for this session.")
    else:
        pit_table = pit_table.copy()
        pit_table["Driver"] = pit_table["driver_number"].map(number_to_label)
        pit_table["pit_duration"] = pit_table["pit_duration"].apply(
            lambda v: f"{v:.1f}" if pd.notna(v) else "N/A"
        )
        pit_table["new_compound"] = pit_table["new_compound"].fillna("Unknown")
        display_table = pit_table[["Driver", "lap_number", "pit_duration", "new_compound"]].rename(
            columns={"lap_number": "Lap", "pit_duration": "Duration (s)", "new_compound": "New compound"}
        )
        st.dataframe(display_table, width="stretch", hide_index=True)

    st.subheader("Race position")
    if laps_with_position["position"].notna().any():
        st.plotly_chart(
            pl.plot_position(laps_with_position, number_to_label, number_to_color), width="stretch"
        )
    else:
        st.info("No position data published for this session.")


def render_tyre_degradation(ctx: dict) -> None:
    session_key = ctx["session_key"]
    drivers = ctx["drivers"]
    laps = ctx["laps"]

    try:
        with st.spinner("Loading stints and pit/caution data..."):
            stints = dl.get_stints(session_key)
            pits = dl.get_pit_stops(session_key)
            race_control = dl.get_race_control(session_key)
    except dl.DataLoaderError as exc:
        st.error(str(exc))
        return

    if stints.empty:
        st.info("No tyre stint data published for this session.")
        return

    col_a, col_b = st.columns([2, 1])
    selected_label = col_a.selectbox("Driver", drivers["name_acronym"].tolist(), key="degradation_driver")
    fuel_correction = col_b.slider(
        "Fuel-effect correction (s/lap)", min_value=0.0, max_value=0.15, value=0.06, step=0.005
    )
    selected_number = int(drivers[drivers["name_acronym"] == selected_label].iloc[0]["driver_number"])

    with st.expander("Why correct for fuel?", expanded=False):
        st.markdown(
            "Lap times naturally get faster through a race as the car burns fuel and gets lighter — "
            "left uncorrected, that trend can look like tyres are *improving*, which isn't physically "
            "real. This assumes a car gains a constant "
            f"**{fuel_correction:.3f}s per lap** purely from fuel burn (a simple linear approximation, "
            "not a physical fuel model: roughly 1.5-2 kg of fuel burned per lap, and each 10 kg of fuel "
            "costs around 0.03-0.04s/lap, per commonly cited F1 rules-of-thumb) and adds that time back "
            "onto each lap before fitting the degradation line below, so the fitted slope isolates tyre "
            "wear rather than fuel load."
        )

    driver_stints = stints[stints["driver_number"] == selected_number]
    driver_laps = laps[laps["driver_number"] == selected_number]
    flagged = an.flag_pit_and_caution_laps(driver_laps, pits, race_control)
    attached = an.attach_tyre_age(flagged, driver_stints)
    clean = attached[~(attached["is_pit_lap"] | attached["is_caution_lap"])].dropna(subset=["stint_number"])

    stints_with_fit = []
    for stint_number, stint_laps in clean.groupby("stint_number"):
        result = an.compute_tyre_degradation(stint_laps, fuel_correction_s_per_lap=fuel_correction)
        if len(result.tyre_age) == 0:
            continue
        stints_with_fit.append(
            {
                "stint_number": int(stint_number),
                "compound": stint_laps["compound"].iloc[0],
                "tyre_age": result.tyre_age,
                "corrected_lap_time": result.corrected_lap_time_s,
                "slope": result.slope_s_per_lap,
                "intercept": result.intercept_s,
                "r_squared": result.r_squared,
            }
        )

    if not stints_with_fit:
        st.warning(f"Not enough clean laps to fit a degradation trend for {selected_label}.")
        return

    st.plotly_chart(pl.plot_tyre_degradation(stints_with_fit, selected_label), width="stretch")
    st.caption(
        "A linear fit is a simplification: the first lap or two of a stint can still be skewed by "
        "traffic, a standing start or cold tyres/brakes, which this model doesn't separate from "
        "genuine tyre wear — that effect is easiest to spot as an outlier at the left edge of a stint."
    )

    summary = pd.DataFrame(
        [
            {
                "Stint": s["stint_number"],
                "Compound": s["compound"],
                "Laps used": len(s["tyre_age"]),
                "Degradation (s/lap)": f"{s['slope']:.3f}" if np.isfinite(s["slope"]) else "N/A",
                "Fit quality (R²)": f"{s['r_squared']:.2f}" if np.isfinite(s["r_squared"]) else "N/A",
            }
            for s in stints_with_fit
        ]
    )
    st.dataframe(summary, width="stretch", hide_index=True)


def main() -> None:
    st.title("🏎️ F1 Telemetry Dashboard")
    st.caption(
        "Real Formula 1 session data via the free OpenF1 API — lap comparison, track dominance, "
        "race strategy, tyre degradation and corner-by-corner analysis."
    )

    ctx = render_sidebar()
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Lap Comparison", "Track Map", "Race Strategy", "Tyre Degradation", "Corner Analysis"]
    )

    if ctx is None:
        with tab1:
            st.warning("Fix the session selection in the sidebar to continue.")
        return

    with tab1:
        render_lap_comparison(ctx)
    with tab2:
        render_track_map(ctx)
    with tab3:
        render_race_strategy(ctx)
    with tab4:
        render_tyre_degradation(ctx)
    with tab5:
        render_corner_analysis(ctx)


if __name__ == "__main__":
    main()
