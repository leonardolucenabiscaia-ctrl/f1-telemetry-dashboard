"""Pure analysis functions: no Streamlit, no network calls.

Every function here takes plain pandas/numpy data in and returns plain data
out, which is what makes them straightforward to unit test (see
``tests/test_analysis.py``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

TELEMETRY_COLUMNS = ["Speed", "Throttle", "Brake", "Gear", "RPM"]


def compute_distance_from_speed(time_s: np.ndarray, speed_kmh: np.ndarray) -> np.ndarray:
    """Integrate speed over time to get cumulative track distance in meters.

    OpenF1 telemetry has a speed channel but no distance channel, so
    distance is derived via trapezoidal integration: at constant sampling
    error, this is far more accurate than a left/right-rectangle sum.
    """
    time_s = np.asarray(time_s, dtype=float)
    speed_ms = np.clip(np.asarray(speed_kmh, dtype=float), 0, None) / 3.6
    if len(time_s) == 0:
        return np.array([])
    dt = np.diff(time_s)
    avg_speed = (speed_ms[:-1] + speed_ms[1:]) / 2
    segment_distance = np.clip(avg_speed * dt, 0, None)
    return np.concatenate([[0.0], np.cumsum(segment_distance)])


def _monotonic_distance(distance: np.ndarray) -> np.ndarray:
    """Force a distance trace to be strictly increasing so it can be used as
    an interpolation axis (a stationary car would otherwise repeat values)."""
    distance = np.maximum.accumulate(np.asarray(distance, dtype=float))
    epsilon = np.arange(len(distance)) * 1e-6
    return distance + epsilon


def interpolate_on_distance(
    telemetry: pd.DataFrame, distance_grid: np.ndarray, columns: list[str]
) -> pd.DataFrame:
    """Resample telemetry channels onto a shared distance grid.

    This is what makes a two-driver comparison correct: raw samples are
    taken at different distances (even different sample counts), so every
    channel is linearly interpolated against a common ``Distance`` axis
    before it is compared or plotted.
    """
    if telemetry.empty:
        return pd.DataFrame({"Distance": distance_grid, **{c: np.nan for c in columns}})
    source_distance = _monotonic_distance(telemetry["Distance"].to_numpy())
    result = {"Distance": distance_grid}
    for col in columns:
        result[col] = np.interp(
            distance_grid, source_distance, telemetry[col].to_numpy(), left=np.nan, right=np.nan
        )
    return pd.DataFrame(result)


def compute_delta_time(
    telemetry_a: pd.DataFrame, telemetry_b: pd.DataFrame, grid_step_m: float = 5.0
) -> pd.DataFrame:
    """Cumulative time delta between two laps as a function of distance.

    At each distance point, ``delta = time_b - time_a``: a positive delta
    means driver B has taken longer to reach that point and is therefore
    behind driver A at that point on track.
    """
    if telemetry_a.empty or telemetry_b.empty:
        return pd.DataFrame(columns=["Distance", "Delta"])
    max_distance = min(telemetry_a["Distance"].max(), telemetry_b["Distance"].max())
    if max_distance <= 0:
        return pd.DataFrame(columns=["Distance", "Delta"])
    grid = np.arange(0, max_distance, grid_step_m)
    resampled_a = interpolate_on_distance(telemetry_a, grid, ["Time"])
    resampled_b = interpolate_on_distance(telemetry_b, grid, ["Time"])
    delta = resampled_b["Time"].to_numpy() - resampled_a["Time"].to_numpy()
    return pd.DataFrame({"Distance": grid, "Delta": delta})


@dataclass
class LapSummary:
    lap_time_s: float
    top_speed_kmh: float
    min_corner_speed_kmh: float


def compute_lap_summary(telemetry: pd.DataFrame, lap_time_s: float, edge_buffer_m: float = 50.0) -> LapSummary:
    """Top speed and an approximate minimum corner speed for one lap.

    The first/last ``edge_buffer_m`` meters are excluded from the corner-speed
    search so standing starts / pit-lane creep near the start-finish line
    don't get mistaken for a slow corner.
    """
    if telemetry.empty:
        return LapSummary(lap_time_s, np.nan, np.nan)
    top_speed = float(telemetry["Speed"].max())
    inner = telemetry[
        (telemetry["Distance"] >= edge_buffer_m) & (telemetry["Distance"] <= telemetry["Distance"].max() - edge_buffer_m)
    ]
    inner = inner if not inner.empty else telemetry
    min_corner_speed = float(inner["Speed"].min())
    return LapSummary(lap_time_s, top_speed, min_corner_speed)


def flag_pit_and_caution_laps(
    laps: pd.DataFrame, pit_stops: pd.DataFrame, race_control: pd.DataFrame
) -> pd.DataFrame:
    """Add ``is_pit_lap`` and ``is_caution_lap`` boolean columns to a laps frame.

    A lap is a "pit lap" if it is the recorded out-lap (``is_pit_out_lap``)
    or the lap on which a pit stop was logged (the in-lap). A lap is under
    caution if it overlaps a safety-car/VSC/yellow-flag time window (see
    ``_build_caution_intervals``).
    """
    laps = laps.copy()
    laps["is_pit_lap"] = laps.get("is_pit_out_lap", False).fillna(False)
    if not pit_stops.empty:
        pit_laps = set(zip(pit_stops["driver_number"], pit_stops["lap_number"]))
        laps["is_pit_lap"] = laps["is_pit_lap"] | laps.apply(
            lambda r: (r["driver_number"], r["lap_number"]) in pit_laps, axis=1
        )

    laps["is_caution_lap"] = False
    intervals = _build_caution_intervals(race_control)
    if not intervals:
        return laps

    laps["lap_end"] = laps["date_start"] + pd.to_timedelta(laps["lap_duration"].fillna(0), unit="s")
    valid = laps["date_start"].notna() & laps["lap_duration"].notna()
    for start, end in intervals:
        overlap = valid & (laps["date_start"] <= end) & (laps["lap_end"] >= start)
        laps.loc[overlap, "is_caution_lap"] = True
    return laps.drop(columns=["lap_end"])


def _build_caution_intervals(race_control: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Derive [start, end) time windows where a safety car/VSC/yellow flag was active.

    OpenF1 reports safety car and VSC periods as ``category == "SafetyCar"``
    messages ("VSC DEPLOYED" / "VSC ENDING", or the full safety car
    equivalents) with no ``flag`` value, while plain yellow flags *do* set
    ``flag``. Both are swept chronologically into caution windows here,
    since neither alone covers every caution period in practice.
    """
    if race_control.empty:
        return []
    events = []
    if "category" in race_control.columns:
        safety_car = race_control[race_control["category"] == "SafetyCar"]
        for _, row in safety_car.iterrows():
            message = str(row.get("message") or "").upper()
            if "DEPLOYED" in message:
                events.append((row["date"], True))
            elif "ENDING" in message or "CLEAR" in message:
                events.append((row["date"], False))
    if "flag" in race_control.columns:
        flagged = race_control[race_control["flag"].notna()]
        for _, row in flagged.iterrows():
            flag = str(row["flag"]).upper()
            if flag in {"YELLOW", "DOUBLE YELLOW", "SAFETY CAR", "RED"}:
                events.append((row["date"], True))
            elif flag in {"CLEAR", "GREEN"}:
                events.append((row["date"], False))

    events = sorted((e for e in events if pd.notna(e[0])), key=lambda e: e[0])
    intervals: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    active_since = None
    for timestamp, is_start in events:
        if is_start and active_since is None:
            active_since = timestamp
        elif not is_start and active_since is not None:
            intervals.append((active_since, timestamp))
            active_since = None
    return intervals


def linear_regression(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Ordinary least-squares fit. Returns (slope, intercept, r_squared)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    if len(x) < 2:
        return np.nan, np.nan, np.nan
    slope, intercept = np.polyfit(x, y, 1)
    predicted = slope * x + intercept
    ss_res = np.sum((y - predicted) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return float(slope), float(intercept), float(r_squared)


@dataclass
class DegradationResult:
    slope_s_per_lap: float
    intercept_s: float
    r_squared: float
    tyre_age: np.ndarray
    corrected_lap_time_s: np.ndarray


def compute_tyre_degradation(
    stint_laps: pd.DataFrame, fuel_correction_s_per_lap: float = 0.0
) -> DegradationResult:
    """Fit a per-stint linear degradation trend: seconds lost per lap of tyre age.

    ``fuel_correction_s_per_lap`` adds back the time a lap "gained" purely
    from burning fuel since the start of the race (``fuel_correction_s_per_lap
    * lap_number``), so the fitted slope isolates tyre wear from the fact
    that a lighter car is naturally faster later in the race. This is a
    simple linear approximation of fuel effect, not a physical fuel model.
    """
    valid = stint_laps.dropna(subset=["lap_duration", "tyre_age", "lap_number"])
    if len(valid) < 2:
        return DegradationResult(np.nan, np.nan, np.nan, np.array([]), np.array([]))
    corrected = valid["lap_duration"].to_numpy() + fuel_correction_s_per_lap * valid["lap_number"].to_numpy()
    slope, intercept, r_squared = linear_regression(valid["tyre_age"].to_numpy(), corrected)
    return DegradationResult(slope, intercept, r_squared, valid["tyre_age"].to_numpy(), corrected)


def compute_sector_dominance(
    telemetry_by_driver: dict[str, pd.DataFrame], n_segments: int = 30
) -> pd.DataFrame:
    """Split the lap distance into mini-sectors and find the fastest driver in each.

    "Fastest" means the smallest elapsed time to cross the mini-sector
    (``Time`` at the segment's end minus ``Time`` at its start), which is a
    fairer comparison than average speed when segments contain braking zones.
    """
    valid = {d: t for d, t in telemetry_by_driver.items() if not t.empty}
    if len(valid) < 2:
        return pd.DataFrame(columns=["segment_id", "distance_start", "distance_end", "fastest_driver"])

    max_distance = min(t["Distance"].max() for t in valid.values())
    edges = np.linspace(0, max_distance, n_segments + 1)

    crossing_times = {}
    for driver, telemetry in valid.items():
        resampled = interpolate_on_distance(telemetry, edges, ["Time"])
        crossing_times[driver] = resampled["Time"].to_numpy()

    rows = []
    for i in range(n_segments):
        best_driver, best_time = None, np.inf
        for driver, times in crossing_times.items():
            segment_time = times[i + 1] - times[i]
            if np.isfinite(segment_time) and segment_time < best_time:
                best_driver, best_time = driver, segment_time
        rows.append(
            {
                "segment_id": i,
                "distance_start": edges[i],
                "distance_end": edges[i + 1],
                "fastest_driver": best_driver,
            }
        )
    return pd.DataFrame(rows)


def detect_corners_from_speed(
    reference_telemetry: pd.DataFrame, min_gap_m: float = 100.0, resample_step_m: float = 5.0
) -> pd.DataFrame:
    """Algorithmically number corners as local minima of the speed trace.

    Used as a fallback when the official MultiViewer corner list is
    unavailable for a circuit/year. Numbers are assigned in distance order
    starting from 1, so they approximate (but are not guaranteed to exactly
    match) the official corner numbering.
    """
    if reference_telemetry.empty:
        return pd.DataFrame(columns=["number", "distance", "x", "y"])
    max_distance = reference_telemetry["Distance"].max()
    grid = np.arange(0, max_distance, resample_step_m)
    resampled = interpolate_on_distance(reference_telemetry, grid, ["Speed", "X", "Y"])
    min_gap_samples = max(1, int(min_gap_m / resample_step_m))
    peak_idx, _ = find_peaks(-resampled["Speed"].to_numpy(), distance=min_gap_samples)
    corners = resampled.iloc[peak_idx].reset_index(drop=True)
    corners.insert(0, "number", range(1, len(corners) + 1))
    return corners.rename(columns={"Distance": "distance", "X": "x", "Y": "y"})[["number", "distance", "x", "y"]]


def build_pit_stop_summary(pit_stops: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """One row per pit stop: driver, lap, stop duration and the compound fitted.

    Built from stint *transitions* (every stint after a driver's first one
    implies a pit stop), not from the ``pit`` endpoint directly: OpenF1's
    ``pit.lap_number`` is inconsistently one lap off from the next stint's
    ``lap_start`` across sessions, so matching on it directly silently drops
    or mislabels stops. The pit-lap number is instead derived from the stint
    boundary itself (reliable); ``pit_duration`` is then a best-effort lookup
    against the ``pit`` endpoint, tried at both plausible lap numbers.
    """
    columns = ["driver_number", "lap_number", "pit_duration", "new_compound"]
    if stints.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for driver, driver_stints in stints.groupby("driver_number"):
        driver_stints = driver_stints.sort_values("stint_number")
        driver_pits = pit_stops[pit_stops["driver_number"] == driver] if not pit_stops.empty else pit_stops
        for _, stint in driver_stints.iloc[1:].iterrows():
            pit_lap = int(stint["lap_start"]) - 1
            duration = np.nan
            if driver_pits is not None and not driver_pits.empty:
                match = driver_pits[driver_pits["lap_number"].isin([pit_lap, pit_lap + 1])]
                if not match.empty:
                    duration = match["pit_duration"].iloc[0]
            rows.append(
                {
                    "driver_number": driver,
                    "lap_number": pit_lap,
                    "pit_duration": duration,
                    "new_compound": stint["compound"],
                }
            )
    return pd.DataFrame(rows, columns=columns).sort_values(["lap_number", "driver_number"]).reset_index(drop=True)


def attach_tyre_age(laps: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """Attach ``stint_number``, ``compound`` and ``tyre_age`` to each lap.

    ``tyre_age`` is the stint's starting age plus laps completed since the
    stint began, derived from each stint's ``[lap_start, lap_end]`` range.
    """
    laps = laps.copy()
    laps["stint_number"] = np.nan
    laps["compound"] = None
    laps["tyre_age"] = np.nan
    for _, stint in stints.iterrows():
        mask = (
            (laps["driver_number"] == stint["driver_number"])
            & (laps["lap_number"] >= stint["lap_start"])
            & (laps["lap_number"] <= stint["lap_end"])
        )
        laps.loc[mask, "stint_number"] = stint["stint_number"]
        laps.loc[mask, "compound"] = stint["compound"]
        laps.loc[mask, "tyre_age"] = stint["tyre_age_at_start"] + (laps.loc[mask, "lap_number"] - stint["lap_start"])
    return laps


def merge_position_at_lap_end(laps: pd.DataFrame, position: pd.DataFrame) -> pd.DataFrame:
    """Attach the race position held at the end of each lap.

    Position updates arrive as a sparse time series; this takes the most
    recent known position at or before each lap's end time (an "as-of" join).
    """
    laps = laps.copy()
    laps["position"] = np.nan
    if position.empty:
        return laps
    laps["lap_end"] = laps["date_start"] + pd.to_timedelta(laps["lap_duration"].fillna(0), unit="s")
    for driver, driver_laps in laps.groupby("driver_number"):
        driver_position = position[position["driver_number"] == driver].sort_values("date")
        if driver_position.empty:
            continue
        # Keep the original index as a plain column; drop the placeholder
        # "position" column first so it doesn't clash with the one being joined in.
        # Laps with no recorded start time (e.g. a missed formation lap) can't
        # be matched and are dropped here; merge_asof requires non-null keys.
        ordered = (
            driver_laps.drop(columns=["position"])
            .dropna(subset=["lap_end"])
            .sort_values("lap_end")
            .reset_index()
        )
        if ordered.empty:
            continue
        merged = pd.merge_asof(
            ordered,
            driver_position[["date", "position"]],
            left_on="lap_end",
            right_on="date",
            direction="backward",
        )
        laps.loc[merged["index"], "position"] = merged["position"].to_numpy()
    return laps.drop(columns=["lap_end"])


# --- Corner Analysis ---------------------------------------------------
#
# A corner's (x, y) position (from the MultiViewer circuit reference, or
# from algorithmic detection) doesn't come with a matching lap-distance
# value in the same units our telemetry uses, so ``locate_corners_on_distance``
# finds it by nearest-neighbour match against a reference lap's telemetry —
# safe because that telemetry's (X, Y) was already confirmed to line up with
# the circuit reference's coordinates (see the Track Map tab).


def locate_corners_on_distance(corners: pd.DataFrame, reference_telemetry: pd.DataFrame) -> pd.DataFrame:
    """Attach a ``distance`` (meters along the lap) column to a corners frame.

    For each corner, the closest point on ``reference_telemetry`` by (X, Y)
    gives that corner's distance along the lap.
    """
    corners = corners.copy()
    # A handful of samples can have no (X, Y) fix (e.g. a telemetry merge
    # that found no location sample within tolerance); left in, a single NaN
    # silently wins every argmin search below since any comparison against
    # NaN is False, corrupting the match for every corner.
    reference_telemetry = reference_telemetry.dropna(subset=["X", "Y"])
    if reference_telemetry.empty or corners.empty:
        corners["distance"] = np.nan
        return corners
    tel_x = reference_telemetry["X"].to_numpy()
    tel_y = reference_telemetry["Y"].to_numpy()
    tel_distance = reference_telemetry["Distance"].to_numpy()
    distances = []
    for _, corner in corners.iterrows():
        sq_dist = (tel_x - corner["x"]) ** 2 + (tel_y - corner["y"]) ** 2
        distances.append(tel_distance[int(np.argmin(sq_dist))])
    corners["distance"] = distances
    return corners.sort_values("distance").reset_index(drop=True)


@dataclass
class CornerMetrics:
    """Per-driver metrics for one corner. ``valid`` is False (all other
    fields NaN) when the analysis window isn't fully covered by telemetry —
    callers should show a friendly warning instead of plotting these."""

    corner_number: int
    valid: bool
    window_start_m: float = float("nan")
    window_end_m: float = float("nan")
    entry_speed_kmh: float = float("nan")
    braking_distance_m: float = float("nan")
    apex_speed_kmh: float = float("nan")
    apex_distance_m: float = float("nan")
    throttle_on_offset_m: float = float("nan")
    throttle_full_offset_m: float = float("nan")
    exit_speed_kmh: float = float("nan")
    window_time_s: float = float("nan")


def compute_corner_metrics(
    telemetry: pd.DataFrame,
    corner_number: int,
    corner_distance: float,
    window_m: float = 150.0,
    throttle_threshold: float = 20.0,
    grid_step_m: float = 1.0,
) -> CornerMetrics:
    """Entry/braking/apex/throttle-pickup/exit metrics within a corner window.

    The window is ``[corner_distance - window_m, corner_distance + window_m]``,
    clipped to whatever the lap's telemetry actually covers — if that leaves
    no usable window (e.g. a corner right at the start/finish line, or
    missing telemetry), ``valid=False`` is returned rather than raising.
    Braking is detected as the first point before the corner where
    ``Brake`` is nonzero (OpenF1's brake channel is effectively boolean,
    like FastF1's), and throttle pickup as the first point after the apex
    where ``Throttle`` crosses ``throttle_threshold`` / reaches 100.
    """
    window_start = corner_distance - window_m
    window_end = corner_distance + window_m
    invalid = CornerMetrics(corner_number=corner_number, valid=False, window_start_m=window_start, window_end_m=window_end)
    if telemetry.empty:
        return invalid

    track_min, track_max = telemetry["Distance"].min(), telemetry["Distance"].max()
    # The full requested window must be covered — a corner near the start/finish
    # line (window extends past 0 or the lap's end) or a lap with a telemetry
    # gap is marked invalid here rather than silently analyzed over less track.
    if window_start < track_min - 1e-6 or window_end > track_max + 1e-6:
        return invalid

    grid = np.arange(window_start, window_end, grid_step_m)
    resampled = interpolate_on_distance(telemetry, grid, ["Speed", "Throttle", "Brake", "Time"])
    if resampled[["Speed", "Time"]].isna().any().any():
        return invalid

    entry_speed = float(resampled["Speed"].iloc[0])
    exit_speed = float(resampled["Speed"].iloc[-1])
    window_time = float(resampled["Time"].iloc[-1] - resampled["Time"].iloc[0])

    apex_idx = int(resampled["Speed"].idxmin())
    apex_speed = float(resampled["Speed"].iloc[apex_idx])
    apex_distance = float(resampled["Distance"].iloc[apex_idx])

    pre_corner = resampled[resampled["Distance"] <= corner_distance]
    braking_rows = pre_corner.index[pre_corner["Brake"] > 0]
    braking_distance = (
        float(corner_distance - resampled.loc[braking_rows[0], "Distance"]) if len(braking_rows) else float("nan")
    )

    post_apex = resampled.iloc[apex_idx:]
    throttle_on_rows = post_apex.index[post_apex["Throttle"] >= throttle_threshold]
    throttle_on_offset = (
        float(resampled.loc[throttle_on_rows[0], "Distance"] - corner_distance) if len(throttle_on_rows) else float("nan")
    )
    throttle_full_rows = post_apex.index[post_apex["Throttle"] >= 100]
    throttle_full_offset = (
        float(resampled.loc[throttle_full_rows[0], "Distance"] - corner_distance) if len(throttle_full_rows) else float("nan")
    )

    return CornerMetrics(
        corner_number=corner_number,
        valid=True,
        window_start_m=window_start,
        window_end_m=window_end,
        entry_speed_kmh=entry_speed,
        braking_distance_m=braking_distance,
        apex_speed_kmh=apex_speed,
        apex_distance_m=apex_distance,
        throttle_on_offset_m=throttle_on_offset,
        throttle_full_offset_m=throttle_full_offset,
        exit_speed_kmh=exit_speed,
        window_time_s=window_time,
    )


@dataclass
class CornerComparison:
    """Two drivers' metrics for one corner, plus the time delta between them."""

    corner_number: int
    metrics_a: CornerMetrics
    metrics_b: CornerMetrics
    delta_time_s: float  # positive = driver B slower through this corner window


def compare_corner(
    telemetry_a: pd.DataFrame,
    telemetry_b: pd.DataFrame,
    corner_number: int,
    corner_distance: float,
    window_m: float = 150.0,
    throttle_threshold: float = 20.0,
) -> CornerComparison:
    """Compute and compare both drivers' metrics for a single corner."""
    metrics_a = compute_corner_metrics(telemetry_a, corner_number, corner_distance, window_m, throttle_threshold)
    metrics_b = compute_corner_metrics(telemetry_b, corner_number, corner_distance, window_m, throttle_threshold)
    delta = metrics_b.window_time_s - metrics_a.window_time_s if metrics_a.valid and metrics_b.valid else float("nan")
    return CornerComparison(corner_number=corner_number, metrics_a=metrics_a, metrics_b=metrics_b, delta_time_s=delta)


def build_corner_summary_table(
    corners: pd.DataFrame,
    telemetry_a: pd.DataFrame,
    telemetry_b: pd.DataFrame,
    label_a: str,
    label_b: str,
    window_m: float = 150.0,
    throttle_threshold: float = 20.0,
    tie_margin_kmh: float = 1.0,
) -> pd.DataFrame:
    """One row per corner: both drivers' entry/apex/exit speeds, the time
    delta, and which driver is stronger in each phase (within ``tie_margin_kmh``,
    phases are called "Even" rather than attributed to noise)."""

    def _stronger(value_a: float, value_b: float) -> str:
        if not (np.isfinite(value_a) and np.isfinite(value_b)):
            return "N/A"
        if value_a > value_b + tie_margin_kmh:
            return label_a
        if value_b > value_a + tie_margin_kmh:
            return label_b
        return "Even"

    rows = []
    for _, corner in corners.iterrows():
        comparison = compare_corner(
            telemetry_a, telemetry_b, int(corner["number"]), float(corner["distance"]), window_m, throttle_threshold
        )
        a, b = comparison.metrics_a, comparison.metrics_b
        rows.append(
            {
                "Corner": comparison.corner_number,
                f"{label_a} entry (km/h)": a.entry_speed_kmh,
                f"{label_b} entry (km/h)": b.entry_speed_kmh,
                f"{label_a} apex (km/h)": a.apex_speed_kmh,
                f"{label_b} apex (km/h)": b.apex_speed_kmh,
                f"{label_a} exit (km/h)": a.exit_speed_kmh,
                f"{label_b} exit (km/h)": b.exit_speed_kmh,
                "Delta (s)": comparison.delta_time_s,
                "Stronger entry": _stronger(a.entry_speed_kmh, b.entry_speed_kmh),
                "Stronger apex": _stronger(a.apex_speed_kmh, b.apex_speed_kmh),
                "Stronger exit": _stronger(a.exit_speed_kmh, b.exit_speed_kmh),
                "valid": a.valid and b.valid,
            }
        )
    return pd.DataFrame(rows)


def generate_corner_insight(
    comparison: CornerComparison,
    label_a: str,
    label_b: str,
    speed_threshold_kmh: float = 2.0,
    distance_threshold_m: float = 3.0,
    time_threshold_s: float = 0.02,
) -> str:
    """A 2-3 sentence, rule-based summary of a corner comparison.

    Only differences at or above the given thresholds are mentioned; small
    ones are explicitly called out as marginal rather than overstated.
    """
    a, b = comparison.metrics_a, comparison.metrics_b
    if not (a.valid and b.valid):
        return "Not enough telemetry coverage in this window to compare the two drivers reliably."

    candidates: list[tuple[float, str, str]] = []  # (significance, leader, phrase)

    apex_diff = b.apex_speed_kmh - a.apex_speed_kmh
    if abs(apex_diff) >= speed_threshold_kmh:
        leader = label_b if apex_diff > 0 else label_a
        candidates.append((abs(apex_diff) / speed_threshold_kmh, leader, f"carries {abs(apex_diff):.0f} km/h more at the apex"))

    if np.isfinite(a.throttle_full_offset_m) and np.isfinite(b.throttle_full_offset_m):
        offset_diff = a.throttle_full_offset_m - b.throttle_full_offset_m  # > 0 => B reaches full throttle earlier
        if abs(offset_diff) >= distance_threshold_m:
            leader = label_b if offset_diff > 0 else label_a
            candidates.append(
                (abs(offset_diff) / distance_threshold_m, leader, f"gets back to full throttle {abs(offset_diff):.0f} m earlier")
            )

    if np.isfinite(a.braking_distance_m) and np.isfinite(b.braking_distance_m):
        brake_diff = a.braking_distance_m - b.braking_distance_m  # > 0 => B brakes later (closer to the corner)
        if abs(brake_diff) >= distance_threshold_m:
            leader = label_b if brake_diff > 0 else label_a
            candidates.append((abs(brake_diff) / distance_threshold_m, leader, f"brakes {abs(brake_diff):.0f} m later"))

    exit_diff = b.exit_speed_kmh - a.exit_speed_kmh
    if abs(exit_diff) >= speed_threshold_kmh:
        leader = label_b if exit_diff > 0 else label_a
        candidates.append((abs(exit_diff) / speed_threshold_kmh, leader, f"carries {abs(exit_diff):.0f} km/h more on exit"))

    candidates.sort(key=lambda c: c[0], reverse=True)

    phase_sentence = None
    top_leader = None
    if candidates:
        top_leader = candidates[0][1]
        phrases = [candidates[0][2]]
        for _, leader, phrase in candidates[1:]:
            if leader == top_leader and len(phrases) < 2:
                phrases.append(phrase)
        phase_sentence = f"{top_leader} {' and '.join(phrases)}."

    time_sentence = None
    if np.isfinite(comparison.delta_time_s) and abs(comparison.delta_time_s) >= time_threshold_s:
        time_leader = label_a if comparison.delta_time_s > 0 else label_b
        gain = abs(comparison.delta_time_s)
        if phase_sentence and top_leader == time_leader:
            phase_sentence = phase_sentence.rstrip(".") + f", gaining {gain:.2f}s in this corner."
        else:
            time_sentence = f"{time_leader} gains {gain:.2f}s in this corner."
    elif np.isfinite(comparison.delta_time_s):
        time_sentence = "The time difference through this corner is marginal."

    sentences = [s for s in (phase_sentence, time_sentence) if s]
    if not sentences:
        return f"{label_a} and {label_b} are essentially identical through this corner — no meaningful difference detected."
    return " ".join(sentences)
