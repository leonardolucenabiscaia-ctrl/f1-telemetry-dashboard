import numpy as np
import pandas as pd
import pytest

from src.analysis import (
    build_corner_summary_table,
    compare_corner,
    compute_corner_metrics,
    compute_delta_time,
    compute_distance_from_speed,
    compute_lap_summary,
    compute_tyre_degradation,
    flag_pit_and_caution_laps,
    generate_corner_insight,
    interpolate_on_distance,
    linear_regression,
    locate_corners_on_distance,
    merge_position_at_lap_end,
)


def test_compute_distance_from_speed_constant_speed():
    # 36 km/h = 10 m/s, held for 10s -> 100m covered.
    time_s = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    speed_kmh = np.full_like(time_s, 36.0, dtype=float)
    distance = compute_distance_from_speed(time_s, speed_kmh)
    assert distance[0] == 0
    assert distance[-1] == pytest.approx(100.0, abs=1e-6)
    assert np.all(np.diff(distance) >= 0)


def test_compute_distance_from_speed_empty():
    assert compute_distance_from_speed(np.array([]), np.array([])).size == 0


def _make_telemetry(distances, times, speeds=None):
    speeds = speeds if speeds is not None else [100.0] * len(distances)
    return pd.DataFrame({"Distance": distances, "Time": times, "Speed": speeds})


def test_interpolate_on_distance_basic():
    telemetry = _make_telemetry([0, 10, 20, 30], [0, 1, 2, 3])
    grid = np.array([0, 5, 15, 25])
    result = interpolate_on_distance(telemetry, grid, ["Time"])
    np.testing.assert_allclose(result["Time"].to_numpy(), [0, 0.5, 1.5, 2.5])


def test_interpolate_on_distance_empty_telemetry_returns_nan():
    result = interpolate_on_distance(pd.DataFrame(), np.array([0, 10]), ["Time"])
    assert result["Time"].isna().all()


def test_compute_delta_time_driver_b_slower_is_positive():
    # Both drivers cover the same 100m, but driver B takes longer throughout.
    telemetry_a = _make_telemetry([0, 50, 100], [0, 2.5, 5.0])
    telemetry_b = _make_telemetry([0, 50, 100], [0, 3.0, 6.0])
    delta = compute_delta_time(telemetry_a, telemetry_b, grid_step_m=25)
    assert (delta["Delta"] >= 0).all()
    # At 75m: A has taken 3.75s, B has taken 4.5s -> B is 0.75s behind.
    row_at_75m = delta[np.isclose(delta["Distance"], 75)].iloc[0]
    assert row_at_75m["Delta"] == pytest.approx(0.75, abs=1e-3)


def test_compute_delta_time_identical_laps_is_zero():
    telemetry = _make_telemetry([0, 50, 100], [0, 2.5, 5.0])
    delta = compute_delta_time(telemetry, telemetry, grid_step_m=25)
    np.testing.assert_allclose(delta["Delta"].to_numpy(), 0.0, atol=1e-9)


def test_compute_delta_time_empty_input():
    result = compute_delta_time(pd.DataFrame(), pd.DataFrame())
    assert result.empty


def test_compute_lap_summary_basic():
    telemetry = _make_telemetry(
        distances=[0, 100, 200, 300, 400],
        times=[0, 5, 10, 15, 20],
        speeds=[300, 300, 80, 300, 300],
    )
    summary = compute_lap_summary(telemetry, lap_time_s=20.0, edge_buffer_m=50)
    assert summary.top_speed_kmh == 300
    assert summary.min_corner_speed_kmh == 80


def test_linear_regression_perfect_line():
    x = np.array([0, 1, 2, 3, 4])
    y = 2 * x + 1
    slope, intercept, r_squared = linear_regression(x, y)
    assert slope == pytest.approx(2.0)
    assert intercept == pytest.approx(1.0)
    assert r_squared == pytest.approx(1.0)


def test_linear_regression_insufficient_points():
    slope, intercept, r_squared = linear_regression(np.array([1.0]), np.array([1.0]))
    assert np.isnan(slope)


def test_compute_tyre_degradation_detects_known_slope():
    # Lap time increases by exactly 0.2s per lap of tyre age -> degradation = 0.2 s/lap.
    tyre_age = np.arange(0, 10)
    lap_duration = 90.0 + 0.2 * tyre_age
    stint = pd.DataFrame(
        {"lap_number": tyre_age + 1, "tyre_age": tyre_age, "lap_duration": lap_duration}
    )
    result = compute_tyre_degradation(stint, fuel_correction_s_per_lap=0.0)
    assert result.slope_s_per_lap == pytest.approx(0.2, abs=1e-6)
    assert result.r_squared == pytest.approx(1.0, abs=1e-6)


def test_compute_tyre_degradation_fuel_correction_removes_fake_improvement():
    # Lap time improves by 0.1s/lap purely from fuel burn (no real tyre trend).
    tyre_age = np.arange(0, 10)
    lap_number = tyre_age + 1
    lap_duration = 90.0 - 0.1 * lap_number
    stint = pd.DataFrame({"lap_number": lap_number, "tyre_age": tyre_age, "lap_duration": lap_duration})

    uncorrected = compute_tyre_degradation(stint, fuel_correction_s_per_lap=0.0)
    corrected = compute_tyre_degradation(stint, fuel_correction_s_per_lap=0.1)

    assert uncorrected.slope_s_per_lap < 0  # looks like tyres are *improving*, misleadingly
    assert corrected.slope_s_per_lap == pytest.approx(0.0, abs=1e-6)  # fuel effect isolated out


def test_compute_tyre_degradation_insufficient_data():
    stint = pd.DataFrame({"lap_number": [1], "tyre_age": [0], "lap_duration": [90.0]})
    result = compute_tyre_degradation(stint)
    assert np.isnan(result.slope_s_per_lap)


def test_flag_pit_and_caution_laps_marks_pit_out_lap():
    laps = pd.DataFrame(
        {
            "driver_number": [1, 1, 1],
            "lap_number": [1, 2, 3],
            "is_pit_out_lap": [False, True, False],
            "date_start": pd.to_datetime(["2024-01-01T00:00:00Z", "2024-01-01T00:02:00Z", "2024-01-01T00:04:00Z"]),
            "lap_duration": [90.0, 95.0, 90.0],
        }
    )
    result = flag_pit_and_caution_laps(laps, pd.DataFrame(), pd.DataFrame())
    assert result["is_pit_lap"].tolist() == [False, True, False]
    assert (~result["is_caution_lap"]).all()


def test_merge_position_at_lap_end_backward_fill():
    laps = pd.DataFrame(
        {
            "driver_number": [1, 1],
            "lap_number": [1, 2],
            "date_start": pd.to_datetime(["2024-01-01T00:00:00Z", "2024-01-01T00:01:30Z"]),
            "lap_duration": [90.0, 90.0],
        }
    )
    position = pd.DataFrame(
        {
            "driver_number": [1, 1],
            "date": pd.to_datetime(["2024-01-01T00:00:10Z", "2024-01-01T00:01:40Z"]),
            "position": [3, 2],
        }
    )
    result = merge_position_at_lap_end(laps, position)
    assert result["position"].tolist() == [3, 2]


# --- Corner Analysis -----------------------------------------------------


def test_locate_corners_on_distance_nearest_match():
    reference = pd.DataFrame(
        {
            "X": [0, 10, 20, 30, 40],
            "Y": [0, 0, 0, 0, 0],
            "Distance": [0, 100, 200, 300, 400],
        }
    )
    corners = pd.DataFrame({"number": [1, 2], "x": [21, 1], "y": [0, 0]})
    result = locate_corners_on_distance(corners, reference)
    # corner 1 (x=21) is closest to X=20 -> Distance=200; corner 2 (x=1) closest to X=0 -> Distance=0
    assert result.set_index("number").loc[1, "distance"] == 200
    assert result.set_index("number").loc[2, "distance"] == 0
    # sorted by distance along the lap
    assert result["number"].tolist() == [2, 1]


def test_locate_corners_on_distance_ignores_nan_telemetry_rows():
    # A NaN (X, Y) row (e.g. from a telemetry merge gap) sits exactly at the
    # true nearest point to the corner; without filtering it out, NaN
    # comparisons corrupt argmin and can "win" the match regardless of how
    # far it actually is from the corner.
    reference = pd.DataFrame(
        {
            "X": [0, np.nan, 20, 30, 40],
            "Y": [0, np.nan, 0, 0, 0],
            "Distance": [0, 999, 200, 300, 400],
        }
    )
    corners = pd.DataFrame({"number": [1], "x": [21], "y": [0]})
    result = locate_corners_on_distance(corners, reference)
    assert result.loc[0, "distance"] == 200  # the valid X=20 row, not the NaN row's 999


def _make_corner_telemetry() -> pd.DataFrame:
    """A synthetic straight -> brake -> apex(150m) -> throttle -> straight corner.

    Braking starts at 120m (30m before the apex at 150m); throttle crosses the
    20% threshold at 160m (+10m) and reaches 100% at 190m (+40m).
    """
    distance = np.arange(0, 301, 1.0)
    speed, throttle, brake = [], [], []
    for d in distance:
        if d < 120:
            speed.append(300.0)
            throttle.append(100.0)
            brake.append(0)
        elif d <= 150:
            speed.append(300.0 - (d - 120) * (220.0 / 30.0))
            throttle.append(0.0)
            brake.append(100)
        elif d < 160:
            speed.append(80.0 + (d - 150) * (220.0 / 40.0))
            throttle.append(0.0)
            brake.append(0)
        elif d < 190:
            speed.append(80.0 + (d - 150) * (220.0 / 40.0))
            throttle.append(25.0 + (d - 160) * (75.0 / 30.0))
            brake.append(0)
        else:
            speed.append(300.0)
            throttle.append(100.0)
            brake.append(0)
    time_s = distance / 50.0  # arbitrary but monotonic, 1 m = 0.02s
    return pd.DataFrame({"Distance": distance, "Speed": speed, "Throttle": throttle, "Brake": brake, "Time": time_s})


def test_compute_corner_metrics_basic():
    telemetry = _make_corner_telemetry()
    metrics = telemetry
    result = compute_corner_metrics(metrics, corner_number=1, corner_distance=150.0, window_m=100.0, throttle_threshold=20.0)

    # Note: interpolate_on_distance nudges the distance axis by a tiny
    # (index * 1e-6) epsilon to guarantee strict monotonicity, so exact
    # sample points can be off by a similarly tiny amount here.
    assert result.valid
    assert result.entry_speed_kmh == pytest.approx(300.0, abs=0.01)
    assert result.exit_speed_kmh == pytest.approx(300.0, abs=0.01)
    assert result.apex_speed_kmh == pytest.approx(80.0, abs=0.01)
    assert result.apex_distance_m == pytest.approx(150.0, abs=0.01)
    assert result.braking_distance_m == pytest.approx(30.0, abs=0.01)
    assert result.throttle_on_offset_m == pytest.approx(10.0, abs=0.01)
    # Looser tolerance here: the fixture's throttle hits exactly 100 right at
    # the sample point being tested, and the monotonicity epsilon can nudge an
    # exact-100 interpolated value a hair under the >=100 threshold, pushing
    # detection to the next 1m grid step. Harmless in practice (real telemetry
    # doesn't land values precisely on a grid point), but worth a wider margin.
    assert result.throttle_full_offset_m == pytest.approx(40.0, abs=1.5)
    # The grid is built with np.arange(window_start, window_end, step), which
    # excludes the right endpoint, so it spans one step short of 200m.
    assert result.window_time_s == pytest.approx((249.0 - 50.0) / 50.0, abs=0.01)


def test_compute_corner_metrics_invalid_when_window_exceeds_telemetry():
    telemetry = _make_corner_telemetry()
    # Corner near the start of the lap: a 100m window would need negative distance.
    result = compute_corner_metrics(telemetry, corner_number=1, corner_distance=50.0, window_m=100.0)
    assert not result.valid
    assert np.isnan(result.entry_speed_kmh)


def test_compute_corner_metrics_invalid_on_empty_telemetry():
    result = compute_corner_metrics(pd.DataFrame(), corner_number=1, corner_distance=150.0, window_m=100.0)
    assert not result.valid


def test_compare_corner_delta_sign():
    telemetry_a = _make_corner_telemetry()
    telemetry_b = telemetry_a.copy()
    telemetry_b["Time"] = telemetry_b["Time"] + 0.05  # driver B is uniformly 0.05s slower everywhere

    comparison = compare_corner(telemetry_a, telemetry_b, corner_number=1, corner_distance=150.0, window_m=100.0)
    assert comparison.metrics_a.valid and comparison.metrics_b.valid
    assert comparison.delta_time_s == pytest.approx(0.0, abs=1e-6)  # constant offset cancels in a window difference


def test_generate_corner_insight_reports_significant_difference():
    telemetry_a = _make_corner_telemetry()
    telemetry_b = _make_corner_telemetry()
    telemetry_b["Speed"] = telemetry_b["Speed"] + 10.0  # clearly faster everywhere, incl. apex
    telemetry_b["Time"] = telemetry_b["Time"] - 0.5  # and faster through the window

    comparison = compare_corner(telemetry_a, telemetry_b, corner_number=1, corner_distance=150.0, window_m=100.0)
    insight = generate_corner_insight(comparison, "A", "B")
    assert "B" in insight
    assert "apex" in insight


def test_generate_corner_insight_marginal_when_below_threshold():
    telemetry_a = _make_corner_telemetry()
    telemetry_b = _make_corner_telemetry()
    telemetry_b["Speed"] = telemetry_b["Speed"] + 0.1  # negligible difference

    comparison = compare_corner(telemetry_a, telemetry_b, corner_number=1, corner_distance=150.0, window_m=100.0)
    insight = generate_corner_insight(comparison, "A", "B")
    assert "marginal" in insight.lower() or "identical" in insight.lower()


def test_generate_corner_insight_handles_invalid_comparison():
    invalid_metrics_a = compute_corner_metrics(pd.DataFrame(), corner_number=1, corner_distance=150.0)
    invalid_metrics_b = compute_corner_metrics(pd.DataFrame(), corner_number=1, corner_distance=150.0)
    comparison = compare_corner(pd.DataFrame(), pd.DataFrame(), corner_number=1, corner_distance=150.0)
    insight = generate_corner_insight(comparison, "A", "B")
    assert "not enough" in insight.lower()


def test_build_corner_summary_table_basic():
    telemetry_a = _make_corner_telemetry()
    telemetry_b = _make_corner_telemetry()
    telemetry_b["Speed"] = telemetry_b["Speed"] + 10.0
    corners = pd.DataFrame({"number": [1], "distance": [150.0]})

    table = build_corner_summary_table(corners, telemetry_a, telemetry_b, "A", "B", window_m=100.0)
    assert len(table) == 1
    assert table.loc[0, "valid"]
    assert table.loc[0, "Stronger apex"] == "B"
