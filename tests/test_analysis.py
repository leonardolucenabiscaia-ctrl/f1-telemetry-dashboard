import numpy as np
import pandas as pd
import pytest

from src.analysis import (
    compute_delta_time,
    compute_distance_from_speed,
    compute_lap_summary,
    compute_tyre_degradation,
    flag_pit_and_caution_laps,
    interpolate_on_distance,
    linear_regression,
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
