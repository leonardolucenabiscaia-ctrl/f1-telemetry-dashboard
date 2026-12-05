"""Plotly figure builders. No analysis logic lives here — every function
takes already-computed data and returns a ``go.Figure``."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.utils import get_compound_color

PAPER_BG = "#0E1117"
PLOT_BG = "#1A1D24"
GRID_COLOR = "#2A2E37"

_LAYOUT_DEFAULTS = dict(
    paper_bgcolor=PAPER_BG,
    plot_bgcolor=PLOT_BG,
    font=dict(color="#FAFAFA"),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=60, r=30, t=40, b=40),
)


def _style_axes(fig: go.Figure) -> None:
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)


def plot_telemetry_comparison(
    telemetry_a: pd.DataFrame,
    telemetry_b: pd.DataFrame,
    label_a: str,
    label_b: str,
    color_a: str,
    color_b: str,
) -> go.Figure:
    """Stacked Speed/Throttle/Brake/Gear/RPM traces for two drivers, shared distance axis."""
    channels = [
        ("Speed", "Speed (km/h)"),
        ("Throttle", "Throttle (%)"),
        ("Brake", "Brake"),
        ("Gear", "Gear"),
        ("RPM", "RPM"),
    ]
    fig = make_subplots(
        rows=len(channels),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=[title for _, title in channels],
    )
    for i, (col, _) in enumerate(channels, start=1):
        for telemetry, label, color in ((telemetry_a, label_a, color_a), (telemetry_b, label_b, color_b)):
            fig.add_trace(
                go.Scatter(
                    x=telemetry["Distance"],
                    y=telemetry[col],
                    name=label,
                    legendgroup=label,
                    showlegend=(i == 1),
                    line=dict(color=color, width=1.8),
                    mode="lines",
                ),
                row=i,
                col=1,
            )
    fig.update_xaxes(title_text="Distance (m)", row=len(channels), col=1)
    fig.update_layout(height=820, hovermode="x unified", **_LAYOUT_DEFAULTS)
    _style_axes(fig)
    return fig


def plot_delta_time(delta: pd.DataFrame, label_a: str, label_b: str) -> go.Figure:
    """Cumulative delta time vs distance; positive = driver B behind driver A."""
    fig = go.Figure()
    fig.add_hline(y=0, line_color=GRID_COLOR, line_width=1)
    fig.add_trace(
        go.Scatter(
            x=delta["Distance"],
            y=delta["Delta"],
            mode="lines",
            line=dict(color="#FFFFFF", width=2),
            fill="tozeroy",
            fillcolor="rgba(225, 6, 0, 0.15)",
            name=f"{label_b} vs {label_a}",
        )
    )
    fig.update_layout(
        height=280,
        xaxis_title="Distance (m)",
        yaxis_title=f"<- {label_b} ahead | {label_a} ahead ->".replace("<-", "◄").replace("->", "►"),
        **_LAYOUT_DEFAULTS,
    )
    _style_axes(fig)
    return fig


def plot_track_map(telemetry: pd.DataFrame, color_by: str = "Speed") -> go.Figure:
    """Track outline colored by a telemetry channel (Speed, Gear, or Throttle/Brake)."""
    fig = go.Figure()
    if color_by == "Throttle/Brake":
        color_values = np.where(telemetry["Brake"] > 0, -telemetry["Brake"], telemetry["Throttle"])
        colorscale = [[0, "#DA291C"], [0.5, "#808080"], [1, "#43B02A"]]
        cmin, cmax = -100, 100
        colorbar_title = "Brake <-> Throttle"
    else:
        color_values = telemetry[color_by]
        colorscale = "Turbo" if color_by == "Speed" else "Viridis"
        cmin, cmax = color_values.min(), color_values.max()
        colorbar_title = color_by

    fig.add_trace(
        go.Scatter(
            x=telemetry["X"],
            y=telemetry["Y"],
            mode="markers",
            marker=dict(
                size=5,
                color=color_values,
                colorscale=colorscale,
                cmin=cmin,
                cmax=cmax,
                colorbar=dict(title=colorbar_title),
            ),
            showlegend=False,
            hovertemplate=f"{color_by}: %{{marker.color:.0f}}<extra></extra>",
        )
    )
    fig.update_layout(height=600, **_LAYOUT_DEFAULTS)
    fig.update_xaxes(visible=False, scaleanchor="y", scaleratio=1)
    fig.update_yaxes(visible=False)
    return fig


def plot_corner_markers(fig: go.Figure, corners: pd.DataFrame) -> go.Figure:
    """Overlay numbered corner markers onto an existing track map figure."""
    if corners is None or corners.empty:
        return fig
    fig.add_trace(
        go.Scatter(
            x=corners["x"],
            y=corners["y"],
            mode="markers+text",
            text=[str(n) for n in corners["number"]],
            textposition="top center",
            textfont=dict(color="#FAFAFA", size=11),
            marker=dict(size=10, color="#FAFAFA", symbol="circle-open", line=dict(width=2)),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    return fig


def plot_dominance_map(telemetry: pd.DataFrame, dominance: pd.DataFrame, driver_colors: dict[str, str]) -> go.Figure:
    """Track outline colored by which driver is fastest through each mini-sector."""
    fig = go.Figure()
    bin_edges = np.append(dominance["distance_start"].to_numpy(), dominance["distance_end"].iloc[-1])
    segment_idx = np.clip(np.digitize(telemetry["Distance"], bin_edges) - 1, 0, len(dominance) - 1)
    for driver in dominance["fastest_driver"].dropna().unique():
        segment_ids = dominance.index[dominance["fastest_driver"] == driver]
        mask = np.isin(segment_idx, segment_ids)
        fig.add_trace(
            go.Scatter(
                x=telemetry.loc[mask, "X"],
                y=telemetry.loc[mask, "Y"],
                mode="markers",
                marker=dict(size=6, color=driver_colors.get(driver, "#808080")),
                name=driver,
            )
        )
    fig.update_layout(height=600, **_LAYOUT_DEFAULTS)
    fig.update_xaxes(visible=False, scaleanchor="y", scaleratio=1)
    fig.update_yaxes(visible=False)
    return fig


def plot_tyre_stints(stints: pd.DataFrame, driver_order: list[int], driver_labels: dict[int, str]) -> go.Figure:
    """Horizontal stint bars per driver, colored by tyre compound."""
    fig = go.Figure()
    seen_compounds: set[str] = set()
    for driver_number in driver_order:
        driver_stints = stints[stints["driver_number"] == driver_number]
        label = driver_labels.get(driver_number, str(driver_number))
        for _, stint in driver_stints.iterrows():
            compound = stint.get("compound") or "UNKNOWN"
            fig.add_trace(
                go.Bar(
                    y=[label],
                    x=[stint["lap_end"] - stint["lap_start"] + 1],
                    base=[stint["lap_start"] - 1],
                    orientation="h",
                    marker=dict(color=get_compound_color(compound), line=dict(color=PAPER_BG, width=1)),
                    name=compound,
                    legendgroup=compound,
                    showlegend=compound not in seen_compounds,
                    hovertemplate=f"{compound}<br>Laps {stint['lap_start']}-{stint['lap_end']}<extra></extra>",
                )
            )
            seen_compounds.add(compound)
    fig.update_layout(
        height=max(300, 28 * len(driver_order)),
        barmode="stack",
        xaxis_title="Lap",
        yaxis=dict(autorange="reversed"),
        **_LAYOUT_DEFAULTS,
    )
    _style_axes(fig)
    return fig


def plot_lap_times(laps: pd.DataFrame, label: str, color: str, show_filtered: bool) -> go.Figure:
    """Lap time progression; optionally hides pit/caution laps so the scale isn't distorted."""
    fig = go.Figure()
    plotted = laps[~(laps["is_pit_lap"] | laps["is_caution_lap"])] if show_filtered else laps
    plotted = plotted.dropna(subset=["lap_duration"])
    fig.add_trace(
        go.Scatter(
            x=plotted["lap_number"],
            y=plotted["lap_duration"],
            mode="lines+markers",
            line=dict(color=color, width=2),
            marker=dict(size=6),
            name=label,
        )
    )
    if show_filtered:
        excluded = laps[(laps["is_pit_lap"] | laps["is_caution_lap"])].dropna(subset=["lap_duration"])
        fig.add_trace(
            go.Scatter(
                x=excluded["lap_number"],
                y=excluded["lap_duration"],
                mode="markers",
                marker=dict(size=7, color="#808080", symbol="x"),
                name="Pit / caution lap (hidden)",
            )
        )
    fig.update_layout(height=420, xaxis_title="Lap", yaxis_title="Lap time (s)", **_LAYOUT_DEFAULTS)
    _style_axes(fig)
    return fig


def plot_position(laps_with_position: pd.DataFrame, driver_labels: dict[int, str], driver_colors: dict[int, str]) -> go.Figure:
    """Race position per lap, 1st place at the top."""
    fig = go.Figure()
    for driver_number, driver_laps in laps_with_position.groupby("driver_number"):
        driver_laps = driver_laps.dropna(subset=["position"])
        if driver_laps.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=driver_laps["lap_number"],
                y=driver_laps["position"],
                mode="lines",
                line=dict(color=driver_colors.get(driver_number, "#808080"), width=2),
                name=driver_labels.get(driver_number, str(driver_number)),
            )
        )
    fig.update_layout(
        height=600,
        xaxis_title="Lap",
        yaxis=dict(title="Position", autorange="reversed", dtick=1),
        **_LAYOUT_DEFAULTS,
    )
    _style_axes(fig)
    return fig


def plot_tyre_degradation(
    stints_with_fit: list[dict], driver_label: str
) -> go.Figure:
    """Lap time vs tyre age per stint, each with its fitted degradation line."""
    fig = go.Figure()
    for stint_info in stints_with_fit:
        compound = stint_info["compound"]
        color = get_compound_color(compound)
        fig.add_trace(
            go.Scatter(
                x=stint_info["tyre_age"],
                y=stint_info["corrected_lap_time"],
                mode="markers",
                marker=dict(color=color, size=8),
                name=f"{compound} (stint {stint_info['stint_number']})",
            )
        )
        if np.isfinite(stint_info["slope"]):
            x_fit = np.array([stint_info["tyre_age"].min(), stint_info["tyre_age"].max()])
            y_fit = stint_info["slope"] * x_fit + stint_info["intercept"]
            fig.add_trace(
                go.Scatter(
                    x=x_fit,
                    y=y_fit,
                    mode="lines",
                    line=dict(color=color, width=2, dash="dash"),
                    showlegend=False,
                )
            )
    fig.update_layout(
        height=480,
        title=f"Tyre degradation — {driver_label}",
        xaxis_title="Tyre age (laps)",
        yaxis_title="Fuel-corrected lap time (s)",
        **_LAYOUT_DEFAULTS,
    )
    _style_axes(fig)
    return fig


def plot_corner_zoom(
    telemetry_a: pd.DataFrame,
    telemetry_b: pd.DataFrame,
    corner_distance: float,
    window_m: float,
    label_a: str,
    label_b: str,
    color_a: str,
    color_b: str,
) -> go.Figure:
    """Zoomed Speed/Throttle/Brake view around one corner, corner position marked."""
    window_start = corner_distance - window_m
    window_end = corner_distance + window_m
    channels = [("Speed", "Speed (km/h)"), ("Throttle", "Throttle (%)"), ("Brake", "Brake")]
    fig = make_subplots(
        rows=len(channels), cols=1, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=[title for _, title in channels],
    )
    for i, (col, _) in enumerate(channels, start=1):
        for telemetry, label, color in ((telemetry_a, label_a, color_a), (telemetry_b, label_b, color_b)):
            windowed = telemetry[(telemetry["Distance"] >= window_start) & (telemetry["Distance"] <= window_end)]
            fig.add_trace(
                go.Scatter(
                    x=windowed["Distance"],
                    y=windowed[col],
                    name=label,
                    legendgroup=label,
                    showlegend=(i == 1),
                    line=dict(color=color, width=2),
                    mode="lines+markers",
                    marker=dict(size=4),
                ),
                row=i,
                col=1,
            )
        fig.add_vline(x=corner_distance, line_dash="dash", line_color="#FAFAFA", row=i, col=1)
    fig.update_xaxes(title_text="Distance (m)", row=len(channels), col=1)
    fig.update_layout(height=560, hovermode="x unified", **_LAYOUT_DEFAULTS)
    _style_axes(fig)
    return fig


def plot_corner_dominance_track(
    reference_telemetry: pd.DataFrame, corner_results: pd.DataFrame, driver_colors: dict[str, str]
) -> go.Figure:
    """Track outline with each corner marked and colored by whichever driver
    gains time there; hover shows the time gained.

    ``corner_results`` is expected to carry ``number``, ``x``, ``y``,
    ``winner`` and ``Delta (s)`` columns, e.g. the output of
    ``analysis.build_corner_summary_table`` merged with corner positions.
    """
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=reference_telemetry["X"],
            y=reference_telemetry["Y"],
            mode="lines",
            line=dict(color=GRID_COLOR, width=3),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    for winner in corner_results["winner"].unique():
        subset = corner_results[corner_results["winner"] == winner]
        color = driver_colors.get(winner, "#808080")
        fig.add_trace(
            go.Scatter(
                x=subset["x"],
                y=subset["y"],
                mode="markers+text",
                text=[str(n) for n in subset["number"]],
                textposition="top center",
                textfont=dict(color="#FAFAFA", size=11),
                marker=dict(size=14, color=color, line=dict(width=1, color="#FAFAFA")),
                name=str(winner),
                customdata=list(zip(subset["number"], subset["Delta (s)"].abs())),
                hovertemplate=f"Turn %{{text}}<br>{winner} gains %{{customdata[1]:.3f}}s<extra></extra>",
            )
        )
    fig.update_layout(height=600, **_LAYOUT_DEFAULTS)
    fig.update_xaxes(visible=False, scaleanchor="y", scaleratio=1)
    fig.update_yaxes(visible=False)
    return fig
