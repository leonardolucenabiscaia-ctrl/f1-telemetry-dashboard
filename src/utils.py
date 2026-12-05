"""Small formatting and styling helpers shared across the app.

Keeps presentation concerns (colors, number/time formatting) out of the
analysis and UI layers.
"""
from __future__ import annotations

import datetime as dt
from typing import Optional

import numpy as np
import pandas as pd

# Official-ish tyre compound colors (soft/medium/hard/intermediate/wet).
COMPOUND_COLORS: dict[str, str] = {
    "SOFT": "#DA291C",
    "MEDIUM": "#FFD12E",
    "HARD": "#F0F0F0",
    "INTERMEDIATE": "#43B02A",
    "WET": "#0067AD",
    "UNKNOWN": "#808080",
}

# Shade mixed into the second driver's color when both share a team, so the
# two traces stay visually distinguishable on a chart.
_SAME_TEAM_SHADE = "#FFFFFF"
_SAME_TEAM_MIX = 0.45


def format_laptime(value: Optional[float | dt.timedelta | pd.Timedelta]) -> str:
    """Format a lap time as ``m:ss.mmm``. Returns 'N/A' for missing values."""
    if value is None:
        return "N/A"
    if isinstance(value, (pd.Timedelta, dt.timedelta)):
        seconds = value.total_seconds()
    else:
        seconds = float(value)
    if seconds is None or np.isnan(seconds) or seconds <= 0:
        return "N/A"
    minutes = int(seconds // 60)
    remainder = seconds - minutes * 60
    return f"{minutes}:{remainder:06.3f}"


def format_gap(seconds: Optional[float]) -> str:
    """Format a time gap with an explicit sign, e.g. ``+0.234s``."""
    if seconds is None or (isinstance(seconds, float) and np.isnan(seconds)):
        return "N/A"
    sign = "+" if seconds >= 0 else ""
    return f"{sign}{seconds:.3f}s"


def format_speed(value: Optional[float]) -> str:
    """Format a speed value in km/h, rounded to the nearest integer."""
    if value is None or np.isnan(value):
        return "N/A"
    return f"{value:.0f} km/h"


def normalize_hex_color(value: Optional[str], fallback: str = "#808080") -> str:
    """Ensure a color string is a valid ``#RRGGBB`` hex code."""
    if not value:
        return fallback
    value = value.strip()
    if not value.startswith("#"):
        value = f"#{value}"
    if len(value) != 7:
        return fallback
    return value


def _blend_hex(color_hex: str, mix_hex: str, mix_amount: float) -> str:
    """Blend two hex colors; ``mix_amount`` of ``mix_hex`` is mixed in."""
    c1 = np.array([int(color_hex[i : i + 2], 16) for i in (1, 3, 5)], dtype=float)
    c2 = np.array([int(mix_hex[i : i + 2], 16) for i in (1, 3, 5)], dtype=float)
    blended = c1 * (1 - mix_amount) + c2 * mix_amount
    blended = np.clip(blended, 0, 255).astype(int)
    return "#" + "".join(f"{v:02x}" for v in blended)


def get_driver_colors(team_color_1: str, team_color_2: str) -> tuple[str, str]:
    """Resolve display colors for two drivers based on their team color.

    If both drivers race for the same team (identical team color), the
    second driver's color is lightened so the two traces remain
    distinguishable on a chart.
    """
    color1 = normalize_hex_color(team_color_1)
    color2 = normalize_hex_color(team_color_2)
    if color1.lower() == color2.lower():
        color2 = _blend_hex(color2, _SAME_TEAM_SHADE, _SAME_TEAM_MIX)
    return color1, color2


def get_compound_color(compound: Optional[str]) -> str:
    """Resolve the display color for a tyre compound, with a safe fallback."""
    if not compound:
        return COMPOUND_COLORS["UNKNOWN"]
    return COMPOUND_COLORS.get(str(compound).upper(), COMPOUND_COLORS["UNKNOWN"])
