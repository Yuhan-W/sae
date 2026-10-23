"""V2 shared style resolver and small formatting/color helpers."""

from __future__ import annotations

from copy import deepcopy
from math import isfinite
import json
from pathlib import Path
from typing import Any, Optional, Union


SKILL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SYSTEM_PATH = SKILL_ROOT / "assets" / "visual-system.json"
REQUIRED_STYLE_GROUPS = ("surface", "ink", "data", "semantic", "annotation", "scales", "typography", "marks", "export")


def load_visual_system(path: Optional[Union[str, Path]] = None) -> dict[str, Any]:
    """Load the V2 visual system JSON."""

    source = Path(path) if path else DEFAULT_SYSTEM_PATH
    with source.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_style(
    theme: str = "neutral-ink",
    backend: str = "matplotlib",
    *,
    visual_system: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Resolve shared defaults + backend adaptation + theme family."""

    system = visual_system or load_visual_system()
    themes = system.get("themes", {})
    backends = system.get("backendDefaults", {})

    if theme not in themes:
        available = ", ".join(sorted(themes)) or "none"
        raise KeyError(f"Unknown theme {theme!r}. Available themes: {available}")
    if backend not in backends:
        available = ", ".join(sorted(backends)) or "none"
        raise KeyError(f"Unknown backend {backend!r}. Available backends: {available}")

    style: dict[str, Any] = deepcopy(system.get("defaults", {}))
    _deep_update(style, backends[backend])
    _deep_update(style, themes[theme])
    style["theme"] = theme
    style["backend"] = backend
    style["schemaVersion"] = system.get("schemaVersion")

    missing = [group for group in REQUIRED_STYLE_GROUPS if group not in style]
    if missing:
        raise ValueError(f"Resolved style is missing required group(s): {', '.join(missing)}")
    return style


def compact_number(
    value: Optional[Union[float, int]],
    *,
    precision: int = 1,
    currency: str = "",
    suffix: str = "",
    signed: bool = False,
    na: str = "n/a",
) -> str:
    """Format large numbers compactly, for example 1250000 -> 1.3M."""

    number = _finite_number(value)
    if number is None:
        return na

    sign = "+" if signed and number > 0 else ""
    magnitude = abs(number)
    units = ((1_000_000_000_000, "T"), (1_000_000_000, "B"), (1_000_000, "M"), (1_000, "K"))
    scale = 1
    unit = ""
    for candidate_scale, candidate_unit in units:
        if magnitude >= candidate_scale:
            scale = candidate_scale
            unit = candidate_unit
            break

    scaled = number / scale
    decimals = 0 if magnitude < 1_000 or abs(scaled) >= 100 else precision
    formatted = f"{scaled:.{decimals}f}".rstrip("0").rstrip(".")
    return f"{sign}{currency}{formatted}{unit}{suffix}"


def format_percent(
    value: Optional[Union[float, int]],
    *,
    decimals: int = 0,
    signed: bool = False,
    already_scaled: bool = False,
    na: str = "n/a",
) -> str:
    """Format a ratio as a percent by default, for example 0.126 -> 13%."""

    number = _finite_number(value)
    if number is None:
        return na
    scaled = number if already_scaled else number * 100
    sign = "+" if signed and scaled > 0 else ""
    return f"{sign}{scaled:.{decimals}f}%"


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert #RRGGBB to RGB."""

    value = hex_color.strip().lstrip("#")
    if len(value) != 6:
        raise ValueError(f"Expected #RRGGBB color, got {hex_color!r}")
    return tuple(int(value[index : index + 2], 16) for index in (0, 2, 4))


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    """Convert RGB to #RRGGBB."""

    return "#{:02X}{:02X}{:02X}".format(*rgb)


def blend(foreground: str, background: str, alpha: float) -> str:
    """Alpha-blend one hex color over another."""

    amount = max(0.0, min(1.0, alpha))
    fg = hex_to_rgb(foreground)
    bg = hex_to_rgb(background)
    return rgb_to_hex(tuple(round(f * amount + b * (1 - amount)) for f, b in zip(fg, bg)))


def interp_palette(colors: list[str], t: float) -> str:
    """Interpolate across a list of hex colors."""

    if not colors:
        return "#000000"
    if len(colors) == 1:
        return colors[0]
    value = max(0.0, min(1.0, t))
    position = value * (len(colors) - 1)
    index = min(len(colors) - 2, int(position))
    fraction = position - index
    c1 = hex_to_rgb(colors[index])
    c2 = hex_to_rgb(colors[index + 1])
    return rgb_to_hex(tuple(round(a + (b - a) * fraction) for a, b in zip(c1, c2)))


def _finite_number(value: Optional[Union[float, int]]) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def _deep_update(target: dict[str, Any], updates: dict[str, Any]) -> None:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = deepcopy(value)
