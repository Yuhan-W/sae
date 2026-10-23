"""V2 Matplotlib backend adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence, Union

from dataviz_style import resolve_style


MIN_RASTER_DPI = 480
MIN_RASTER_WIDTH = 2400
MIN_RASTER_HEIGHT = 1600
MULTI_PANEL_MIN_RASTER_WIDTH = 3600
MULTI_PANEL_MIN_RASTER_HEIGHT = 2400
RASTER_FORMATS = {"png", "jpg", "jpeg", "tif", "tiff", "webp"}


def apply_theme(style: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Apply a resolved V2 style to Matplotlib rcParams."""

    import matplotlib as mpl

    current = style or resolve_style(backend="matplotlib")
    surface = current["surface"]
    ink = current["ink"]
    typography = current["typography"]
    marks = current["marks"]
    scales = current["scales"]
    family_kind, sans_stack, serif_stack = _matplotlib_font_config(typography["fontFamily"])

    rc = {
        "figure.facecolor": surface["page"],
        "axes.facecolor": surface["plot"],
        "savefig.facecolor": surface["page"],
        "savefig.edgecolor": surface["page"],
        "savefig.dpi": _export_dpi(None, current),
        "font.family": family_kind,
        "font.sans-serif": sans_stack,
        "font.serif": serif_stack,
        "text.color": ink["primary"],
        "axes.labelcolor": ink["secondary"],
        "axes.titlecolor": ink["primary"],
        "axes.edgecolor": surface["border"],
        "axes.linewidth": marks["axisWidth"],
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": surface["grid"],
        "grid.linewidth": marks["gridWidth"],
        "grid.alpha": marks.get("gridAlpha", 0.75),
        "xtick.color": ink["muted"],
        "ytick.color": ink["muted"],
        "xtick.labelsize": typography["axisSize"],
        "ytick.labelsize": typography["axisSize"],
        "axes.labelsize": typography["labelSize"],
        "axes.titlesize": typography["titleSize"],
        "axes.titleweight": typography["weightBold"],
        "lines.linewidth": marks["lineWidth"],
        "lines.markersize": marks["pointRadius"] * 1.6,
        "patch.edgecolor": surface["plot"],
        "axes.prop_cycle": mpl.cycler(color=scales["categorical"]),
        "legend.frameon": False,
        "legend.fontsize": typography["labelSize"],
        "figure.autolayout": False
    }
    mpl.rcParams.update(rc)
    return rc


def despine(ax: Any, style: Optional[dict[str, Any]] = None, *, grid_axis: str = "y") -> None:
    """Apply common axis finishing touches."""

    current = style or resolve_style(backend="matplotlib")
    surface = current["surface"]
    marks = current["marks"]
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(surface["border"])
    ax.spines["bottom"].set_color(surface["border"])
    ax.grid(axis=grid_axis, color=surface["grid"], linewidth=marks["gridWidth"], alpha=marks.get("gridAlpha", 0.75))
    ax.grid(axis="x" if grid_axis == "y" else "y", visible=False)
    ax.tick_params(axis="both", length=0, pad=7)


def rounded_bars(
    ax: Any,
    labels: Sequence[Any],
    values: Sequence[float],
    *,
    colors: Optional[Sequence[str]] = None,
    width: float = 0.62,
    radius: Optional[float] = None,
    style: Optional[dict[str, Any]] = None,
) -> list[Any]:
    """Draw vertical bars with subtle theme-driven rounded outer corners."""

    from matplotlib import patches

    current = style or resolve_style(backend="matplotlib")
    marks = current["marks"]
    palette = current["scales"]["categorical"]
    numeric_values = [float(value) for value in values]
    positions = list(range(len(numeric_values)))
    color_values = list(colors) if colors else [palette[index % len(palette)] for index in positions]
    radius_value = marks.get("barRadius", 0) if radius is None else radius
    max_abs = max([abs(value) for value in numeric_values] + [1.0])
    radius_x = width * min(max(float(radius_value), 0.0), 8.0) / 36
    radius_y = max_abs * min(max(float(radius_value), 0.0), 8.0) / 120

    bar_patches = []
    for x, value, color in zip(positions, numeric_values, color_values):
        path = _rounded_bar_path(x, value, width, radius_x=radius_x, radius_y=radius_y)
        patch = patches.PathPatch(path, facecolor=color, edgecolor="none", linewidth=0)
        ax.add_patch(patch)
        bar_patches.append(patch)

    ax.set_xticks(positions, labels)
    ax.set_xlim(-0.5, len(positions) - 0.5)
    ymin = min(0, min(numeric_values))
    ymax = max(0, max(numeric_values))
    pad = max((ymax - ymin) * 0.08, max_abs * 0.05)
    ax.set_ylim(ymin - (pad if ymin < 0 else 0), ymax + pad)
    return bar_patches


def themed_heatmap(
    ax: Any,
    data: Sequence[Sequence[float]],
    *,
    row_labels: Optional[Sequence[str]] = None,
    col_labels: Optional[Sequence[str]] = None,
    cmap: Optional[Any] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    square: bool = True,
    grid: bool = False,
    annotate: bool = False,
    formatter: Optional[Callable[[float], str]] = None,
    colorbar: bool = False,
    style: Optional[dict[str, Any]] = None,
    **imshow_kwargs: Any,
) -> Any:
    """Draw a theme-aware heatmap with square, unannotated, gridless cells by default."""

    from matplotlib.colors import LinearSegmentedColormap

    current = style or resolve_style(backend="matplotlib")
    matrix = [[float(value) for value in row] for row in data]
    if not matrix or not matrix[0]:
        raise ValueError("Heatmap data must contain at least one row and one column.")

    heatmap_cmap = cmap or LinearSegmentedColormap.from_list("v2_sequential", current["scales"]["sequential"])
    image = ax.imshow(
        matrix,
        cmap=heatmap_cmap,
        vmin=vmin,
        vmax=vmax,
        aspect="equal" if square else "auto",
        interpolation=imshow_kwargs.pop("interpolation", "nearest"),
        **imshow_kwargs,
    )

    row_count = len(matrix)
    col_count = len(matrix[0])
    ax.set_xticks(range(col_count), col_labels if col_labels is not None else range(col_count))
    ax.set_yticks(range(row_count), row_labels if row_labels is not None else range(row_count))
    ax.tick_params(axis="both", length=0)
    ax.grid(False)

    if grid:
        ax.set_xticks([index - 0.5 for index in range(1, col_count)], minor=True)
        ax.set_yticks([index - 0.5 for index in range(1, row_count)], minor=True)
        ax.grid(which="minor", color=current["surface"]["border"], linewidth=current["marks"]["gridWidth"])
        ax.tick_params(which="minor", length=0)

    for spine in ax.spines.values():
        spine.set_color(current["surface"]["border"])
        spine.set_linewidth(current["marks"]["axisWidth"])

    if annotate:
        text_formatter = formatter or (lambda value: f"{value:g}")
        for row_index, row in enumerate(matrix):
            for col_index, value in enumerate(row):
                ax.text(
                    col_index,
                    row_index,
                    text_formatter(value),
                    ha="center",
                    va="center",
                    color=current["ink"]["primary"],
                    fontsize=current["typography"]["axisSize"],
                )

    if colorbar:
        colorbar_obj = ax.figure.colorbar(image, ax=ax, fraction=0.036, pad=0.035)
        colorbar_obj.outline.set_edgecolor(current["surface"]["border"])
        colorbar_obj.ax.tick_params(length=0, colors=current["ink"]["muted"], labelsize=current["typography"]["axisSize"])

    return image


def themed_boxplot(
    ax: Any,
    data: Sequence[Sequence[float]],
    *,
    labels: Optional[Sequence[str]] = None,
    colors: Optional[Sequence[str]] = None,
    widths: float = 0.48,
    showfliers: bool = False,
    style: Optional[dict[str, Any]] = None,
    **boxplot_kwargs: Any,
) -> dict[str, Any]:
    """Draw a low-contrast theme-aware boxplot."""

    current = style or resolve_style(backend="matplotlib")
    surface = current["surface"]
    ink = current["ink"]
    palette = current["scales"]["categorical"]
    fill_colors = list(colors) if colors else [palette[index % len(palette)] for index in range(len(data))]
    structural_color = ink["muted"]
    median_color = ink["muted"]

    kwargs = {
        "patch_artist": True,
        "widths": widths,
        "showfliers": showfliers,
        "boxprops": {"edgecolor": structural_color, "linewidth": 0.9, "alpha": 0.82},
        "whiskerprops": {"color": structural_color, "linewidth": 0.9, "alpha": 0.82},
        "capprops": {"color": structural_color, "linewidth": 0.9, "alpha": 0.82},
        "medianprops": {"color": median_color, "linewidth": 1.05, "alpha": 0.96},
        "flierprops": {"markeredgecolor": ink["muted"], "markerfacecolor": surface["plot"], "markersize": 3, "alpha": 0.55},
    }
    if labels is not None:
        kwargs["tick_labels"] = labels
    kwargs.update(boxplot_kwargs)
    box = ax.boxplot(data, **kwargs)
    for patch, color in zip(box["boxes"], fill_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
        patch.set_edgecolor(structural_color)
        patch.set_linewidth(0.9)
    return box


def themed_violinplot(
    ax: Any,
    data: Sequence[Sequence[float]],
    *,
    labels: Optional[Sequence[str]] = None,
    colors: Optional[Sequence[str]] = None,
    widths: float = 0.75,
    showmeans: bool = False,
    showmedians: bool = True,
    style: Optional[dict[str, Any]] = None,
    **violin_kwargs: Any,
) -> dict[str, Any]:
    """Draw a low-contrast theme-aware violin plot."""

    current = style or resolve_style(backend="matplotlib")
    surface = current["surface"]
    ink = current["ink"]
    palette = current["scales"]["categorical"]
    fill_colors = list(colors) if colors else [palette[index % len(palette)] for index in range(len(data))]
    structural_color = ink["muted"]
    median_color = ink["muted"]

    violin = ax.violinplot(
        data,
        widths=widths,
        showmeans=showmeans,
        showmedians=showmedians,
        **violin_kwargs,
    )
    for body, color in zip(violin["bodies"], fill_colors):
        body.set_facecolor(color)
        body.set_edgecolor(structural_color)
        body.set_linewidth(0.8)
        body.set_alpha(0.48)

    for key in ("cbars", "cmins", "cmaxes", "cmeans"):
        if key in violin:
            violin[key].set_color(structural_color)
            violin[key].set_linewidth(0.85)
            violin[key].set_alpha(0.82)
    if "cmedians" in violin:
        violin["cmedians"].set_color(median_color)
        violin["cmedians"].set_linewidth(1.05)
        violin["cmedians"].set_alpha(0.96)

    if labels is not None:
        ax.set_xticks(range(1, len(labels) + 1), labels)
    return violin


def add_notes(
    fig: Any,
    *,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    source: Optional[str] = None,
    caption: Optional[str] = None,
    x: float = 0.08,
    title_y: float = 0.955,
    subtitle_y: float = 0.925,
    footer_y: float = 0.025,
    reserve_layout: bool = True,
    style: Optional[dict[str, Any]] = None,
) -> None:
    """Add figure-level title, subtitle, and footer notes with reserved margins."""

    current = style or resolve_style(backend="matplotlib")
    typography = current["typography"]
    ink = current["ink"]
    actual_subtitle_y = _subtitle_y(title=title, subtitle=subtitle, subtitle_y=subtitle_y)

    if reserve_layout:
        _reserve_note_space(
            fig,
            title=title,
            subtitle=subtitle,
            source=source,
            caption=caption,
            title_y=title_y,
            subtitle_y=actual_subtitle_y,
            footer_y=footer_y,
            typography=typography,
        )

    if title:
        fig.text(
            x,
            title_y,
            title,
            ha="left",
            va="top",
            fontsize=typography["titleSize"],
            fontweight=typography["weightBold"],
            color=ink["primary"],
        )

    if subtitle:
        fig.text(x, actual_subtitle_y, subtitle, ha="left", va="top", fontsize=typography["subtitleSize"], color=ink["secondary"])

    footer = _note_text(source=source, caption=caption)
    if footer:
        fig.text(x, footer_y, footer, ha="left", va="bottom", fontsize=typography["captionSize"], color=ink["muted"])


def export_figure(
    fig: Any,
    output_base: Union[str, Path],
    *,
    formats: Optional[Iterable[str]] = None,
    dpi: Optional[int] = None,
    style: Optional[dict[str, Any]] = None,
) -> list[Path]:
    """Export a Matplotlib figure to PNG/SVG/PDF-style outputs."""

    current = style or resolve_style(backend="matplotlib")
    base = Path(output_base)
    if formats is None:
        formats = [base.suffix.lstrip(".") or "png"]
        base = base.with_suffix("")
    else:
        base = base.with_suffix("")

    base.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    bbox_inches = current["export"].get("bbox_inches", "tight")
    for fmt in formats:
        normalized_fmt = fmt.lower().lstrip(".")
        path = base.with_suffix(f".{normalized_fmt}")
        export_dpi = _export_dpi(dpi, current, fig if normalized_fmt in RASTER_FORMATS else None)
        fig.savefig(path, dpi=export_dpi, facecolor=current["surface"]["page"], bbox_inches=bbox_inches)
        if normalized_fmt == "png":
            _ensure_png_pixel_floor(fig, path, export_dpi, current, bbox_inches=bbox_inches)
        saved.append(path)
    return saved


def _note_text(*, source: Optional[str] = None, caption: Optional[str] = None) -> str:
    parts = []
    if source:
        parts.append(f"Source: {source}")
    if caption:
        parts.append(caption)
    return "  |  ".join(parts)


def _subtitle_y(*, title: Optional[str], subtitle: Optional[str], subtitle_y: float) -> float:
    if title and subtitle and subtitle_y >= 0.925:
        return 0.905
    return subtitle_y


def _reserve_note_space(
    fig: Any,
    *,
    title: Optional[str],
    subtitle: Optional[str],
    source: Optional[str],
    caption: Optional[str],
    title_y: float,
    subtitle_y: float,
    footer_y: float,
    typography: dict[str, Any],
) -> None:
    top = fig.subplotpars.top
    bottom = fig.subplotpars.bottom

    header_bottoms = []
    if title:
        header_bottoms.append(title_y - _figure_fraction_from_points(fig, typography["titleSize"] * 1.35))
    if subtitle:
        header_bottoms.append(subtitle_y - _figure_fraction_from_points(fig, typography["subtitleSize"] * 1.35))
    if header_bottoms:
        top = min(top, min(header_bottoms) - 0.03)

    if source or caption:
        footer_top = footer_y + _figure_fraction_from_points(fig, typography["captionSize"] * 1.35) + 0.03
        bottom = max(bottom, footer_top)

    if top > bottom + 0.15:
        fig.subplots_adjust(top=top, bottom=bottom)


def _figure_fraction_from_points(fig: Any, points: float) -> float:
    return points / (fig.get_figheight() * 72)


def _export_dpi(dpi: Optional[int], style: dict[str, Any], fig: Optional[Any] = None) -> int:
    configured = int(dpi or style["export"].get("dpi", MIN_RASTER_DPI))
    required = max(configured, MIN_RASTER_DPI)
    if fig is None:
        return required

    width_in, height_in = fig.get_size_inches()
    min_width, min_height = _raster_pixel_floor(style, fig)
    if width_in > 0:
        required = max(required, _ceil_div(min_width, width_in))
    if height_in > 0:
        required = max(required, _ceil_div(min_height, height_in))
    return required


def _raster_pixel_floor(style: dict[str, Any], fig: Any) -> tuple[int, int]:
    export = style["export"]
    if _visible_axes_count(fig) > 1:
        return (
            int(export.get("multiPanelMinRasterWidth", MULTI_PANEL_MIN_RASTER_WIDTH)),
            int(export.get("multiPanelMinRasterHeight", MULTI_PANEL_MIN_RASTER_HEIGHT)),
        )
    return (
        int(export.get("minRasterWidth", MIN_RASTER_WIDTH)),
        int(export.get("minRasterHeight", MIN_RASTER_HEIGHT)),
    )


def _ensure_png_pixel_floor(fig: Any, path: Path, dpi: int, style: dict[str, Any], *, bbox_inches: Optional[str]) -> None:
    target_width, target_height = _raster_pixel_floor(style, fig)
    width, height = _read_png_dimensions(path)
    if width >= target_width and height >= target_height:
        return

    scale = max(target_width / max(width, 1), target_height / max(height, 1))
    retry_dpi = int(dpi * scale + 1)
    fig.savefig(path, dpi=retry_dpi, facecolor=style["surface"]["page"], bbox_inches=bbox_inches)


def _read_png_dimensions(path: Path) -> tuple[int, int]:
    with path.open("rb") as handle:
        header = handle.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"Invalid PNG output: {path}")
    return int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")


def _visible_axes_count(fig: Any) -> int:
    return sum(1 for ax in fig.axes if ax.get_visible())


def _ceil_div(numerator: float, denominator: float) -> int:
    from math import ceil

    return int(ceil(numerator / denominator))


def _rounded_bar_path(x: float, value: float, width: float, *, radius_x: float, radius_y: float) -> Any:
    from matplotlib.path import Path

    left = x - width / 2
    right = x + width / 2
    baseline = 0.0
    top = value
    rx = min(radius_x, width / 2)
    ry = min(radius_y, abs(top - baseline) / 2)

    if value >= 0:
        vertices = [
            (left, baseline),
            (left, top - ry),
            (left, top),
            (left + rx, top),
            (right - rx, top),
            (right, top),
            (right, top - ry),
            (right, baseline),
            (left, baseline),
            (left, baseline),
        ]
    else:
        vertices = [
            (left, baseline),
            (right, baseline),
            (right, top + ry),
            (right, top),
            (right - rx, top),
            (left + rx, top),
            (left, top),
            (left, top + ry),
            (left, baseline),
            (left, baseline),
        ]
    codes = [
        Path.MOVETO,
        Path.LINETO,
        Path.CURVE3,
        Path.CURVE3,
        Path.LINETO,
        Path.CURVE3,
        Path.CURVE3,
        Path.LINETO,
        Path.LINETO,
        Path.CLOSEPOLY,
    ]
    return Path(vertices, codes)


def _matplotlib_font_config(font_family: str) -> tuple[str, list[str], list[str]]:
    """Convert a CSS-like font-family string into Matplotlib font fallback lists."""

    stack = [item.strip().strip("\"'") for item in font_family.split(",") if item.strip()]
    sans_fallbacks = ["Inter", "Avenir Next", "Helvetica Neue", "Arial", "DejaVu Sans"]
    serif_fallbacks = ["New York", "Charter", "Georgia", "Times New Roman", "DejaVu Serif"]
    generic = {item.lower() for item in stack}
    is_serif = bool(generic.intersection({"serif", "georgia", "charter", "new york", "times new roman"}))
    cleaned = [item for item in stack if item.lower() not in {"serif", "sans-serif", "sans serif"}]
    if is_serif:
        return "serif", sans_fallbacks, _dedupe(cleaned + serif_fallbacks)
    return "sans-serif", _dedupe(cleaned + sans_fallbacks), serif_fallbacks


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        key = value.lower()
        if key not in seen:
            seen.add(key)
            output.append(value)
    return output
