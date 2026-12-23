# Notes for polished figures

Technical pitfalls and visual self-checks only. This file does not prescribe a style, palette, typeface or layout: each figure decides those for its own content. Conventions that hold within one experiment belong in that experiment's subfolder README.

## Page contract with `render.sh`

- A page lives in a subfolder, loads dependencies from `../vendor/` and `../export.js`, wraps the figure in one `.figure` element, and calls `figureReady([...faces])` after drawing.
- `figureReady` measures `.figure`, sets `@page` to that size with zero margin, and writes `body[data-ready]`. `render.sh` uses the height for the PNG window and fails if the hook never runs or any listed face did not load.
- Run `render.sh` from anywhere with paths relative to `figures/`. Outputs (`.png` at 2x, `.pdf`) land next to the page.

## Rendering layers

- Running text, panel headings, legends and annotations: HTML laid out with CSS grid or flex. Text then wraps, measures and exports reliably, and `.figure` can be sized for export.
- Mathematical notation: KaTeX, inline or display, in HTML. Inside SVG, embed KaTeX output through `foreignObject` only for short symbols.
- Data-bound marks (curves, axes, points, bands, custom geometry such as dials): SVG generated with a visualization library (D3 here), one SVG per panel. Short labels attached to marks, such as tick values or an angle next to a line, can stay in that SVG.
- Pixel grids such as heatmaps: a small canvas or SVG rects per panel (see Export for the PDF trade-off).
- Avoid a single page-sized SVG with hand-computed coordinates that also draws cards, paragraphs and legends: text does not wrap, math cannot render, and every layout change means recomputing positions.

## Offline rendering

- No remote URLs in pages. `render.sh` routes Chrome through a dead proxy, so a forgotten CDN link breaks the render instead of passing silently on a networked machine.
- Fonts: list every face the page relies on in `figureReady`. `document.fonts.check` is the evidence that a face loaded; a declared `font-family` or a successful build is not.
- Only list KaTeX faces on pages that render math. A page without math should not load KaTeX at all.
- Google Fonts CSS served to a modern user agent gives variable woff2 files split by unicode range. The vendored copies keep only the Latin subset; add other subsets if a figure needs characters outside it, and check with `document.fonts.check`.
- KaTeX's CSS lists woff2, woff and ttf sources. The vendored CSS keeps woff2 only, which Chrome uses.

## Export

- PNG: headless Chrome at `--force-device-scale-factor=2`, window width 1056 CSS px by default (`WIDTH=` overrides), height from the measured figure.
- PDF: `--print-to-pdf --no-pdf-header-footer`. Without the `@page` size from `figureReady` Chrome paginates onto Letter paper. `print-color-adjust: exact` keeps CSS backgrounds. Check that the result is one page with the expected media box.
- SVG stays vector in the PDF. Canvas content (for example, pixel heatmaps) is embedded as an image; use SVG rects if the figure must stay vector.
- macOS `sips` can rasterize a PDF for a quick look; its colors may look slightly muted because of color management. Compare against the PNG before blaming the PDF.

## Self-check after every render

Look at the PNG at full size, and at the PDF at least once.

- Text: no label overlaps a line, mark or other label; no heading or legend line ends with one orphaned word; nothing clipped at the figure edge.
- Math: KaTeX renders without errors; subscripts, fractions and inline symbols sit on the baseline; formulas do not break mid-expression (`white-space: nowrap` on inline math).
- Legends: every legend entry appears in the figure, and every encoding in the figure is explained by the legend or a direct label. Inline math inside a flex legend item needs its own text wrapper, or flex splits the sentence into columns.
- Layout: grid columns that hold wide content use `minmax(0, 1fr)`, or one panel can push its neighbor off the page.
- Numbers: every count or rate shown traces to the subfolder's `prepare_data.py` output, and values new to the figure (bootstraps, interpolations) are said to be new in a note or the subfolder README.
- A white halo (`paint-order: stroke`) does not reliably separate a label from a line running through it; move the label instead. Chrome also writes the outline to the PDF as a second copy of the text, which some viewers paint in the text color. Our previews did not show it. If a grid line must be cleared, put a plain block behind the label, as in `photo-stability`.
