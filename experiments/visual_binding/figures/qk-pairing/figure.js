document.querySelectorAll("[data-tex]").forEach(n => katex.render(n.dataset.tex, n, { throwOnError: true }));
const INK = "#14212e", MUTED = "#5a6b7c", BLUE = "#1f66b3", ORANGE = "#c56316", LINE = "#dfe6ed";
const FUNCTIONS = ["x", "y", "\\tilde x^2", "\\tilde y^2"];
const shade = d3.scaleLinear([0, .15, .6], ["#f1f5f9", "#b5d0eb", BLUE]).interpolate(d3.interpolateLab).clamp(true);
const pct = v => `${Math.round(100 * v)}%`;
const tex = (svg, s, x, y, w = 40) => katex.render(s, svg.append("foreignObject").attr("x", x).attr("y", y).attr("width", w).attr("height", 28)
  .append("xhtml:div").attr("class", "f").node(), { throwOnError: true });
const text = (svg, s, x, y, o = {}) => svg.append("text").attr("x", x).attr("y", y).attr("dy", ".35em").attr("text-anchor", o.anchor || "start")
  .attr("font-size", o.size || 22).attr("font-weight", o.weight || 400).attr("fill", o.fill || INK).text(s);

// Both matrices in a row share the row labels on the left; both models share the column labels on top.
function matrix(node, m, { rows = false, columns = false, note = "" }) {
  const c = 64, x0 = rows ? 40 : 0, y0 = 34, svg = d3.select(node).append("svg").attr("width", x0 + 4 * c).attr("height", 330);
  FUNCTIONS.forEach((f, i) => {
    if (columns) tex(svg, f, x0 + i * c + (c - 40) / 2, 2);
    if (rows) tex(svg, f, -6, y0 + i * c + 19);
  });
  m.forEach((row, i) => row.forEach((v, j) => {
    svg.append("rect").attr("x", x0 + j * c + 1).attr("y", y0 + i * c + 1).attr("width", c - 2).attr("height", c - 2).attr("rx", 3).attr("fill", shade(v));
    if (v >= .01) text(svg, pct(v), x0 + j * c + c / 2, y0 + i * c + c / 2, { anchor: "middle", size: 20, fill: v > .28 ? "#fff" : INK });
  }));
  text(svg, `diagonal ${pct(d3.sum(m, (r, i) => r[i]))}${note}`, x0, y0 + 4 * c + 20, { fill: MUTED, size: 21 });
}

function rule(svg, x1, x2, y1, y2, color = LINE, width = 2) {
  return svg.append("line").attr("x1", x1).attr("x2", x2).attr("y1", y1).attr("y2", y2)
    .attr("stroke", color).attr("stroke-width", width);
}

function alignment(node, p) {
  const svg = d3.select(node).append("svg").attr("width", 540).attr("height", 330);
  const x = d3.scaleLog([1, 128], [72, 522]), y = d3.scaleLinear([0, 1], [286, 52]);
  svg.append("rect").attr("x", x(1)).attr("y", y(1)).attr("width", x(8) - x(1))
    .attr("height", y(0) - y(1)).attr("fill", "#eef3f8");
  for (const tick of [0, .5, 1]) {
    rule(svg, x(1), x(128), y(tick), y(tick));
    text(svg, pct(tick), x(1) - 10, y(tick), {anchor: "end", fill: MUTED});
  }
  for (const rank of [1, 2, 4, 8, 16, 32, 64, 128]) {
    text(svg, rank, x(rank), 311, {anchor: "middle", fill: rank === 8 ? INK : MUTED, weight: rank === 8 ? 700 : 400});
  }
  rule(svg, x(8), x(8), y(1), y(0), "#a4b4c4");
  const line = d3.line((d, j) => x(j + 1), y);
  const isotropic = p.input.map((_, i) => (i + 1) / p.input.length);
  for (const [v, color, dashed] of [[isotropic, BLUE, true], [p.random, ORANGE, true],
                                    [p.input, BLUE, false], [p.output, ORANGE, false]]) {
    svg.append("path").attr("d", line(v)).attr("stroke", color).attr("fill", "none")
      .attr("stroke-width", dashed ? 3 : 4.5).attr("stroke-dasharray", dashed ? "9 6" : null);
    svg.append("circle").attr("cx", x(8)).attr("cy", y(v[7])).attr("r", 5.5)
      .attr("stroke", color).attr("stroke-width", 3).attr("fill", dashed ? "white" : color);
  }
  text(svg, "Top 8", 0, 16, {weight: 600});
  text(svg, pct(p.input[7]) + " vs " + (100 * isotropic[7]).toFixed(1) + "%", 110, 16, {fill: BLUE, weight: 600});
  text(svg, pct(p.output[7]) + " vs " + pct(p.random[7]), 316, 16, {fill: ORANGE, weight: 600});
}

// Bars start at zero. The orthogonal change is the unit, so lengths compare directly.
function gain(node, ratios) {
  const svg = d3.select(node).append("svg").attr("width", 418).attr("height", 330);
  const x = d3.scaleLinear([0, 4.6], [0, 334]), h = 18, step = 88;
  [["Orthogonal", [1]], ["Score", ratios[0]], ["Fisher", ratios[1]]].forEach(([name, [value, lo, hi]], i) => {
    const y = 80 + i * step, mid = y + h / 2;
    text(svg, name, 0, y - 19, { fill: lo ? INK : MUTED });
    svg.append("rect").attr("x", x(0)).attr("y", y).attr("width", x(value) - x(0)).attr("height", h).attr("fill", lo ? "#8fb6df" : "#d3dbe3");
    if (lo) rule(svg, x(lo), x(hi), mid, mid, INK, 3);
    text(svg, lo ? value.toFixed(2) + "×" : "1×", x(hi || value) + 10, mid, lo ? { fill: BLUE, weight: 700, size: 27 } : { fill: MUTED });
  });
}

document.querySelectorAll(".model").forEach(row => {
  const m = DATA.models[row.dataset.model], add = () => row.appendChild(document.createElement("div"));
  add().innerHTML = '<p class="name">' + m.name + '<small>' + m.rope + '</small></p>';
  const columns = row.dataset.model === "0";
  matrix(add(), m.initial, { rows: true, columns, note: ", 3 seeds" });
  matrix(add(), m.trained, { columns });
  alignment(add(), m.panel);
  gain(add(), m.panel.ratios);
});
figureReady(["Schibsted Grotesk", "KaTeX_Main", "KaTeX_Math"]);
