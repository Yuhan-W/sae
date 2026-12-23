const tex = (s, node) => katex.render(s, node, { throwOnError: true });
document.querySelectorAll("[data-tex]").forEach(n => tex(n.dataset.tex, n));
const BLUE = "#1f66b3", GRAY = "#8496a8", REST = "#e3e9ef", RUNS = ["random", "trained"];
const pct = v => `${(100 * v).toFixed(v < .00995 ? 1 : 0)}%`;
const add = (parent, tag, cls) => d3.select(parent).append(tag).attr("class", cls || null).node();

// Position colors as in ../qk-geometry and ../address-cutoffs.
const TOP = d3.interpolateLab("#2d3a8c", "#1b998b"), BOTTOM = d3.interpolateLab("#c8553d", "#e3b23c");
const COL = DATA.positions.map(([x, y]) => d3.interpolateLab(TOP((x + 4) / 8), BOTTOM((x + 4) / 8))((y + 4) / 8));
const at = new Map(DATA.positions.map(([x, y], i) => [`${x},${y}`, i]));
const edges = DATA.positions.flatMap(([x, y], i) => [at.get(`${x + 1},${y}`), at.get(`${x},${y + 1}`)].filter(j => j !== undefined).map(j => [i, j]));
function lattice(node, points, W, H) {
  const ex = d3.extent(points, p => p[0]), ey = d3.extent(points, p => p[1]);
  const s = Math.min((W - 10) / (ex[1] - ex[0]), (H - 10) / (ey[1] - ey[0]));
  const X = p => W / 2 + (p[0] - (ex[0] + ex[1]) / 2) * s, Y = p => H / 2 + (p[1] - (ey[0] + ey[1]) / 2) * s;
  const svg = d3.select(node).append("svg").attr("width", W).attr("height", H).style("display", "block").style("margin", "0 auto 4px");
  edges.forEach(e => svg.append("path").attr("d", "M" + e.map(i => `${X(points[i])} ${Y(points[i])}`).join("L")).attr("stroke", d3.interpolateLab(COL[e[0]], COL[e[1]])(.5)).attr("stroke-width", 1.7).attr("stroke-linecap", "round"));
  points.forEach((p, i) => svg.append("circle").attr("cx", X(p)).attr("cy", Y(p)).attr("r", 3.6).attr("fill", COL[i]));
}
const fixed = v => (v < 0 ? "−" : "") + Math.abs(v).toFixed(2).replace(/^0/, "");
const range = v => { const [a, b] = d3.extent(v).map(fixed); return a === b ? a : `${a} to ${b}`; };

function bars(node, cover, named) {
  const W = 280, x = d3.scaleLinear([0, 1], [0, W]);
  [["keys", "\\widetilde T"], ["queries", "Q"], ["scores", "C"]].forEach(([name, symbol], i) => {
    const [h, v] = cover[i], line = add(node, "p"), label = add(line, "span", "label");
    if (named) { label.append(`${name} `); tex(symbol, add(label, "span")); }
    add(line, "b", "h").textContent = pct(h); add(line, "b", "v").textContent = pct(v);
    const svg = d3.select(node).append("svg").attr("width", W).attr("height", 16);
    [[0, 1, REST], [0, h, BLUE], [h, h + v, GRAY]].forEach(([a, b, c]) => svg.append("rect").attr("x", x(a)).attr("width", x(b) - x(a)).attr("height", 16).attr("fill", c));
  });
}

const NAMES = ["x", "y", "x^2", "y^2"], tint = d3.scaleLinear([0, .6], ["#eef3f8", BLUE]).interpolate(d3.interpolateLab).clamp(true);
// Names appear once: columns above the first card, rows left of the first matrix.
function matrix(node, pair, rows, columns) {
  const L = rows ? 34 : 0, c = 57, svg = d3.select(node).append("svg").attr("width", L + 4 * c).attr("height", 4 * c);
  const name = (s, x, y, w, h) => tex(s, svg.append("foreignObject").attr("x", x).attr("y", y).attr("width", w).attr("height", h).append("xhtml:div").attr("class", "m").node());
  NAMES.forEach((s, i) => { if (columns) name(s, L + i * c, -33, c, 30); if (rows) name(s, -4, i * c + 14, L, 30); });
  pair.forEach((r, i) => r.forEach((v, j) => {
    svg.append("rect").attr("x", L + j * c + 1).attr("y", i * c + 1).attr("width", c - 2).attr("height", c - 2).attr("rx", 3).attr("fill", tint(v));
    if (v >= .01) svg.append("text").attr("x", L + (j + .5) * c).attr("y", (i + .5) * c + 7).attr("text-anchor", "middle").style("fill", v > .3 ? "#fff" : "#14212e").text(pct(v));
  }));
}

d3.range(3).forEach(() => { const h = add(".heads", "div", "halves"); add(h, "span").textContent = "random initialization"; add(h, "span").textContent = "trained"; });
document.querySelectorAll(".model").forEach((card, n) => {
  const m = DATA.models[n];
  add(card, "p", "name").textContent = m.name;
  const [a, b, c] = d3.range(3).map(() => add(card, "div", "halves"));
  RUNS.forEach((run, i) => {
    const box = add(a, "div"), r = m.address[run].r;
    lattice(box, m.address[run].grid, 236, 232);
    const note = add(box, "p", "note");
    ["x", "y"].forEach((axis, k) => { const s = add(note, "span"); tex(`r_${axis}`, add(s, "span")); s.append(` ${range(r.map(v => v[k]))}`); });
    bars(add(b, "div", "bars"), m[run].cover, !i);
    const mat = add(c, "div", "matrix");
    matrix(mat, m[run].pair, !i, !n);
    add(mat, "p", i ? "note" : "note named").textContent = `diagonal ${pct(m[run].diagonal)}`;
  });
});
{
  const svg = d3.select(".places"), s = d3.scaleLinear([-4, 4], [3, 41]);
  DATA.positions.forEach((p, i) => svg.append("circle").attr("cx", s(p[0])).attr("cy", s(p[1])).attr("r", 1.9).attr("fill", COL[i]));
}
figureReady(["Schibsted Grotesk", "KaTeX_Main", "KaTeX_Math"]);
