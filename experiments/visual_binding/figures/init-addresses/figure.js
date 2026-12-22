// init-addresses.html: effective addresses of a moving object, random initialization (init0) vs trained,
// for Qwen2-VL and LLaVA-1.5. Rows: K-only ridge fit on post-rotation keys; natural query differences on the
// same keys. Nodes and edges take the colour of the object's physical position; edges join grid neighbours.
const D = window.DATA;
const GHOST = "#d6dade";
const T = 300, PAD = 14;
const tex = (s, el) => katex.render(s, el, { throwOnError: true });
const G = d3.select("#grid");
const at = (col, row, cls, span = 1) => G.append("div").attr("class", cls || null).style("grid-column", `${col} / span ${span}`).style("grid-row", row);
const COLS = { qwen: [2, 3], llava: [5, 6] };

/* Bivariate position colour: corners blended in Lab, x across, y down */
const TOP = d3.interpolateLab("#2d3a8c", "#1b998b"), BOTTOM = d3.interpolateLab("#c8553d", "#e3b23c");
const posColor = (x, y) => d3.interpolateLab(TOP((x + 4) / 8), BOTTOM((x + 4) / 8))((y + 4) / 8);
const COL = D.positions.map(p => posColor(...p));
const EDGES = [];
for (let i = 0; i < 81; i++) { if (i % 9 < 8) EDGES.push([i, i + 1]); if (i < 72) EDGES.push([i, i + 9]); }

function mesh(svg, pts, s, { edgeOpacity = .9, width = 1.25, r = 2.5, ghost = false } = {}) {
  EDGES.forEach(([a, b]) => svg.append("line").attr("x1", s(pts[a][0])).attr("y1", s(pts[a][1])).attr("x2", s(pts[b][0])).attr("y2", s(pts[b][1]))
    .attr("stroke", ghost ? GHOST : d3.interpolateLab(COL[a], COL[b])(.5)).attr("stroke-width", ghost ? 1.6 : width)
    .attr("stroke-opacity", ghost ? 1 : edgeOpacity).attr("stroke-linecap", "round"));
  if (!ghost) pts.forEach((p, i) => svg.append("circle").attr("cx", s(p[0])).attr("cy", s(p[1])).attr("r", r).attr("fill", COL[i]));
}

function lattice(parent, grid, { ghost = null, tangled = false } = {}) {
  const svg = parent.append("svg").attr("width", T).attr("height", T);
  const m = d3.max(ghost ? grid.concat(ghost) : grid, p => Math.max(Math.abs(p[0]), Math.abs(p[1])));
  // leave room at the bottom left for the numbers
  const s = d3.scaleLinear([-m, m], [PAD, T - PAD - 18]);
  const g = svg.append("g").attr("transform", "translate(9,0)");
  if (ghost) mesh(g, ghost, s, { ghost: true });
  mesh(g, grid, s, { edgeOpacity: tangled ? .45 : .9 });
}

const f2 = v => (v < 0 ? "−" : "") + Math.abs(v).toFixed(2).replace(/^0/, "");
const range = vals => { const a = d3.min(vals), b = d3.max(vals); return f2(a) === f2(b) ? f2(a) : `${f2(a)} to ${f2(b)}`; };

/* Position key, top left, drawn like the lattices */
(() => {
  const k = at(1, 1, "key"), n = 8, step = 6.5;
  const svg = k.append("svg").attr("width", n * step + 6).attr("height", n * step + 6).append("g").attr("transform", "translate(3,3)");
  mesh(svg, D.positions.map(([x, y]) => [x, y]), d3.scaleLinear([-4, 4], [0, n * step]), { width: 1.1, r: 2 });
  k.append("div").text("position");
})();

/* Headers */
D.models.forEach(m => {
  at(COLS[m.key][0], 1, "group", 2).html(`${m.name}<small>${m.position}</small>`);
  at(COLS[m.key][0], 2, "col", 2).text("random initialization  →  trained");
});

/* Rows */
[["K", "K", "object keys,<br>ridge readout"], ["dQ", "\\Delta Q", "query change,<br>same keys"]].forEach(([reader, sym, what], k) => {
  const row = 3 + k;
  const lab = at(1, row, "row");
  tex(sym, lab.append("div").attr("class", "sym").node());
  lab.append("div").attr("class", "what").html(what);
  D.models.forEach(m => {
    const [ci, ct] = COLS[m.key];
    const ti = at(ci, row, "tile");
    lattice(ti, m.init[reader].grid, { tangled: m.key === "llava" });
    const all = m.init_r_all[reader];
    ti.append("div").attr("class", "r").html(`<span>x ${range(all.map(r => r[0]))}</span><span>y ${range(all.map(r => r[1]))}</span>`);
    const ghost = m.key === "llava" && reader === "K" ? m.trained.K_pre.grid : null;
    const tt = at(ct, row, "tile");
    lattice(tt, m.trained[reader].grid, { ghost });
    const tr = m.trained[reader].r;
    tt.append("div").attr("class", "r").html((ghost ? `<span class="note">grey: before rotation, x ${f2(m.trained.K_pre.r[0])}</span>` : "") +
      `<span>x ${f2(tr[0])}</span><span>y ${f2(tr[1])}</span>`);
  });
});

at(2, 5, "foot", 5).text("x, y: correlation with physical position at 64 held-out off-axis sites. Random initialization: lattice from draw 1, numbers span three draws.");

figureReady(["KaTeX_Main", "KaTeX_Math", "Schibsted Grotesk"]);
