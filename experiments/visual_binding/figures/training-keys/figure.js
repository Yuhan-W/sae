document.querySelectorAll("[data-tex]").forEach(n => katex.render(n.dataset.tex, n, { throwOnError: true }));
const diverge = d3.scaleLinear([-1, -.5, 0, .5, 1], ["#23507c", "#9bb4d2", "#f5f5f3", "#dba2b5", "#992d59"]).interpolate(d3.interpolateLab);
const TOP = d3.interpolateLab("#2d3a8c", "#1b998b"), BOTTOM = d3.interpolateLab("#c8553d", "#e3b23c");
const COL = DATA.positions.map(([x, y]) => d3.interpolateLab(TOP((x + 4) / 8), BOTTOM((x + 4) / 8))((y + 4) / 8));
const at = new Map(DATA.positions.map(([x, y], i) => [`${x},${y}`, i]));
const mix = (a, b) => d3.interpolateLab(COL[a], COL[b])(.5);
const pairs = [];
DATA.positions.forEach(([x, y], i) => {
  const r = at.get(`${x + 1},${y}`), d = at.get(`${x},${y + 1}`);
  if (r !== undefined) pairs.push([i, r]);
  if (d !== undefined) pairs.push([i, d]);
});

function heat(node, values, n, size) {
  const c = size / n, svg = d3.select(node).append("svg").attr("width", size).attr("height", size);
  svg.selectAll("rect").data(values).join("rect").attr("x", (d, i) => i % n * c).attr("y", (d, i) => Math.floor(i / n) * c)
    .attr("width", (d, i) => c + (i % n < n - 1 ? .6 : 0)).attr("height", (d, i) => c + (i < n * (n - 1) ? .6 : 0)).attr("fill", diverge);
}
// Position values in reading order: rows from top to bottom.
const ordered = v => d3.range(81).map(i => v[at.get(`${i % 9 - 4},${Math.floor(i / 9) - 4}`)]);
const label = m => `<p class="name">${m.name}<small>${m.rope}</small></p>`;
const pct = v => `${Math.round(100 * v)}%`;

const fixed = v => (v < 0 ? "\u2212" : "") + Math.abs(v).toFixed(2).replace(/^0/, "");
const range = v => { const [a, b] = d3.extent(v).map(fixed); return a === b ? a : `${a} to ${b}`; };

function lattice(node, points, W, H) {
  const ex = d3.extent(points, p => p[0]), ey = d3.extent(points, p => p[1]);
  const s = Math.min((W - 14) / (ex[1] - ex[0]), (H - 14) / (ey[1] - ey[0]));
  const X = p => W / 2 + (p[0] - (ex[0] + ex[1]) / 2) * s, Y = p => H / 2 + (p[1] - (ey[0] + ey[1]) / 2) * s;
  const svg = d3.select(node).append("svg").attr("width", W).attr("height", H);
  pairs.forEach(e => svg.append("path").attr("d", "M" + e.map(i => `${X(points[i])} ${Y(points[i])}`).join("L")).attr("stroke", mix(...e)).attr("stroke-width", 1.8).attr("stroke-linecap", "round"));
  points.forEach((p, i) => svg.append("circle").attr("cx", X(p)).attr("cy", Y(p)).attr("r", 4).attr("fill", COL[i]));
}

document.querySelectorAll(".model").forEach(row => {
  const m = DATA.models[row.dataset.model], add = (parent, cls) => d3.select(parent).append("div").attr("class", cls).node();
  add(row, "side").innerHTML = label(m);
  for (const run of ["init0", "trained"]) {
    const box = add(row, "maps"), k = m.modes[run];
    k.maps.forEach((v, i) => { const f = add(box, "map"); heat(f, ordered(v), 9, 162); d3.select(f).append("p").text(pct(k.share[i])); });
  }
  for (const run of ["init", "trained"]) {
    const box = add(row, "address"), a = m.address, r = run === "init" ? a.init_r_all : [a.trained.r];
    lattice(box, a[run].grid, 350, 350);
    const line = add(box, "r");
    ["x", "y"].forEach((axis, i) => { const s = d3.select(line).append("span"); katex.render(`r_${axis}`, s.append("span").node()); s.append("span").text(" " + range(r.map(v => v[i]))); });
  }
});
// Position key: a picture frame with the 81 places the object visits. No mesh, so it does not read as a result.
(() => {
  const key = d3.select(".side").append("div").attr("class", "key");
  const svg = key.append("svg").attr("width", 118).attr("height", 118), s = d3.scaleLinear([-4, 4], [15, 103]);
  svg.append("rect").attr("x", .75).attr("y", .75).attr("width", 116.5).attr("height", 116.5).attr("rx", 4).attr("fill", "none").attr("stroke", "#b7c3ce").attr("stroke-width", 1.5);
  DATA.positions.forEach((p, i) => svg.append("circle").attr("cx", s(p[0])).attr("cy", s(p[1])).attr("r", 3.4).attr("fill", COL[i]));
  key.append("span").html("object position<br>in the image");
})();
figureReady(["Schibsted Grotesk", "KaTeX_Main", "KaTeX_Math"]);
