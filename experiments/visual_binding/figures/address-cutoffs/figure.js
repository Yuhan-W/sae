// Position colors and lattice marks are those of ../coordinate-pairing.
const TOP = d3.interpolateLab("#2d3a8c", "#1b998b"), BOTTOM = d3.interpolateLab("#c8553d", "#e3b23c");
const COL = DATA.positions.map(([x, y]) => d3.interpolateLab(TOP((x + 4) / 8), BOTTOM((x + 4) / 8))((y + 4) / 8));
const at = new Map(DATA.positions.map(([x, y], i) => [`${x},${y}`, i]));
const pairs = DATA.positions.flatMap(([x, y], i) => [at.get(`${x + 1},${y}`), at.get(`${x},${y + 1}`)].filter(j => j !== undefined).map(j => [i, j]));
const fixed = v => (v < 0 ? "\u2212" : "") + Math.abs(v).toFixed(2).replace(/^0/, "");
const HEIGHT = 236, MIN_WIDTH = 84;

// One scale per model, and a common vertical origin, so growth across cutoffs is visible.
function lattice(node, points, scale, top) {
  const [x0, x1] = d3.extent(points, p => p[0]), W = Math.max(MIN_WIDTH, (x1 - x0) * scale + 10);
  const X = p => W / 2 + (p[0] - (x0 + x1) / 2) * scale, Y = p => 5 + (p[1] - top) * scale;
  const svg = d3.select(node).append("svg").attr("width", W).attr("height", HEIGHT);
  pairs.forEach(([i, j]) => svg.append("path").attr("d", `M${X(points[i])} ${Y(points[i])}L${X(points[j])} ${Y(points[j])}`)
    .attr("stroke", d3.interpolateLab(COL[i], COL[j])(.5)).attr("stroke-width", 1.8).attr("stroke-linecap", "round"));
  points.forEach((p, i) => svg.append("circle").attr("cx", X(p)).attr("cy", Y(p)).attr("r", 3.6).attr("fill", COL[i]));
}

document.querySelectorAll("section").forEach((node, n) => {
  const m = DATA.models[n], add = (parent, tag, cls) => d3.select(parent).append(tag).attr("class", cls || null);
  add(node, "p", "name").html(`${m.name}<small>${m.rope}</small>`);
  const box = add(node, "div", "steps").node(), [top, bottom] = d3.extent(m.steps.flatMap(s => s.grid.map(p => p[1])));
  const scale = (HEIGHT - 10) / (bottom - top);
  m.steps.forEach((s, i) => {
    const step = add(box, "div", "step").node();
    add(step, "h3").text(s.k === 128 ? "all 128" : i ? s.k : `${s.k} modes`);
    lattice(step, s.grid, scale, top);
    const p = add(step, "p");
    katex.render("r_x", p.append("span").node(), { throwOnError: true });
    p.append("b").text(fixed(s.r[0]));
  });
});

figureReady(["Schibsted Grotesk", "KaTeX_Main", "KaTeX_Math"]);
