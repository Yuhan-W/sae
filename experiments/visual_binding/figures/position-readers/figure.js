// Position colors and lattice marks are those of ../address-cutoffs. Each lattice is scaled to fit its column.
const TOP = d3.interpolateLab("#2d3a8c", "#1b998b"), BOTTOM = d3.interpolateLab("#c8553d", "#e3b23c");
const COL = DATA.positions.map(([x, y]) => d3.interpolateLab(TOP((x + 4) / 8), BOTTOM((x + 4) / 8))((y + 4) / 8));
const at = new Map(DATA.positions.map(([x, y], i) => [`${x},${y}`, i]));
const pairs = DATA.positions.flatMap(([x, y], i) => [at.get(`${x + 1},${y}`), at.get(`${x},${y + 1}`)].filter(j => j !== undefined).map(j => [i, j]));
const fixed = v => (v < 0 ? "\u2212" : "") + Math.abs(v).toFixed(2).replace(/^0/, "");
const WIDTH = 180, HEIGHT = 216;

function lattice(node, points) {
  const [x, y] = [0, 1].map(k => d3.extent(points, p => p[k])), s = Math.min((WIDTH - 10) / (x[1] - x[0]), (HEIGHT - 10) / (y[1] - y[0]));
  const X = p => WIDTH / 2 + (p[0] - (x[0] + x[1]) / 2) * s, Y = p => HEIGHT / 2 + (p[1] - (y[0] + y[1]) / 2) * s;
  const svg = d3.select(node).append("svg").attr("width", WIDTH).attr("height", HEIGHT);
  pairs.forEach(([i, j]) => svg.append("path").attr("d", `M${X(points[i])} ${Y(points[i])}L${X(points[j])} ${Y(points[j])}`)
    .attr("stroke", d3.interpolateLab(COL[i], COL[j])(.5)).attr("stroke-width", 1.8).attr("stroke-linecap", "round"));
  points.forEach((p, i) => svg.append("circle").attr("cx", X(p)).attr("cy", Y(p)).attr("r", 3.6).attr("fill", COL[i]));
}

document.querySelectorAll("section").forEach((node, n) => {
  const m = DATA.models[n], add = (parent, tag, cls) => d3.select(parent).append(tag).attr("class", cls || null);
  add(node, "p", "name").html(`${m.name}<small>${m.position}</small>`);
  const runs = add(node, "div", "runs").node();
  const box = Object.fromEntries([["random", "random initialization"], ["trained", "trained"]].map(([run, title]) => {
    const group = add(runs, "div", run).node();
    add(group, "h2").text(title);
    return [run, add(group, "div", "steps").node()];
  }));
  [["random", "probe", "after RoPE", m.init.K.grid, m.init_r_all.K], ["trained", "probe", "before RoPE", m.trained.K_pre.grid, [m.trained.K_pre.r]],
   ["trained", "probe", "after RoPE", m.trained.K.grid, [m.trained.K.r]], ["trained", "query", "after RoPE", m.trained.dQ.grid, [m.trained.dQ.r]]].forEach(([run, reader, when, grid, r]) => {
    const step = add(box[run], "div", "step").node(), [a, b] = d3.extent(r, v => v[0]).map(fixed);
    add(step, "h3").html(`${reader}<small>${when}</small>`);
    lattice(step, grid);
    const p = add(step, "p");
    katex.render("r_x", p.append("span").node(), { throwOnError: true });
    p.append("b").text(a === b ? a : `${a} to ${b}`);
  });
});
figureReady(["Schibsted Grotesk", "KaTeX_Main", "KaTeX_Math"]);
