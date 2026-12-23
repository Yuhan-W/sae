document.querySelectorAll("[data-tex]").forEach(n => katex.render(n.dataset.tex, n, { throwOnError: true }));
const GRAY = "#8496a8", BLUE = "#1f66b3";
const pct = v => `${(100 * v).toFixed(v < .0995 ? 1 : 0)}%`;

// The nine places, then the scores read both ways. One cell appears in both blocks.
{
  const W = 597, H = 448, top = .125, fit = v => (v - top) / (1 - 2 * top);
  const places = [.25, .5, .75].flatMap(y => [.25, .5, .75].map(x => [x * W, fit(y) * H]));
  d3.select(".photo").append("svg").attr("width", W).attr("height", H).selectAll("circle").data(places).join("circle")
    .attr("cx", d => d[0]).attr("cy", d => d[1]).attr("r", 8).attr("fill", "#fff");
  const block = (name, w, h, n, x, y, cw, ch) => {
    const box = d3.select(`.${name}`);
    d3.range(9).forEach(i => {
      const cell = box.append("div");
      cell.append("img").attr("src", `${name === "fields" ? "field" : "tuning"}-${i}.png`);
      if (i === n) cell.append("svg").attr("width", w).attr("height", h).append("rect").attr("x", x).attr("y", y).attr("width", cw).attr("height", ch);
    });
  };
  // Target at the upper right, patch at the middle right.
  const cw = 192 / 24, ch = 144 / 18;
  block("fields", 192, 144, 2, 18 * cw - 2, (12 - 3) * ch - 2, cw + 4, ch + 4);
  block("tuning", 144, 144, 5, 8 * 16 - 1, 1, 16, 16);
}

// Each mode is a function of target position, drawn as a surface. Up and orange are high.
const TURN = -.42, TILT = .55, LIFT = 1.9;
const shade = d3.scaleLinear([-1, 0, 1], ["#8294a8", "#f4f5f6", "#f29434"]).interpolate(d3.interpolateRgb);
function surface(node, z, W, H, axes) {
  const flat = d3.range(81).map(i => [i % 9 - 4, Math.floor(i / 9) - 4]);
  const view = ([x, y], h) => {
    const u = x * Math.cos(TURN) - y * Math.sin(TURN), v = x * Math.sin(TURN) + y * Math.cos(TURN);
    return [u, v * Math.sin(TILT) - h * Math.cos(TILT), v];
  };
  const p = flat.map((q, i) => view(q, LIFT * z[i])), s = W / 11.9;
  const cells = d3.range(64).map(i => { const a = Math.floor(i / 8) * 9 + i % 8; return [a, a + 1, a + 10, a + 9]; });
  const svg = d3.select(node).append("svg").attr("width", W).attr("height", H);
  cells.sort((a, b) => d3.mean(a, i => p[i][2]) - d3.mean(b, i => p[i][2])).forEach(c => {
    const color = shade(d3.mean(c, i => z[i]));
    svg.append("path").attr("d", "M" + c.map(i => `${W / 2 + p[i][0] * s} ${H / 2 + p[i][1] * s}`).join("L") + "Z")
      .attr("fill", color).attr("stroke", d3.color(color).darker(.45)).attr("stroke-width", .8).attr("stroke-linejoin", "round");
  });
  // Name the two coordinates once, beside the front and left edges.
  if (axes) [["x", 76, 2, 24], ["y", 36, -14, 8]].forEach(([name, i, dx, dy]) => svg.append("text").attr("class", "axis")
    .attr("x", W / 2 + p[i][0] * s + dx).attr("y", H / 2 + p[i][1] * s + dy).attr("text-anchor", "middle").text(name));
}
document.querySelectorAll(".modes").forEach((card, i) => {
  const model = DATA.models[i];
  d3.select(card).append("p").attr("class", "name").text(model.name);
  ["random", "trained"].forEach(tag => {
    const group = d3.select(card).append("div").attr("class", `group ${tag}`);
    model.modes[tag].forEach((z, j) => {
      const f = group.append("figure");
      surface(f.node(), z, 146, 144, !i && !j && tag === "random");
      f.append("figcaption").text(pct(model.share[tag][j]));
    });
  });
});

// Cumulative score energy of the leading modes.
document.querySelectorAll(".plot").forEach((node, i) => {
  const W = node.clientWidth, H = node.clientHeight, m = { l: 76, r: 28, t: 62, b: 40 }, model = DATA.models[i];
  const svg = d3.select(node).append("svg").attr("width", W).attr("height", H);
  const x = d3.scalePoint(d3.range(1, 9), [m.l + 14, W - m.r - 14]), y = d3.scaleLinear([0, 1], [H - m.b, m.t]);
  svg.append("text").attr("class", "name").attr("x", 20).attr("y", 34).text(model.name);
  svg.append("text").attr("x", W - m.r).attr("y", 34).attr("text-anchor", "end").html(`cumulative, first <tspan class="axis">m</tspan> modes`);
  [0, .5, 1].forEach(v => {
    svg.append("path").attr("d", `M${m.l} ${y(v)}H${W - m.r}`).attr("stroke", v ? "#e6ebf0" : "#b7c3ce");
    svg.append("text").attr("x", m.l - 10).attr("y", y(v) + 7).attr("text-anchor", "end").text(100 * v + (v === 1 ? "%" : ""));
  });
  d3.range(1, 9).forEach(d => svg.append("text").attr("x", x(d)).attr("y", H - 13).attr("text-anchor", "middle").text(d));
  const line = d3.line((d, j) => x(j + 1), y);
  Object.entries(model.curves).forEach(([run, v]) => {
    const color = run === "trained" ? BLUE : GRAY;
    svg.append("path").attr("d", line(v)).attr("fill", "none").attr("stroke", color).attr("stroke-width", run === "trained" ? 3 : 2);
    svg.append("g").attr("fill", color).selectAll("circle").data(v).join("circle").attr("cx", (d, j) => x(j + 1)).attr("cy", y).attr("r", run === "trained" ? 5.5 : 4);
  });
});
figureReady(["Schibsted Grotesk", "KaTeX_Main", "KaTeX_Math"]);
