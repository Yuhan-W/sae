const FROZEN = "#1f66b3", BEST = "#8496a8", H = 250;
const COLOR = [["#9dc0e6", "#1f66b3"], ["#c3ccd5", "#66798b"]]; // axis, then synthetic and photo keys
const LIMIT = [.4, .9], TICKS = [[0, .2, .4], [0, .4, .8]]; // one scale per axis, shared by both models
const pct = v => `${Math.round(100 * v)}%`;

// One dot per photograph in each row.
function transfer(node, m) {
  const svg = d3.select(node).append("svg").attr("width", 590).attr("height", H), x = d3.scaleLinear([.92, .97], [14, 480]), base = H - 42;
  svg.append("text").attr("class", "name").attr("x", 2).attr("y", 38).text(m.name);
  [.92, .93, .94, .95, .96, .97].forEach(v => {
    svg.append("path").attr("d", `M${x(v)} 62V${base}`).attr("stroke", "#e6ebf0");
    svg.append("text").attr("x", x(v)).attr("y", H - 14).attr("text-anchor", "middle").text(v < .97 ? Math.round(100 * v) : pct(v));
  });
  [["frozen", FROZEN, 98], ["best", BEST, 168]].forEach(([key, color, y]) => {
    const dots = m[key].map(v => ({ x: x(v), y, v }));
    d3.forceSimulation(dots).force("x", d3.forceX(d => x(d.v)).strength(1)).force("y", d3.forceY(y).strength(.09)).force("c", d3.forceCollide(5.2)).stop().tick(400);
    svg.append("g").attr("fill", color).selectAll("circle").data(dots).join("circle").attr("cx", d => x(d.v)).attr("cy", d => d.y).attr("r", 4.7);
    svg.append("text").attr("class", "value").attr("x", 580).attr("y", y + 8).attr("text-anchor", "end").style("fill", key === "best" ? "#66798b" : color).text(`${(100 * d3.mean(m[key])).toFixed(1)}%`);
  });
}

function spectrum(node, m, axis) {
  const W = axis ? 410 : 650, svg = d3.select(node).append("svg").attr("width", W).attr("height", H);
  const x = d3.scaleLinear([1, 16], [74, W - 16]), y = d3.scaleLinear([0, LIMIT[axis]], [H - 42, 34]);
  svg.append("rect").attr("x", x(8.5)).attr("width", x(16.5) - x(8.5)).attr("y", 22).attr("height", H - 64).attr("fill", "#f1f5f9");
  TICKS[axis].forEach((v, i) => {
    svg.append("path").attr("d", `M${x(.5)} ${y(v)}H${x(16.5)}`).attr("stroke", v ? "#e6ebf0" : "#b7c3ce");
    svg.append("text").attr("x", x(.5) - 10).attr("y", y(v) + 7).attr("text-anchor", "end").text(i === 2 ? pct(v) : 100 * v);
  });
  [1, 4, 8, 12, 16].forEach(v => svg.append("text").attr("x", x(v)).attr("y", H - 14).attr("text-anchor", "middle").text(v));
  ["synthetic", "natural"].forEach((keys, i) => {
    const v = m.share[keys][axis], color = COLOR[axis][i], peak = m.peak[keys][axis];
    svg.append("path").attr("d", d3.line((d, j) => x(j + 1), y)(v)).attr("fill", "none").attr("stroke", color).attr("stroke-width", 2.6).attr("stroke-linejoin", "round");
    svg.append("g").attr("fill", color).selectAll("circle").data(v).join("circle").attr("cx", (d, j) => x(j + 1)).attr("cy", y).attr("r", 4.6);
    if (axis && peak !== m.peak.natural[axis]) throw new Error("vertical peaks differ");
    if (axis && v[0] < Math.max(m.share.synthetic[1][0], m.share.natural[1][0])) return; // one label for the shared peak
    const label = svg.append("text").attr("class", "value").attr("x", x(peak) + 14).attr("y", y(v[peak - 1]) + (axis ? 8 : 2)).style("fill", axis ? "#66798b" : ["#5f93cb", "#1f66b3"][i]).text(`mode ${peak}`);
    labels.push([label, peak > 8 ? "#f1f5f9" : "#fff"]);
  });
}

// Clear the grid line behind each label with a plain block. An outlined text (paint-order) prints solid in some PDF viewers.
const labels = [];
document.fonts.ready.then(() => labels.forEach(([label, fill]) => {
  const b = label.node().getBBox();
  d3.select(label.node().parentNode).insert("rect", () => label.node()).attr("x", b.x - 3).attr("y", b.y + 4).attr("width", b.width + 6).attr("height", b.height - 8).attr("fill", fill);
}));
document.querySelectorAll(".model").forEach((card, n) => {
  const add = () => card.appendChild(document.createElement("div"));
  transfer(add(), DATA.models[n]);
  [0, 1].forEach(axis => spectrum(add(), DATA.models[n], axis));
});
figureReady(["Schibsted Grotesk"]);
