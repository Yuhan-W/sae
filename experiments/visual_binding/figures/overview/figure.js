const N = 16, BLUE = "#17479e";
const ANSWER = { red: "#c23b30", green: "#2c8542" };
const change = d3.scaleLinear([-1, -.5, 0, .5, 1], ["#d9622b", "#f0b08c", "#fcfbfa", "#8fb0de", BLUE]).clamp(true);
const peak = d3.max(Object.values(DATA.attention).flat());
const opacity = t => .84 * Math.pow(t, .55);  // attention relative to the shared maximum

// Inner edges of scene 00, traced on the 896 px render. Outlines are projected from the meshes.
const EDGES = ["M155 226L189 300L302 277M189 300V386", "M269 581A60 41 0 0 0 388 581", "M675 505L714 690"];
const OUTLINES = DATA.objects.map(o => "M" + o.silhouette.map(p => p.map(v => v * 2)).join("L") + "Z");

function panel(node) {
  return d3.select(node).insert("svg", ":first-child").attr("viewBox", "0 0 896 896");
}
function cells(svg, values, paint) {
  const side = 896 / N;
  svg.append("g").attr("shape-rendering", "crispEdges").selectAll("rect").data(values).join("rect")
    .attr("x", (v, i) => i % N * side).attr("y", (v, i) => Math.floor(i / N) * side)
    .attr("width", side).attr("height", side).each(function (v) { paint(d3.select(this), v); });
}

document.querySelectorAll("[data-scene]").forEach(node => {
  const svg = panel(node);
  svg.append("image").attr("href", "scene.png").attr("width", 896).attr("height", 896);
  cells(svg, DATA.attention[node.dataset.scene], (r, v) => r.attr("fill", BLUE).attr("fill-opacity", opacity(v / peak)));
});

document.querySelectorAll("[data-field]").forEach(node => {
  const values = DATA.fields[node.dataset.field], svg = panel(node);
  const limit = d3.quantile(values.map(Math.abs).sort(d3.ascending), .985);  // own scale per map
  cells(svg, values, (r, v) => r.attr("fill", change(v / limit)));
  svg.append("g").attr("fill", "none").attr("stroke", "#1b2430").attr("stroke-width", 7).attr("stroke-linejoin", "round")
    .selectAll("path").data([...OUTLINES, ...EDGES]).join("path").attr("d", d => d);
});

document.querySelectorAll("[data-answer]").forEach(node => {
  const word = DATA.answers[node.dataset.answer];
  node.textContent = word;
  node.style.color = ANSWER[word];
});
document.querySelectorAll("[data-tex]").forEach(node => katex.render(node.dataset.tex, node));

const ramp = (selector, color) => document.querySelector(selector).style.background =
  `linear-gradient(90deg, ${d3.range(0, 1.001, .05).map(color).join(",")})`;
ramp(".attention", t => d3.interpolateRgb("#ececeb", BLUE)(opacity(t)));
ramp(".change", t => change(2 * t - 1));

figureReady(["Schibsted Grotesk", "KaTeX_Main", "KaTeX_Math"]);
