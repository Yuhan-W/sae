document.querySelectorAll("[data-tex]").forEach(n => katex.render(n.dataset.tex, n, { throwOnError: true }));
const svg = d3.select("#circuit"), C = { stream: "#b7c3ce", red: "#b8352b", violet: "#6b4fb0", blue: "#1f66b3", slate: "#7f93a8", teal: "#0f7a6c", ink: "#14212e" };
document.querySelectorAll("[data-answer]").forEach(n => {
  const word = DATA.answers[n.dataset.answer];
  n.textContent = word[0].toUpperCase() + word.slice(1);
  n.classList.add(word);
});
const defs = svg.append("defs");
Object.entries(C).forEach(([id, fill]) => defs.append("marker").attr("id", id).attr("viewBox", "0 0 10 10").attr("refX", 8).attr("refY", 5)
  .attr("markerWidth", 5.5).attr("markerHeight", 5.5).attr("orient", "auto").append("path").attr("d", "M0 0L10 5L0 10Z").attr("fill", fill));

// Rows are residual streams, bands are decoder layers; the same reading as slide 1.
const Y = { last: 255, word: 455, img: 915 }, X = { pick: 410, relay: 500, q: 676, v: 752 }, TOP = 208, BOTTOM = 970;
const card = name => { const n = document.querySelector(name); return { t: n.offsetTop, b: n.offsetTop + n.offsetHeight, r: n.offsetLeft + n.offsetWidth }; };
const band = (x, w, fill, stroke) => svg.append("rect").attr("x", x).attr("y", TOP).attr("width", w).attr("height", BOTTOM - TOP).attr("rx", 14).attr("fill", fill).attr("stroke", stroke).attr("stroke-width", 1.5);
const path = (d, color, width, arrow) => svg.append("path").attr("d", d).attr("fill", "none").attr("stroke", C[color]).attr("stroke-width", width).attr("stroke-linecap", arrow ? "butt" : "round").attr("marker-end", arrow ? `url(#${color})` : null);
const dot = (x, y, r, color) => svg.append("circle").attr("cx", x).attr("cy", y).attr("r", r).attr("fill", C[color]).attr("stroke", "#fff").attr("stroke-width", 3);
band(376, 68, "#fffaf9", "#efcfc8");
band(458, 338, "#f3f7fc", "#d3e0ee");
path(`M366 ${Y.last}H${X.v - 14}`, "stream", 5);
path(`M366 ${Y.word}H${X.relay}`, "stream", 5);
path(`M360 ${Y.img}H${X.v - 34}`, "stream", 5);

const draw = () => {
  const c1 = card(".c1"), c2 = card(".c2"), c3 = card(".c3"), c4 = card(".c4"), route = (c3.t + c3.b) / 2;
  path(`M${X.pick} ${Y.word}V${c1.t}`, "red", 2).attr("stroke-dasharray", "4 4").attr("stroke-linecap", "butt");
  dot(X.pick, Y.word, 13, "red");
  path(`M${X.relay} ${Y.word}V${c2.b}`, "violet", 3);
  path(`M${X.relay} ${c2.t}V${Y.last + 5}`, "violet", 3, true);
  dot(X.relay, Y.word, 9, "violet");
  path(`M${X.q} ${Y.last + 3}V${Y.word - 30}`, "blue", 3, true);
  path(`M${X.q} ${Y.word + 28}V${c3.t - 2}`, "blue", 3, true);
  path(`M${X.q} ${Y.img - 28}V${c3.b + 2}`, "slate", 3, true);
  path(`M${c3.r} ${route}H${X.v - 4}`, "blue", 3, true);
  path(`M${X.v} ${Y.img - 28}V${c4.b + 2}`, "teal", 3, true);
  path(`M${X.v} ${c4.t}V${Y.last + 16}`, "teal", 3, true);
};
svg.append("circle").attr("cx", X.v).attr("cy", Y.last).attr("r", 13).attr("fill", "#fff").attr("stroke", C.slate).attr("stroke-width", 3);
path(`M${X.v - 7} ${Y.last}H${X.v + 7}M${X.v} ${Y.last - 7}V${Y.last + 7}`, "slate", 3);
path(`M${X.v + 14} ${Y.last}H810`, "ink", 3, true);

// Scene with the measured attention, drawn as on slide 1; each scene is scaled to its own peak.
function drawScene(target, id, values, x, y, size) {
  const cell = size / 16, peak = d3.max(values);
  target.append("clipPath").attr("id", id).append("rect").attr("x", x).attr("y", y).attr("width", size).attr("height", size).attr("rx", 11);
  const g = target.append("g").attr("clip-path", `url(#${id})`);
  g.append("image").attr("href", "scene.png").attr("x", x).attr("y", y).attr("width", size).attr("height", size);
  g.selectAll("rect").data(values).join("rect").attr("x", (d, i) => x + i % 16 * cell).attr("y", (d, i) => y + Math.floor(i / 16) * cell)
    .attr("width", cell).attr("height", cell).attr("fill", C.blue).attr("fill-opacity", d => .75 * (d / peak) ** .8)
    .attr("stroke", "#fff").attr("stroke-opacity", .22).attr("stroke-width", .6);
}
drawScene(svg, "scene-cube", DATA.attention.cube, 56, 660, 310);
document.querySelectorAll("[data-attention]").forEach(n => drawScene(d3.select(n), "scene-" + n.dataset.attention, DATA.attention[n.dataset.attention], 0, 0, 208));
document.fonts.ready.then(() => { draw(); figureReady(["Schibsted Grotesk", "KaTeX_Main", "KaTeX_Math"]); });
