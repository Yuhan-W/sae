document.querySelectorAll("[data-tex]").forEach(n => katex.render(n.dataset.tex, n, { throwOnError: true }));
document.querySelectorAll("[data-answer]").forEach(n => {
  const word = DATA.answers[n.dataset.answer];
  n.textContent = word[0].toUpperCase() + word.slice(1);
  n.classList.add(word);
});

// The 9 x 9 motion grid, to scale; the stars cover the grid points they stand on.
const positions = d3.select("#positions"), at = i => 112 + 28 * i, label = [[0, 0], [8, 0], [0, 8], [8, 8]];
positions.append("image").attr("href", "positions.png").attr("width", 448).attr("height", 448);
positions.selectAll("circle").data(d3.cross(d3.range(9), d3.range(9)).filter(([x, y]) => !label.some(([a, b]) => Math.hypot(x - a, y - b) < 1.2)))
  .join("circle").attr("cx", d => at(d[0])).attr("cy", d => at(d[1])).attr("r", 2.8).attr("fill", "#8fa3b8");
label.forEach(([x, y], i) => positions.append("foreignObject").attr("x", at(x) + (x ? 66 : -66) - 40).attr("y", at(y) - 25).attr("width", 80).attr("height", 50)
  .append("xhtml:div").attr("class", "point").each(function () { katex.render(`p_${i + 1}`, this); }));

// Measured attention over the scene, each map scaled to its own peak, as in circuit-overview.
document.querySelectorAll("[data-attention]").forEach(n => {
  const values = DATA.attention[n.dataset.attention], id = "scene-" + n.dataset.attention, cell = 13, peak = d3.max(values), svg = d3.select(n);
  svg.append("clipPath").attr("id", id).append("rect").attr("width", 208).attr("height", 208).attr("rx", 7);
  const g = svg.append("g").attr("clip-path", `url(#${id})`);
  g.append("image").attr("href", "scene-pale.png").attr("width", 208).attr("height", 208);
  g.selectAll("rect").data(values).join("rect").attr("x", (d, i) => i % 16 * cell).attr("y", (d, i) => Math.floor(i / 16) * cell)
    .attr("width", cell).attr("height", cell).attr("fill", "#1f66b3").attr("fill-opacity", d => .92 * (d / peak) ** .8)
    .attr("stroke", "#fff").attr("stroke-opacity", .22).attr("stroke-width", .6);
});
figureReady(["Schibsted Grotesk", "KaTeX_Main", "KaTeX_Math"]);
