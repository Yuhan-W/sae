document.querySelectorAll("[data-tex]").forEach(n => katex.render(n.dataset.tex, n, { throwOnError: true }));
const diverge = d3.scaleLinear([-1, -.5, 0, .5, 1], ["#23507c", "#9bb4d2", "#f5f5f3", "#dba2b5", "#992d59"]).interpolate(d3.interpolateLab);
const at = new Map(DATA.positions.map(([x, y], i) => [`${x},${y}`, i]));

function heat(node, values, n, size) {
  const c = size / n, svg = d3.select(node).append("svg").attr("width", size).attr("height", size);
  svg.selectAll("rect").data(values).join("rect").attr("x", (d, i) => i % n * c).attr("y", (d, i) => Math.floor(i / n) * c)
    .attr("width", (d, i) => c + (i % n < n - 1 ? .6 : 0)).attr("height", (d, i) => c + (i < n * (n - 1) ? .6 : 0)).attr("fill", diverge);
}
// Position values in reading order: rows from top to bottom.
const ordered = v => d3.range(81).map(i => v[at.get(`${i % 9 - 4},${Math.floor(i / 9) - 4}`)]);
const label = m => `<p class="name">${m.name}<small>${m.rope}</small></p>`;
const pct = v => `${Math.round(100 * v)}%`;

document.querySelectorAll(".model").forEach(row => {
  const m = DATA.models[row.dataset.model], add = (parent, cls) => d3.select(parent).append("div").attr("class", cls).node();
  add(row, "side").innerHTML = label(m);
  for (const run of ["init0", "trained"]) {
    const box = add(row, "maps"), k = m.modes[run];
    k.maps.forEach((v, i) => { const f = add(box, "map"); heat(f, ordered(v), 9, 162); d3.select(f).append("p").text(pct(k.share[i])); });
  }
});
figureReady(["Schibsted Grotesk", "KaTeX_Main", "KaTeX_Math"]);
