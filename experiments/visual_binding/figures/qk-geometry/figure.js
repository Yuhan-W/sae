document.querySelectorAll("[data-tex]").forEach(n => katex.render(n.dataset.tex, n, { throwOnError: true }));
const diverge = d3.scaleLinear([-1, -.5, 0, .5, 1], ["#23507c", "#9bb4d2", "#f5f5f3", "#dba2b5", "#992d59"]).interpolate(d3.interpolateLab);
const TOP = d3.interpolateLab("#2d3a8c", "#1b998b"), BOTTOM = d3.interpolateLab("#c8553d", "#e3b23c");
const COL = DATA.positions.map(([x, y]) => d3.interpolateLab(TOP((x + 4) / 8), BOTTOM((x + 4) / 8))((y + 4) / 8));
const at = new Map(DATA.positions.map(([x, y], i) => [`${x},${y}`, i]));
const mix = (a, b) => d3.interpolateLab(COL[a], COL[b])(.5);
const pairs = [], cells = [];
DATA.positions.forEach(([x, y], i) => {
  const r = at.get(`${x + 1},${y}`), d = at.get(`${x},${y + 1}`), o = at.get(`${x + 1},${y + 1}`);
  if (r !== undefined) pairs.push([i, r]);
  if (d !== undefined) pairs.push([i, d]);
  if (o !== undefined) cells.push([i, r, o, d]);
});

// Orthographic view of a surface: x to the right, y toward the reader, curvature up.
const TURN = -.42, TILT = .5;
const project = ([x, y, z]) => {
  const u = x * Math.cos(TURN) - y * Math.sin(TURN), v = x * Math.sin(TURN) + y * Math.cos(TURN);
  return [u, v * Math.sin(TILT) - z * Math.cos(TILT), v * Math.cos(TILT) + z * Math.sin(TILT)];
};
function surface(node, points, W, H) {
  const floor = d3.min(points, p => p[2]) - .22;
  const top = points.map(project), shade = points.map(p => project([p[0], p[1], floor]));
  const all = top.concat(shade), ex = d3.extent(all, p => p[0]), ey = d3.extent(all, p => p[1]);
  const s = Math.min((W - 12) / (ex[1] - ex[0]), (H - 12) / (ey[1] - ey[0]));
  const X = p => W / 2 + (p[0] - (ex[0] + ex[1]) / 2) * s, Y = p => H / 2 + (p[1] - (ey[0] + ey[1]) / 2) * s;
  const svg = d3.select(node).append("svg").attr("width", W).attr("height", H);
  const poly = (pts, c) => "M" + c.map(i => `${X(pts[i])} ${Y(pts[i])}`).join("L") + "Z";
  svg.append("path").attr("d", cells.map(c => poly(shade, c)).join("")).attr("fill", "#e9eef3").attr("stroke", "#e9eef3");
  const depth = c => d3.mean(c, i => top[i][2]);
  const marks = cells.map(c => ({ d: depth(c) - .02, c })).concat(pairs.map(e => ({ d: depth(e), e })), points.map((p, i) => ({ d: top[i][2] + .01, i })));
  marks.sort((a, b) => a.d - b.d).forEach(m => {
    if (m.c) svg.append("path").attr("d", poly(top, m.c)).attr("fill", mix(m.c[0], m.c[2])).attr("fill-opacity", .16);
    else if (m.e) svg.append("path").attr("d", `M${X(top[m.e[0]])} ${Y(top[m.e[0]])}L${X(top[m.e[1]])} ${Y(top[m.e[1]])}`).attr("stroke", mix(...m.e)).attr("stroke-width", 1.8).attr("stroke-linecap", "round");
    else svg.append("circle").attr("cx", X(top[m.i])).attr("cy", Y(top[m.i])).attr("r", 3.6).attr("fill", COL[m.i]);
  });
}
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
  for (const key of ["q", "pre", "post"]) {
    const cell = add(row, "cell");
    surface(cell, m[key].points, 320, 276);
    d3.select(cell).append("p").attr("class", "share").text(`${pct(d3.sum(m[key].share.slice(0, 3)))} of variance`);
  }
  const joint = add(row, "cell"), j = m.joint;
  const strip = (title, maps, n, share) => {
    const box = add(joint, "band");
    d3.select(box).append("h3").html(title);
    const s = add(box, "strip");
    maps.forEach((v, i) => { const f = add(s, "map"); heat(f, v, n, 107); if (share) d3.select(f).append("p").text(pct(share[i])); });
  };
  strip("amount in <i>q</i>, by object position", j.maps.map(ordered), 9);
  strip("scores it gives over the image", j.fields, j.side, j.share);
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
