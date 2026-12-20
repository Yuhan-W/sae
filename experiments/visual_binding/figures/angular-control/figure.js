// Shared drawing code for the angular-control figure components.
// Reads window.DATA (data.js, written by prepare_data.py).
const D = window.DATA;
const C = { low: "#3d5bd9", mid: "#e3a21a", high: "#12917f", other: "#d4d5da", ink: "#1d1f24", muted: "#6b6e76", faint: "#a3a5ab", rule: "#e6e6ea" };
const ORDER = ["low", "mid", "high", "other"];
const TARGETS = ["low", "mid", "high"];
const rad = a => a * Math.PI / 180;

function renderMath() {
  document.querySelectorAll(".m").forEach(el => katex.render(el.textContent, el, { throwOnError: true }));
}

// Object markers mirror the rendered shapes: square, circle, triangle.
function shape(g, kind, size) {
  const color = C[kind];
  if (kind === "low") g.append("rect").attr("x", -size).attr("y", -size).attr("width", 2 * size).attr("height", 2 * size).attr("rx", 2).attr("fill", color);
  if (kind === "mid") g.append("circle").attr("r", size * 1.1).attr("fill", color);
  if (kind === "high") g.append("path").attr("d", d3.symbol(d3.symbolTriangle, size * size * 3.4)()).attr("fill", color);
  return g;
}

function swatch(kind) {
  const s = d3.create("svg").attr("width", 16).attr("height", 16);
  shape(s.append("g").attr("transform", "translate(8,8)"), kind, 6);
  return s.node().outerHTML;
}

function tick(dashed) {
  return `<svg width="22" height="12"><line x1="0" x2="22" y1="6" y2="6" stroke="${dashed ? C.faint : C.ink}" stroke-width="${dashed ? 1.2 : 1.5}" ${dashed ? 'stroke-dasharray="1.5 3.5"' : ""}/></svg>`;
}

function block(color) {
  return `<svg width="14" height="14"><rect width="14" height="14" rx="2" fill="${color}"/></svg>`;
}

// Quarter dial: origin bottom-left, angles measured up from the horizontal.
// Ring wedges stack, from the inside out, the share of scenes each color wins.
function dial(node, key, gap, opt) {
  const { width, ro, r1, r2, ox, oy, obj } = opt;
  const height = r2 + oy + 30, base = height - oy;
  const svg = d3.select(node).append("svg").attr("width", width).attr("height", height);
  const P = (a, r) => [ox + r * Math.cos(rad(a)), base - r * Math.sin(rad(a))];
  const arc = (r0, r1_, a0, a1) => d3.arc()({ innerRadius: r0, outerRadius: r1_, startAngle: rad(90 - a0), endAngle: rad(90 - a1) });
  const at = `translate(${ox},${base})`;
  const g = svg.append("g");
  g.append("line").attr("x1", ox).attr("y1", base).attr("x2", ox + r2 + 14).attr("y2", base).attr("stroke", C.rule);
  g.append("line").attr("x1", ox).attr("y1", base).attr("x2", ox).attr("y2", base - r2 - 14).attr("stroke", C.rule);
  g.append("path").attr("d", arc(ro, ro, 0, 90)).attr("transform", at).attr("fill", "none").attr("stroke", C.rule).attr("stroke-dasharray", "2 4");
  [45 - gap / 2, 45 + gap / 2].forEach(a => {
    const [x0, y0] = P(a, 24), [x1, y1] = P(a, r2 + 8);
    g.append("line").attr("x1", x0).attr("y1", y0).attr("x2", x1).attr("y2", y1).attr("stroke", C.faint).attr("stroke-dasharray", "1.5 3.5");
  });
  const curve = D.curves[`${key}-${gap}`];
  curve.low.forEach((p, i) => {
    let r = r1;
    ORDER.forEach(k => {
      const h = curve[k][i].m * (r2 - r1);
      if (h > 0.01) g.append("path").attr("d", arc(r, r + h, p.a - 2.15, p.a + 2.15)).attr("transform", at).attr("fill", C[k]);
      r += h;
    });
  });
  curve.handover.forEach(a => {
    if (a == null) return;
    const [x0, y0] = P(a, r1 - 10), [x1, y1] = P(a, r2 + 10), [tx, ty] = P(a, r2 + 22);
    g.append("line").attr("x1", x0).attr("y1", y0).attr("x2", x1).attr("y2", y1).attr("stroke", C.ink).attr("stroke-width", 1.5);
    g.append("text").attr("x", tx).attr("y", ty + 4).attr("font-size", 13).attr("font-weight", 600).attr("fill", C.ink).text(`${Math.round(a)}°`);
  });
  const tgt = { low: 45 - gap, mid: 45, high: 45 + gap };
  Object.entries(tgt).forEach(([k, a]) => {
    const [x, y] = P(a, ro);
    shape(g.append("g").attr("transform", `translate(${x},${y})`), k, obj);
  });
  g.append("circle").attr("cx", ox).attr("cy", base).attr("r", obj).attr("fill", "#fff").attr("stroke", C.ink).attr("stroke-width", 1.5);
}

// One row per scene group, one column per command; cells show the winning color.
function strip(node, key, gap, opt) {
  const S = D.scenes[`${key}-${gap}`];
  const order = d3.range(S.win.length).sort((i, j) => d3.sum(S.win[i]) - d3.sum(S.win[j]) || i - j);
  const { cw, ch } = opt, top = 24, W = 17 * cw + 20, H = top + order.length * ch;
  const svg = d3.select(node).append("svg").attr("width", W).attr("height", H + 20);
  const angles = d3.range(5, 90, 5), tgt = [45 - gap, 45, 45 + gap];
  tgt.forEach((a, k) => shape(svg.append("g").attr("transform", `translate(${angles.indexOf(a) * cw + cw / 2},${top - 12})`), TARGETS[k], 5));
  order.forEach((i, r) => {
    S.win[i].forEach((w, c) => svg.append("rect").attr("x", c * cw + 0.5).attr("y", top + r * ch + 0.5).attr("width", cw - 1).attr("height", ch - 1).attr("fill", C[ORDER[w]]));
    const cx = 17 * cw + 10, cy = top + r * ch + ch / 2;
    if (S.fixed[i]) svg.append("circle").attr("cx", cx).attr("cy", cy).attr("r", 2.6).attr("fill", C.ink);
    else if (S.oracle[i]) svg.append("circle").attr("cx", cx).attr("cy", cy).attr("r", 2.3).attr("fill", "none").attr("stroke", C.ink).attr("stroke-width", 1);
  });
  [5, 45, 85].forEach(a => svg.append("text").attr("x", angles.indexOf(a) * cw + cw / 2).attr("y", H + 15).attr("text-anchor", "middle").attr("font-size", 12).attr("fill", C.faint).text(`${a}°`));
}

// Joint and per-target accuracy against target spacing (grid = 45°).
function spacing(node, opt) {
  const { W, H } = opt, m = { t: 14, r: 70, b: 40, l: 36 };
  const svg = d3.select(node).append("svg").attr("width", W).attr("height", H);
  const gaps = [45, 30, 20], file = { 45: "0", 30: "30", 20: "20" };
  const x = d3.scalePoint(gaps, [m.l + 48, W - m.r]), y = d3.scaleLinear([0, 1], [H - m.b, m.t]);
  [0, .5, 1].forEach(v => {
    svg.append("line").attr("x1", m.l).attr("x2", W - m.r + 10).attr("y1", y(v)).attr("y2", y(v)).attr("stroke", C.rule);
    svg.append("text").attr("x", m.l - 8).attr("y", y(v) + 4).attr("text-anchor", "end").attr("font-size", 12).attr("fill", C.faint).text(`${v * 100}%`);
  });
  gaps.forEach(gp => svg.append("text").attr("x", x(gp)).attr("y", H - m.b + 20).attr("text-anchor", "middle").attr("font-size", 12.5).attr("fill", C.muted).text(`${gp}°`));
  svg.append("text").attr("x", (x(45) + x(20)) / 2).attr("y", H - 2).attr("text-anchor", "middle").attr("font-size", 12.5).attr("fill", C.muted).text("spacing between targets");
  const line = d3.line().x(d => x(d.gp)).y(d => y(d.v));
  [["multi", null], ["single", "4 3"]].forEach(([k, dash]) => {
    const s = gp => D.summary[`${k}-${file[gp]}`];
    const per = gaps.map(gp => ({ gp, v: s(gp).rate[0] })), joint = gaps.map(gp => ({ gp, v: s(gp).all_three / 48 }));
    svg.insert("path", ":first-child").attr("d", line(per)).attr("fill", "none").attr("stroke", C.faint).attr("stroke-width", 1.5).attr("stroke-dasharray", dash);
    svg.append("path").attr("d", line(joint)).attr("fill", "none").attr("stroke", C.ink).attr("stroke-width", 2).attr("stroke-dasharray", dash);
    joint.forEach(d => svg.append("circle").attr("cx", x(d.gp)).attr("cy", y(d.v)).attr("r", 3.5).attr("fill", C.ink).attr("stroke", "#fff").attr("stroke-width", 1.5));
  });
  const left = (v, txt, dy = 4, color = C.ink, weight = 600) => svg.append("text").attr("x", x(45) - 9).attr("y", y(v) + dy).attr("text-anchor", "end").attr("font-size", 12.5).attr("font-weight", weight).attr("fill", color).text(txt);
  left(D.summary["multi-0"].all_three / 48, "Q");
  left(D.summary["single-0"].all_three / 48, "L21");
  svg.append("circle").attr("cx", x(45)).attr("cy", y(17 / 24)).attr("r", 3.5).attr("fill", "#fff").attr("stroke", C.ink).attr("stroke-width", 1.3);
  left(17 / 24, "12-05 grid", -9, C.muted, 400);
  const right = (v, txt, color) => svg.append("text").attr("x", x(20) + 9).attr("y", y(v) + 4).attr("font-size", 12.5).attr("fill", color).text(txt);
  right(D.summary["multi-20"].rate[0], "per target", C.muted);
  right((D.summary["multi-20"].all_three + D.summary["single-20"].all_three) / 96, "all three", C.ink);
}
