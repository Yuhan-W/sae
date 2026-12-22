// laplace-modes.html: one row per feature. Fields of both models with their parts from smoothness
// ranks 1–4 and 9–16, then heat strips of score energy over key ranks in smoothness and gain order.
// Fields carry the diverging score colours; in the strips hue marks the model and depth the energy.
const D = window.DATA;
const MUTED = "#6b7280";
const MODEL = { qwen: "#5446b8", llava: "#e0892b" };
// body[data-part] selects a paper version with larger text: "fields" draws a and b, "gain" draws c alone.
const PART = document.body.dataset.part, PAPER = !!PART, GAIN_ONLY = PART === "gain";
const TILE = PAPER ? 112 : 118, CW = PAPER ? 366 : 372, RANKS = 16, ROW = GAIN_ONLY ? 74 : TILE + (PAPER ? 24 : 19);
const FS = PAPER ? { peak: 13.5, text: 15 } : { peak: 11, text: 12 };
const pct = v => `${Math.round(100 * v)}%`;
const TEX = { x: "x", y: "y", "x^2": "\\tilde x^{2}", "y^2": "\\tilde y^{2}" };
const tex = (s, el) => katex.render(s, el, { throwOnError: true });
const short = m => m.name.replace("-7B", "");
const diverge = d3.scaleLinear([-1, -.5, 0, .5, 1], ["#23507c", "#9bb4d2", "#f5f5f3", "#dba2b5", "#992d59"]).interpolate(d3.interpolateLab);
const color = v => diverge(Math.max(-1, Math.min(1, v)));
const G = d3.select("#grid");
const at = (col, span, cls) => G.append("div").attr("class", cls || null).style("grid-column", `${col} / span ${span}`);
// grid columns: 1 label | 2–4 Qwen | 5 gap | 6–8 LLaVA | 9 gap | 10 smoothness | 11 gap | 12 gain
const MODEL_COL = [2, 6];
const STRIPS = GAIN_ONLY ? [[2, "gain"]] : PART === "fields" ? [[10, "smooth"]] : [[10, "smooth"], [12, "gain"]];
const HEAD = { smooth: ["b", "Energy by smoothness rank", "smoothest first"], gain: ["c", "Energy by gain rank", "highest gain first"] };

function field(parent, values, n) {
  const p = TILE / n;
  const svg = parent.append("svg").attr("width", TILE).attr("height", TILE).attr("shape-rendering", "crispEdges");
  values.forEach((v, i) => svg.append("rect").attr("x", (i % n) * p).attr("y", Math.floor(i / n) * p)
    .attr("width", p + (PAPER && i % n < n - 1 ? .6 : .05)).attr("height", p + (PAPER && i < n * (n - 1) ? .6 : .05)).attr("fill", color(v)));
}

/* Header rows, written once */
if (!GAIN_ONLY) at(2, 7, "panel").html("<b>a</b>Score fields");
STRIPS.forEach(([c, order]) => at(c, 1, "panel").html((GAIN_ONLY ? "" : `<b>${HEAD[order][0]}</b>`) + HEAD[order][1]));
if (!GAIN_ONLY) D.models.forEach((m, k) => at(MODEL_COL[k], 3, "group").html(`${short(m)}<small>${m.key === "qwen" ? "multimodal RoPE" : "1D raster RoPE"}</small>`));
at(STRIPS[0][0], PAPER ? 1 : 3, "group").html(D.models.map(m => `<span class="key"><i style="background:${MODEL[m.key]}"></i>${short(m)}</span>`).join(""));
if (!GAIN_ONLY) MODEL_COL.forEach(c => ["full field", "ranks 1–4", "ranks 9–16"].forEach((t, i) => at(c + i, 1, "sub").text(t)));
STRIPS.forEach(([c, order]) => at(c, 1, "sub").text(HEAD[order][2] + (PAPER ? ";  +n%: ranks 17–128" : "")));

/* Heat strips: one strip per model. Hue marks the model, depth of colour the score energy per rank.
   Ranks 1–16 one cell each; the energy in ranks 17–128 is printed as a total after the strip.
   Power scale (exponent 0.75), saturating at 50%. */
const TAIL = PAPER ? 50 : 44;
const xs = d3.scaleBand(d3.range(1, RANKS + 1).map(String), [8, CW - TAIL]).paddingInner(.08);
const cx = s => xs(String(s)) + xs.bandwidth() / 2;
const CAP = .5, SH = GAIN_ONLY ? 28 : PAPER ? 45 : 46, SGAP = 5, STOP = PAPER ? 5 : 8;
const RAMP = {
  qwen: d3.interpolateLab("#f6f5fc", "#5446b8"), qwenDeep: d3.interpolateLab("#5446b8", "#231a63"),
  llava: d3.interpolateLab("#fdf6ec", "#e0892b"), llavaDeep: d3.interpolateLab("#e0892b", "#7a3c06"),
};
const GAMMA = .75;
const depth = v => Math.pow(Math.min(1, v / CAP), GAMMA);
const tint = (key, v) => { const t = depth(v); return t < .6 ? RAMP[key](t / .6) : RAMP[key + "Deep"]((t - .6) / .4); };
function strips(parent, j, order) {
  const svg = parent.classed("strip", true).append("svg").attr("width", CW).attr("height", ROW);
  D.models.forEach((m, k) => {
    const f = m.features[j], y = STOP + k * (SH + SGAP);
    const vals = f[order].slice(0, RANKS), peak = d3.maxIndex(vals);
    vals.map((v, i) => [String(i + 1), v]).forEach(([s, v]) => svg.append("rect").attr("x", xs(s)).attr("y", y).attr("width", xs.bandwidth()).attr("height", SH).attr("rx", 1.5).attr("fill", tint(m.key, v)));
    svg.append("text").attr("x", cx(peak + 1)).attr("y", y + SH / 2 + 4).attr("text-anchor", "middle").attr("font-size", FS.peak).attr("font-weight", 600)
      .attr("fill", depth(vals[peak]) > .45 ? "#fff" : "#1d2530").text(Math.round(100 * vals[peak]));
    svg.append("text").attr("x", CW - TAIL + 8).attr("y", y + SH / 2 + 4).attr("font-size", FS.text).attr("fill", MUTED).text(`+${pct(f[order + "_tail"])}`);
  });
  // ranks 1–4 and 9–16 marked under the strips, as in a
  if (order === "smooth") [[1, 4, "1–4"], [9, 16, "9–16"]].forEach(([a, b, t]) => {
    const x0 = xs(String(a)), x1 = xs(String(b)) + xs.bandwidth(), yb = STOP + 2 * SH + SGAP + 7;
    svg.append("path").attr("d", `M${x0},${yb - 3}V${yb}H${x1}V${yb - 3}`).attr("fill", "none").attr("stroke", MUTED).attr("stroke-width", 1);
    if (j === 0) svg.append("text").attr("x", (x0 + x1) / 2).attr("y", yb + (PAPER ? 15 : 13)).attr("text-anchor", "middle").attr("font-size", PAPER ? FS.text : 11.5).attr("fill", MUTED).text(`ranks ${t}`);
  });
}

/* Feature rows */
D.features.forEach((f, j) => {
  tex(TEX[f], at(1, 1, "feat").node());
  if (!GAIN_ONLY) D.models.forEach((m, k) => {
    const s = m.features[j];
    [[s.full, null], [s.bands[0], s.band_share[0]], [s.bands[2], s.band_share[2]]].forEach(([vals, share], i) => {
      const t = at(MODEL_COL[k] + i, 1, "tile");
      field(t, vals, m.grid);
      t.append("div").attr("class", "pct").text(share === null ? "" : pct(share));
    });
  });
  STRIPS.forEach(([c, order]) => strips(at(c, 1).style("align-self", "start"), j, order));
});

/* Foot: colour ramp under the fields; rank axis and size key under the strips */
(() => {
  if (!GAIN_ONLY) {
    const f = at(2, 7, "foot");
    f.append("span").text("score lower");
    const w = 200, sv = f.append("svg").attr("width", w).attr("height", 11);
    const grad = sv.append("defs").append("linearGradient").attr("id", "g");
    d3.range(0, 1.001, .05).forEach(t => grad.append("stop").attr("offset", t).attr("stop-color", color(2 * t - 1)));
    sv.append("rect").attr("width", w).attr("height", 11).attr("rx", 1.5).attr("fill", "url(#g)");
    f.append("span").text("higher;  % = energy in band");
  }
  if (PAPER) {
    // One line, level with the field ramp. The rank axis sits right under the last strip.
    const [c, order] = STRIPS[0], last = d3.selectAll(".strip svg").nodes().at(-1);
    const y = STOP + 2 * SH + SGAP + (order === "smooth" ? 22 : 17);
    [1, 4, 8, 12, 16].forEach(r => d3.select(last).append("text").attr("x", cx(r)).attr("y", y).attr("text-anchor", "middle").attr("font-size", FS.text).attr("fill", MUTED).text(r));
    const f = at(c, 1, "foot").style("padding-left", "8px");
    f.append("span").text("0");
    D.models.forEach(m => {
      const sv = f.append("svg").attr("width", 72).attr("height", 11), id = "r" + m.key;
      const grad = sv.append("defs").append("linearGradient").attr("id", id);
      d3.range(0, 1.001, .05).forEach(t => grad.append("stop").attr("offset", t).attr("stop-color", tint(m.key, CAP * Math.pow(t, 1 / GAMMA))));
      sv.append("rect").attr("width", 72).attr("height", 11).attr("rx", 1.5).attr("fill", `url(#${id})`);
    });
    f.append("span").text("50%+");
    f.append("span").style("margin-left", "6px").text("energy per rank");
  } else STRIPS.forEach(([c], n) => {
    const svg = at(c, 1).style("align-self", "start").append("svg").attr("width", CW).attr("height", n ? 30 : 76);
    [1, 4, 8, 12, 16].forEach(r => svg.append("text").attr("x", cx(r)).attr("y", 12).attr("text-anchor", "middle").attr("font-size", FS.text).attr("fill", MUTED).text(r));
    if (n === 0) {
      let x = 8;
      D.models.forEach(m => {
        const id = "r" + m.key, w = 110;
        const grad = svg.append("defs").append("linearGradient").attr("id", id);
        d3.range(0, 1.001, .05).forEach(t => grad.append("stop").attr("offset", t).attr("stop-color", tint(m.key, CAP * Math.pow(t, 1 / GAMMA))));
        svg.append("rect").attr("x", x).attr("y", 42).attr("width", w).attr("height", 12).attr("rx", 1.5).attr("fill", `url(#${id})`);
        x += w + 10;
      });
      svg.append("text").attr("x", 8).attr("y", 70).attr("font-size", FS.text).attr("fill", MUTED).text("0");
      svg.append("text").attr("x", x - 10).attr("y", 70).attr("text-anchor", "end").attr("font-size", FS.text).attr("fill", MUTED).text("50%+");
      const notes = ["energy per rank; numbers: peak %", "+n%: energy in ranks 17–128"];
      notes.forEach((t, i) => svg.append("text").attr("x", x + 6).attr("y", 52 + 16 * i).attr("font-size", FS.text).attr("fill", MUTED).text(t));
    }
  });
})();

figureReady(["KaTeX_Main", "KaTeX_Math", "Schibsted Grotesk"]);
