// The circuit hangs from the words of the question, so its columns are measured, not typed in.
const $ = id => document.getElementById(id);
function wire() {
  const svg = document.querySelector(".wires"), o = svg.getBoundingClientRect();
  if (!o.width) { ["pick", "q", "sum", "answer"].forEach(id => $(id).style.left = ""); return; }
  const u = o.width / 1440, mid = id => { const r = $(id).getBoundingClientRect(); return (r.left + r.width / 2 - o.left) / u; };
  const box = id => { const r = $(id).getBoundingClientRect(); return { l: (r.left - o.left) / u, r: (r.right - o.left) / u, t: (r.top - o.top) / u, b: (r.bottom - o.top) / u, y: (r.top + r.height / 2 - o.top) / u }; };
  const cube = mid("cube"), last = mid("slot");
  $("pick").style.left = cube / 10 + "rem";
  ["q", "sum", "answer"].forEach(id => $(id).style.left = last / 10 + "rem");
  const word = box("cube"), slot = box("slot"), pick = box("pick"), q = box("q"), sum = box("sum"), scene = box("scene"), out = box("answer");
  const pass = 325, turn = 28;
  const line = (d, arrow, color = "var(--wire)") => `<path d="${d}" stroke="${color}" ${arrow ? `marker-end="url(#${arrow})"` : ""}/>`;
  const head = (id, color) => `<marker id="${id}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10Z" style="fill:${color}"/></marker>`;
  svg.setAttribute("viewBox", "0 0 1440 900");
  svg.innerHTML = `<defs>${head("a", "var(--wire)")}${head("b", "var(--light)")}${head("c", "var(--red)")}</defs><g fill="none" stroke-width="4">`
    + line(`M${cube} ${word.b + 2}V${pass - turn}Q${cube} ${pass} ${cube + turn} ${pass}H${last - 6}`, "a")
    + line(`M${last} ${slot.b}V${q.t}`)
    + line(`M${last} ${q.b}V${sum.y}`)
    + line(`M${last} ${sum.y}V${out.t - 6}`, "c", "var(--red)")
    + line(`M${q.r} ${q.y}H${scene.l - 8}`, "b", "var(--light)")
    + line(`M${scene.l - 4} ${sum.y}H${last + 16}`, "c", "var(--red)") + "</g>";
}
document.fonts.ready.then(wire);
addEventListener("resize", wire);
