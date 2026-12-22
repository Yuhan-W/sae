const INK = "#1b2430", US = "#5b34e8", ANSWER = { red: "#c23b30", green: "#2c8542" };
document.querySelectorAll("[data-answer]").forEach(node => {
  const word = DATA.answers[node.dataset.answer];
  node.textContent = word[0].toUpperCase() + word.slice(1);
  node.style.color = ANSWER[word];
});

const box = id => document.getElementById(id).getBoundingClientRect();
const svg = d3.select("#beams"), marks = d3.select("#patches");
// One beam per strongly attended patch; width follows attention on one shared scale.
function beams(node, photo, values, color, side) {
  const n = box(node), p = box(photo), cell = p.width / 16;
  const x0 = side > 0 ? n.right : n.left, y0 = n.top + n.height / 2;
  values.slice().reverse().forEach(v => {
    const x = p.left + v.x * p.width, y = p.top + v.y * p.height, mid = (x0 + x) / 2;
    svg.append("path").attr("d", `M${x0} ${y0}C${mid} ${y0} ${mid} ${y} ${x} ${y}`).attr("fill", "none")
      .attr("stroke", color).attr("stroke-width", 1 + 9 * v.w).attr("stroke-opacity", .22 + .4 * v.w);
    marks.append("rect").attr("x", x - cell / 2).attr("y", y - cell / 2).attr("width", cell).attr("height", cell)
      .attr("fill", color).attr("fill-opacity", .12 + .5 * v.w);
  });
}
function route(from, to, color) {
  const a = box(from), b = document.querySelector(to).getBoundingClientRect(), down = b.top > a.top;
  const x = a.left + a.width / 2, y = down ? a.bottom : a.top, end = b.top + b.height / 2;
  svg.append("path").attr("d", `M${x} ${y}V${end + (down ? -26 : 26)}Q${x} ${end} ${x + 26} ${end}H${b.left - 12}`)
    .attr("fill", "none").attr("stroke", color).attr("stroke-width", 4);
}
document.fonts.ready.then(() => {
  beams("q", "start", DATA.beams.cube, INK, -1);
  beams("qb", "end", DATA.beams.pyramid, INK, 1);
  beams("qa", "end", DATA.beams.pushed, US, 1);
  route("q", ".us h2", US);
  route("q", ".model h2", INK);
  figureReady(["Schibsted Grotesk"]);
});
