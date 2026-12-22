document.querySelectorAll("[data-tex]").forEach(n => katex.render(n.dataset.tex, n, { throwOnError: true }));
document.querySelector("#shape").textContent = DATA.shape;
const INK = { red: "#b8352b", green: "#2b7a3a" };
// A ring filled to the probability of the answer beside it, in that answer's color.
const ring = (p, color) => `<span class="chance"><svg width="32" height="32" viewBox="-16 -16 32 32"><circle r="12.5" stroke="#e6ebf0"/><path d="${d3.arc()({ innerRadius: 10, outerRadius: 15, startAngle: 0, endAngle: 2 * Math.PI * p })}" fill="${INK[color]}"/></svg>${Math.round(100 * p)}%</span>`;
const title = w => w[0].toUpperCase() + w.slice(1);

document.querySelectorAll("[data-goal]").forEach(card => {
  const name = card.dataset.goal, goal = DATA.goals[name];
  card.innerHTML = `<figure class="goal"><img src="goal-${name}.png" alt=""><figcaption><b>${title(name)}</b><span>target: ${goal.target}</span></figcaption></figure>` +
    [4, 8, 16, 128].map((k, i) => `<figure><img src="${name}-${k}.png" alt=""><figcaption><span class="answer ${goal.answers[i]}">${title(goal.answers[i])}</span>${ring(goal.chance[i], goal.answers[i])}</figcaption></figure>`).join("");
});

// Hit rate (solid) over the donor energy admitted by the same cutoff (dotted).
const COLOR = { x: "#1f66b3", y: "#8496a8" };
document.querySelectorAll(".plot").forEach((node, i) => {
  const W = node.clientWidth, H = node.clientHeight, m = { l: 76, r: 28, t: 58, b: 42 }, model = DATA.models[i];
  const svg = d3.select(node).append("svg").attr("width", W).attr("height", H);
  const x = d3.scalePoint(DATA.cuts, [m.l + 14, W - m.r - 14]), y = d3.scaleLinear([0, 1], [H - m.b, m.t]);
  svg.append("rect").attr("x", x(8)).attr("width", x(16) - x(8)).attr("y", m.t - 8).attr("height", H - m.b - m.t + 8).attr("fill", "#f1f5f9");
  svg.append("text").attr("class", "name").attr("x", 20).attr("y", 34).text(model.name);
  svg.append("text").attr("x", W - m.r).attr("y", 34).attr("text-anchor", "end").text("modes kept per head");
  [0, .5, 1].forEach(v => {
    svg.append("path").attr("d", `M${m.l} ${y(v)}H${W - m.r}`).attr("stroke", v ? "#e6ebf0" : "#b7c3ce");
    svg.append("text").attr("x", m.l - 10).attr("y", y(v) + 7).attr("text-anchor", "end").text(100 * v + (v === 1 ? "%" : ""));
  });
  svg.selectAll(".tick").data(DATA.cuts).join("text").attr("x", x).attr("y", H - 14).attr("text-anchor", "middle").text(d => d === 128 ? "all" : d);
  const line = d3.line((d, j) => x(DATA.cuts[j]), y);
  for (const axis of ["y", "x"]) {
    svg.append("path").attr("d", line(model[axis].energy)).attr("fill", "none").attr("stroke", COLOR[axis]).attr("stroke-width", 2.5).attr("stroke-dasharray", "3 6").attr("stroke-linecap", "round");
    svg.append("path").attr("d", line(model[axis].rate)).attr("fill", "none").attr("stroke", COLOR[axis]).attr("stroke-width", 3).attr("stroke-linejoin", "round");
    svg.append("g").attr("fill", COLOR[axis]).selectAll("circle").data(model[axis].rate).join("circle").attr("cx", (d, j) => x(DATA.cuts[j])).attr("cy", y).attr("r", 5.5);
  }
});
figureReady(["Schibsted Grotesk", "KaTeX_Main", "KaTeX_Math"]);
