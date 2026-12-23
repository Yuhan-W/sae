const OWN = "#1f66b3", OTHER = "#8496a8", SOFT = "#8fb6df", REST = "#e3e9ef";
const percent = v => `${v < 0 ? "−" : ""}${Math.abs(100 * v).toFixed(0)}%`;

// One photograph per card. Outlines mark the two named objects in every map.
document.querySelectorAll(".row").forEach((card, n) => {
  const s = DATA.scenes[n], [w, h] = s.wh;
  const outline = `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">${s.shapes.map((d, j) => `<path d="${d.join("")}" stroke="${["#7c4d9e", "#0f7f78"][j]}"/>`).join("")}</svg>`;
  const tile = (src, text) => `<figure><div class="tile"><img src="${src}" alt="">${outline}</div><figcaption>${text}</figcaption></figure>`;
  card.innerHTML = tile(`photo-${n}.jpg`, ["<b>tv above</b>", "<b>tv below</b>"][n]) +
    tile(`observed-${n}.png`, "") +
    tile(`own-${n}.png`, `<b class="own">${percent(s.rates.own)}</b>attention explained`) +
    tile(`other-${n}.png`, `<b class="other">${percent(s.rates.other)}</b>`);
});

// Every pair appears twice: once with its own displacement, once with the borrowed one.
{
  const node = document.querySelector(".swarm"), W = node.clientWidth, H = node.clientHeight, base = H - 42;
  const svg = d3.select(node).append("svg").attr("width", W).attr("height", H);
  const x = d3.scaleLinear([-1, .56], [22, W - 20]);
  svg.append("rect").attr("x", x(0)).attr("width", W - 20 - x(0)).attr("y", 16).attr("height", base - 16).attr("fill", "#f1f5f9");
  [-.8, -.4, 0, .4].forEach(v => {
    svg.append("path").attr("d", `M${x(v)} ${v < 0 ? base - 6 : 16}V${base}`).attr("stroke", v ? "#e6ebf0" : "#b7c3ce");
    svg.append("text").attr("x", x(v)).attr("y", H - 14).attr("text-anchor", "middle").text(v ? percent(v) : "0");
  });
  DATA.models.forEach((model, i) => {
    const top = [34, 152][i], y = [90, 208][i];
    svg.append("text").attr("class", "name").attr("x", 20).attr("y", top).text(model.name);
    svg.append("text").attr("x", 20).attr("y", top + 27).text(`own wins ${model.wins} of 50`);
    const dots = [["other", OTHER], ["own", OWN]].flatMap(([key, color]) => model[key].map(v => ({ v, color, x: x(v), y })));
    d3.forceSimulation(dots).force("x", d3.forceX(d => x(d.v)).strength(1)).force("y", d3.forceY(y).strength(.09)).force("c", d3.forceCollide(5.2)).stop().tick(400);
    svg.append("g").selectAll("circle").data(dots).join("circle").attr("cx", d => x(d.v)).attr("cy", d => d.y).attr("r", 4.7).attr("fill", d => d.color);
  });
}

// Shares of centered score energy. The first two segments lie inside the four fitted directions.
{
  const node = document.querySelector(".split"), W = node.clientWidth, H = node.clientHeight;
  const svg = d3.select(node).append("svg").attr("width", W).attr("height", H), x = d3.scaleLinear([0, 1], [20, W - 20]);
  DATA.models.forEach((model, i) => {
    const y = 120 + i * 108, stops = [0, model.split[0], model.split[0] + model.split[1], 1];
    svg.append("text").attr("class", "model-name").attr("x", 20).attr("y", y - 11).text(model.name);
    [OWN, SOFT, REST].forEach((color, j) => {
      svg.append("rect").attr("x", x(stops[j])).attr("width", x(stops[j + 1]) - x(stops[j]) - (j < 2 ? 2 : 0)).attr("y", y).attr("height", 28).attr("fill", color);
      svg.append("text").attr("class", "value").attr("x", x(stops[j]) + 10).attr("y", y + 21).style("fill", j ? "#14212e" : "#fff").text(percent(model.split[j]));
    });
    // Best four coefficients fitted to each photograph: an in-sample ceiling.
    const end = x(stops[2]) - 2;
    svg.append("path").attr("d", `M${x(0) + .75} ${y + 33}v6H${end}v-6`).attr("fill", "none").attr("stroke", "#8496a8").attr("stroke-width", 1.5);
    svg.append("text").attr("x", (x(0) + end) / 2).attr("y", y + 58).attr("text-anchor", "middle").text(`best fit ${percent(stops[2])}`);
  });
}
figureReady(["Schibsted Grotesk"]);
