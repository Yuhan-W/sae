// Drawing helpers for the field-experiments figures. Reads window.DATA (data.js).
const D = window.DATA;

function renderMath() {
  document.querySelectorAll(".m").forEach(el => katex.render(el.textContent, el, { throwOnError: true }));
  document.querySelectorAll(".md").forEach(el => katex.render(el.textContent, el, { throwOnError: true, displayMode: true }));
}

function cellSwatch(color) {
  return `<svg width="11" height="11"><rect width="11" height="11" rx="1.5" fill="${color}"/></svg>`;
}
