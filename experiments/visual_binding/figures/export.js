// Export contract between a figure page and render.sh.
// Call figureReady(faces) after the figure is drawn. Once fonts settle it
//   1. sizes the print page to the `.figure` element, so the PDF is one tight page;
//   2. writes body[data-ready] = "<height>|<face>:<loaded>,...", which render.sh reads.
function figureReady(faces = []) {
  document.fonts.ready.then(() => {
    const box = document.querySelector(".figure").getBoundingClientRect();
    const width = Math.ceil(box.width), height = Math.ceil(box.height);
    const style = document.createElement("style");
    style.textContent = `@page { size: ${width}px ${height}px; margin: 0; }
      html, body { -webkit-print-color-adjust: exact; print-color-adjust: exact; }`;
    document.head.appendChild(style);
    const ok = faces.map(f => `${f}:${document.fonts.check(`16px "${f}"`)}`).join(",");
    document.body.dataset.ready = `${height}|${ok}`;
  });
}
