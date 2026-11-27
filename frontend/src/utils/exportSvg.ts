export function downloadSvgFile(svgContent: string, filenameBase: string): void {
  const safeName = filenameBase.replace(/[\\/:*?"<>|\s]+/g, "_");
  const blob = new Blob([svgContent], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${safeName}.svg`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

export function downloadPngFromSvg(svgContent: string, filenameBase: string, scale = 2): void {
  const safeName = filenameBase.replace(/[\\/:*?"<>|\s]+/g, "_");
  const parser = new DOMParser();
  const doc = parser.parseFromString(svgContent, "image/svg+xml");
  const svgEl = doc.documentElement;
  const vb = svgEl.getAttribute("viewBox")?.split(/[\s,]+/).map(Number);
  const width = Number(svgEl.getAttribute("width")) || (vb && vb[2]) || 960;
  const height = Number(svgEl.getAttribute("height")) || (vb && vb[3]) || 420;

  const blob = new Blob([svgContent], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const img = new Image();
  img.onload = () => {
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.fillStyle = "#FFFFFF";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.scale(scale, scale);
      ctx.drawImage(img, 0, 0, width, height);
      canvas.toBlob((pngBlob) => {
        if (!pngBlob) return;
        const pngUrl = URL.createObjectURL(pngBlob);
        const link = document.createElement("a");
        link.href = pngUrl;
        link.download = `${safeName}.png`;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        URL.revokeObjectURL(pngUrl);
      }, "image/png");
    }
    URL.revokeObjectURL(url);
  };
  img.src = url;
}
