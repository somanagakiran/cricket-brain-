// Small hand-rolled SVG charts. No libraries, works offline.

const NS = "http://www.w3.org/2000/svg";
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function el(tag, attrs = {}, parent) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}

const scale = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);

/**
 * Line chart.
 * opts: { width, height, x:[min,max], y:[min,max], xTicks:[{v,label}], yTicks:[{v,label}],
 *         lines:[{points:[{x,y}], color, width}], dots:[{x,y,color,r}], refs:[{y,label}|{x,label}],
 *         splitAt (y value: shade blue above / red below), tooltip:(point)=>html, hoverLine:index }
 */
export function lineChart(container, opts) {
  const W = opts.width || 960, H = opts.height || 380;
  const m = { t: 16, r: 18, b: 34, l: 46, ...(opts.margin || {}) };
  container.innerHTML = "";
  container.classList.add("chart");
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.label || "chart" }, container);
  const sx = scale(opts.x[0], opts.x[1], m.l, W - m.r);
  const sy = scale(opts.y[0], opts.y[1], H - m.b, m.t);

  // grid + axes
  const g = el("g", { class: "grid" }, svg);
  for (const t of opts.yTicks || []) el("line", { x1: m.l, x2: W - m.r, y1: sy(t.v), y2: sy(t.v) }, g);
  const ax = el("g", { class: "axis" }, svg);
  for (const t of opts.yTicks || []) {
    const tx = el("text", { x: m.l - 8, y: sy(t.v) + 4, "text-anchor": "end" }, ax); tx.textContent = t.label;
  }
  for (const t of opts.xTicks || []) {
    const tx = el("text", { x: sx(t.v), y: H - m.b + 20, "text-anchor": "middle" }, ax); tx.textContent = t.label;
  }
  el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, stroke: css("--rule-strong") }, svg);

  for (const r of opts.refs || []) {
    if (r.y !== undefined) {
      el("line", { class: "ref", x1: m.l, x2: W - m.r, y1: sy(r.y), y2: sy(r.y) }, svg);
      if (r.label) { const t = el("text", { x: W - m.r, y: sy(r.y) - 6, "text-anchor": "end", class: "axis" }, svg);
        t.textContent = r.label; t.setAttribute("style", `font:12px var(--sans);fill:${css("--ink-3")}`); }
    } else {
      el("line", { class: "ref", x1: sx(r.x), x2: sx(r.x), y1: m.t, y2: H - m.b }, svg);
      if (r.label) { const t = el("text", { x: sx(r.x) + 6, y: m.t + 12 }, svg);
        t.textContent = r.label; t.setAttribute("style", `font:12px var(--sans);fill:${css("--ink-3")}`); }
    }
  }

  // shaded area either side of a split line (win % charts)
  if (opts.splitAt !== undefined && opts.lines[0]) {
    const p = opts.lines[0].points;
    const y0 = sy(opts.splitAt);
    const d = `M${sx(p[0].x)},${y0} ` + p.map((q) => `L${sx(q.x)},${sy(q.y)}`).join(" ") + ` L${sx(p[p.length - 1].x)},${y0}Z`;
    const id = "c" + Math.random().toString(36).slice(2, 8);
    const defs = el("defs", {}, svg);
    el("rect", { x: 0, y: 0, width: W, height: y0 }, el("clipPath", { id: id + "a" }, defs));
    el("rect", { x: 0, y: y0, width: W, height: H - y0 }, el("clipPath", { id: id + "b" }, defs));
    el("path", { d, fill: css("--bat"), opacity: 0.12, "clip-path": `url(#${id}a)` }, svg);
    el("path", { d, fill: css("--bowl"), opacity: 0.12, "clip-path": `url(#${id}b)` }, svg);
  }

  for (const ln of opts.lines) {
    const d = ln.points.map((q, i) => `${i ? "L" : "M"}${sx(q.x).toFixed(1)},${sy(q.y).toFixed(1)}`).join(" ");
    el("path", { d, fill: "none", stroke: ln.color, "stroke-width": ln.width || 2.2, "stroke-linejoin": "round",
                 "stroke-linecap": "round", "stroke-dasharray": ln.dash || "" }, svg);
  }
  for (const dt of opts.dots || []) {
    el("circle", { cx: sx(dt.x), cy: sy(dt.y), r: dt.r || 4.5, fill: dt.color || css("--wicket"),
                   stroke: css("--paper-2"), "stroke-width": 2 }, svg);
  }

  // hover: crosshair + tooltip on the nearest point of the main line
  if (opts.tooltip && opts.lines[0]) {
    const pts = opts.lines[opts.hoverLine || 0].points;
    const tip = document.createElement("div"); tip.className = "tip"; container.appendChild(tip);
    const cross = el("line", { y1: m.t, y2: H - m.b, stroke: css("--ink-3"), "stroke-width": 1, opacity: 0 }, svg);
    const knob = el("circle", { r: 5, fill: css("--paper-2"), stroke: css("--ink"), "stroke-width": 2, opacity: 0 }, svg);
    const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, svg);
    const move = (ev) => {
      const box = svg.getBoundingClientRect();
      const vx = ((ev.clientX - box.left) / box.width) * W;
      let best = pts[0], bd = Infinity;
      for (const q of pts) { const dd = Math.abs(sx(q.x) - vx); if (dd < bd) { bd = dd; best = q; } }
      const px = sx(best.x), py = sy(best.y);
      cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("opacity", 1);
      knob.setAttribute("cx", px); knob.setAttribute("cy", py); knob.setAttribute("opacity", 1);
      tip.innerHTML = opts.tooltip(best);
      // position in the container's own CSS pixels (correct even when the page is zoomed)
      tip.style.left = (px / W) * svg.clientWidth + "px";
      tip.style.top = (py / H) * svg.clientHeight + "px";
      tip.classList.add("on");
    };
    hit.addEventListener("mousemove", move);
    hit.addEventListener("mouseleave", () => { tip.classList.remove("on"); cross.setAttribute("opacity", 0); knob.setAttribute("opacity", 0); });
  }
  return svg;
}

// Diverging colour for a win %: red (bowling side) -> paper -> blue (batting side)
export function divergingColor(pct) {
  const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
  const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const red = hex(css("--bowl")), blue = hex(css("--bat")), mid = hex(css("--neutral"));
  const t = Math.max(-1, Math.min(1, (pct - 50) / 50));
  const c = t < 0 ? mix(mid, red, -t) : mix(mid, blue, t);
  const strong = Math.abs(t) > 0.62;
  return { bg: `rgb(${c.join(",")})`, fg: strong ? "#ffffff" : css("--ink") };
}
