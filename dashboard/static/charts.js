/* Small chart helpers: HTML bars and hand-written SVG. No dependencies. */

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
// Turkish writes the percent sign first and uses a decimal comma: %77,5.
const isTr = () => typeof S !== "undefined" && S.lang === "tr";
const fmt = (v, d = 1) => {
  if (v == null || isNaN(v)) return "–";
  const s = Number(v).toFixed(d);
  return isTr() ? s.replace(".", ",") : s;
};
const pct = (v, d = 1) => (v == null || isNaN(v) ? "–" : isTr() ? "%" + fmt(v * 100, d) : fmt(v * 100, d) + "%");

const LABEL_PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#9b6bdf", "#d6457a", "#2ab3c7", "#7a8b23", "#b0714a", "#5866d8"];

const Charts = {
  /* items: [{name, value, max?, color, display, err:[lo,hi], marker, dim, swatch, tip}] */
  hbars(items, { max, nameWidth } = {}) {
    const m = max ?? Math.max(...items.map((i) => i.value), 1e-9);
    return `<div class="bars">${items.map((i) => {
      const w = Math.max(0, Math.min(100, (i.value / m) * 100));
      const err = i.err ? `<span class="errbar" style="left:${(i.err[0] / m) * 100}%;width:${((i.err[1] - i.err[0]) / m) * 100}%"></span>` : "";
      const mk = i.marker != null ? `<span class="marker" style="left:${(i.marker / m) * 100}%;${i.markerColor ? `background:${i.markerColor}` : ""}" data-tip="${esc(i.markerTip || "")}"></span>` : "";
      const sw = i.swatch ? `<span class="swatch" style="background:${i.color}"></span> ` : "";
      return `<div class="item ${i.dim ? "dim" : ""}" ${i.tip ? `data-tip="${esc(i.tip)}"` : ""} style="${nameWidth ? `grid-template-columns:${nameWidth} 1fr 58px` : ""}">
        <span class="name">${sw}${esc(i.name)}</span>
        <span class="bar" style="overflow:visible"><i style="width:${w}%;background:${i.color || "var(--accent)"}"></i>${err}${mk}</span>
        <span class="val">${i.display ?? fmt(i.value)}</span></div>`;
    }).join("")}</div>`;
  },

  /* Scatter: points [{x, y, r, color, label}] */
  scatter(points, { xLabel, yLabel, xFmt = (v) => v, yFmt = (v) => v, w = 560, h = 300, xMin, xMax, yMin, yMax } = {}) {
    const pad = { l: 48, r: 20, t: 14, b: 40 };
    const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
    const x0 = xMin ?? Math.min(...xs) * 0.8, x1 = xMax ?? Math.max(...xs) * 1.12;
    const y0 = yMin ?? Math.floor((Math.min(...ys) - 3) / 5) * 5, y1 = yMax ?? Math.ceil((Math.max(...ys) + 2) / 5) * 5;
    const X = (v) => pad.l + ((v - x0) / (x1 - x0)) * (w - pad.l - pad.r);
    const Y = (v) => h - pad.b - ((v - y0) / (y1 - y0)) * (h - pad.t - pad.b);
    const ticks = (a, b, n) => Array.from({ length: n + 1 }, (_, i) => a + ((b - a) * i) / n);
    let s = `<svg class="chart" viewBox="0 0 ${w} ${h}"><g class="grid">`;
    ticks(y0, y1, Math.round((y1 - y0) / 5)).forEach((v) => { s += `<line x1="${pad.l}" x2="${w - pad.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${pad.l - 8}" y="${Y(v) + 4}" text-anchor="end">${yFmt(v)}</text>`; });
    ticks(x0, x1, 5).forEach((v) => { s += `<text x="${X(v)}" y="${h - pad.b + 16}" text-anchor="middle">${xFmt(v)}</text>`; });
    s += `</g><line class="axis-line" x1="${pad.l}" x2="${w - pad.r}" y1="${h - pad.b}" y2="${h - pad.b}"/>`;
    s += `<text x="${(pad.l + w - pad.r) / 2}" y="${h - 4}" text-anchor="middle">${esc(xLabel)}</text>`;
    s += `<text transform="translate(12 ${(pad.t + h - pad.b) / 2}) rotate(-90)" text-anchor="middle">${esc(yLabel)}</text>`;
    // Pareto front: no other model is both faster and more accurate.
    const front = [...points].sort((a, b) => a.x - b.x).filter((p, i, arr) => arr.slice(0, i).every((q) => q.y < p.y));
    if (front.length > 1) s += `<polyline points="${front.map((p) => `${X(p.x)},${Y(p.y)}`).join(" ")}" fill="none" stroke="var(--ink-3)" stroke-dasharray="4 4"/>`;
    // Place each label right, left, below or above its point, whichever first
    // overlaps no other point or label and stays inside the plot.
    const boxes = points.map((p) => { const r = p.r || 8; return [X(p.x) - r, Y(p.y) - r, X(p.x) + r, Y(p.y) + r]; });
    const hit = (a, b) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
    points.forEach((p) => {
      s += `<circle cx="${X(p.x)}" cy="${Y(p.y)}" r="${p.r || 8}" fill="${p.color}" fill-opacity=".85" stroke="var(--surface)" stroke-width="2" data-tip="${esc(p.tip || p.label)}"/>`;
    });
    points.forEach((p, i) => {
      const r = p.r || 8, cx = X(p.x), cy = Y(p.y), tw = p.label.length * 6.6, th = 13;
      const options = [
        [cx + r + 6, cy + 4, "start", [cx + r + 6, cy - th / 2, cx + r + 6 + tw, cy + th / 2]],
        [cx - r - 6, cy + 4, "end", [cx - r - 6 - tw, cy - th / 2, cx - r - 6, cy + th / 2]],
        [cx, cy + r + 15, "middle", [cx - tw / 2, cy + r + 4, cx + tw / 2, cy + r + 4 + th]],
        [cx, cy - r - 7, "middle", [cx - tw / 2, cy - r - 6 - th, cx + tw / 2, cy - r - 6]],
      ];
      const inside = (b) => b[0] >= pad.l && b[2] <= w - 2 && b[1] >= 0 && b[3] <= h - pad.b;
      const pick = options.find((o) => inside(o[3]) && !boxes.some((b, j) => (j !== i || j >= points.length) && hit(o[3], b))) || options[2];
      boxes.push(pick[3]);
      s += `<text class="lbl" x="${pick[0]}" y="${pick[1]}" text-anchor="${pick[2]}">${esc(p.label)}</text>`;
    });
    return s + "</svg>";
  },

  /* Timeline lanes: models [{name,color,times,labels,probs,span_s}], duration (s) */
  timeline(models, duration, palette) {
    const w = 900, laneH = 34, gap = 12, left = 130, right = 12, top = 6;
    const h = top + models.length * (laneH + gap) + 24;
    const X = (t) => left + (t / duration) * (w - left - right);
    let s = `<svg class="chart" viewBox="0 0 ${w} ${h}" id="tl-svg">`;
    models.forEach((m, li) => {
      const y = top + li * (laneH + gap);
      s += `<text class="lbl" x="0" y="${y + laneH / 2 + 4}">${esc(m.name)}</text>`;
      s += `<rect x="${left}" y="${y}" width="${w - left - right}" height="${laneH}" rx="6" fill="var(--surface-2)"/>`;
      const n = m.times.length;
      m.times.forEach((t, i) => {
        const a = n === 1 ? 0 : i === 0 ? 0 : (m.times[i - 1] + t) / 2;
        const b = n === 1 ? duration : i === n - 1 ? duration : (t + m.times[i + 1]) / 2;
        const col = palette[m.labels[i]] || "#9aa3ad";
        const op = 0.25 + 0.75 * m.probs[i];
        s += `<rect x="${X(a)}" y="${y}" width="${Math.max(1, X(b) - X(a) + 0.6)}" height="${laneH}" shape-rendering="crispEdges" fill="${col}" fill-opacity="${op.toFixed(2)}" data-tip="${esc(m.name)} · ${t.toFixed(1)} s<br><b>${esc(m.labels[i])}</b> ${pct(m.probs[i], 0)}"/>`;
      });
      // label text on long runs
      let runStart = 0;
      for (let i = 1; i <= n; i++) {
        if (i === n || m.labels[i] !== m.labels[runStart]) {
          const a = runStart === 0 ? 0 : (m.times[runStart - 1] + m.times[runStart]) / 2;
          const b = i === n ? duration : (m.times[i - 1] + m.times[i]) / 2;
          if (X(b) - X(a) > 90) s += `<text x="${X(a) + 8}" y="${y + laneH / 2 + 4}" fill="white" style="fill:white;font-weight:600;pointer-events:none">${esc(m.labels[runStart])}</text>`;
          runStart = i;
        }
      }
    });
    const yAxis = top + models.length * (laneH + gap) + 4;
    for (let i = 0; i <= 10; i++) {
      const t = (duration * i) / 10;
      s += `<text x="${X(t)}" y="${yAxis + 10}" text-anchor="middle">${t.toFixed(1)}s</text>`;
    }
    s += `<line id="tl-cursor" x1="${left}" x2="${left}" y1="0" y2="${yAxis - 6}" stroke="var(--ink)" stroke-width="2" opacity="0"/>`;
    return s + `</svg>`;
  },

  /* Reliability diagram */
  reliability(bins, color, { w = 240, h = 220 } = {}) {
    const pad = 30, S = w - pad - 8;
    const X = (v) => pad + v * S, Y = (v) => h - pad - v * (h - pad - 8);
    let s = `<svg class="chart" viewBox="0 0 ${w} ${h}"><g class="grid">`;
    [0, 0.5, 1].forEach((v) => { s += `<line x1="${pad}" x2="${X(1)}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${pad - 6}" y="${Y(v) + 4}" text-anchor="end">${v * 100}</text><text x="${X(v)}" y="${h - pad + 14}" text-anchor="middle">${v * 100}</text>`; });
    s += `</g><line x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke="var(--ink-3)" stroke-dasharray="4 4"/>`;
    const bw = S / bins.length;
    bins.forEach((b) => {
      if (!b.n) return;
      s += `<rect x="${X(b.lo) + 1.5}" y="${Y(b.accuracy)}" width="${bw - 3}" height="${Y(0) - Y(b.accuracy)}" fill="${color}" fill-opacity=".8" rx="2" data-tip="${Math.round(b.lo * 100)}–${Math.round(b.hi * 100)}%: n=${b.n}<br>accuracy ${pct(b.accuracy)} · confidence ${pct(b.confidence)}"/>`;
    });
    return s + "</svg>";
  },

  /* Sparkline / multi-line chart over time: series [{color, points:[[t,v]]}] */
  lines(series, { w = 520, h = 120, tMin, tMax } = {}) {
    const pad = { l: 30, r: 8, t: 6, b: 18 };
    const all = series.flatMap((s) => s.points);
    if (!all.length) return `<svg class="chart" viewBox="0 0 ${w} ${h}"></svg>`;
    const t0 = tMin ?? Math.min(...all.map((p) => p[0])), t1 = tMax ?? Math.max(...all.map((p) => p[0]), t0 + 1);
    const X = (t) => pad.l + ((t - t0) / (t1 - t0)) * (w - pad.l - pad.r);
    const Y = (v) => h - pad.b - v * (h - pad.t - pad.b);
    let s = `<svg class="chart" viewBox="0 0 ${w} ${h}"><g class="grid">`;
    [0, 0.5, 1].forEach((v) => { s += `<line x1="${pad.l}" x2="${w - pad.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${pad.l - 5}" y="${Y(v) + 4}" text-anchor="end">${v * 100}</text>`; });
    s += "</g>";
    series.forEach((se) => {
      if (se.points.length > 1) s += `<polyline points="${se.points.map((p) => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(" ")}" fill="none" stroke="${se.color}" stroke-width="2" stroke-linejoin="round"/>`;
    });
    return s + "</svg>";
  },
};

/* Per-channel histograms: series [{color, values}] over [lo, hi] */
Charts.hist = function (series, { lo, hi, w = 420, h = 150, ticks = [] } = {}) {
  const pad = { l: 8, r: 8, t: 8, b: 20 };
  const n = series[0].values.length;
  const ymax = Math.max(...series.flatMap((s) => s.values), 1e-9);
  const X = (i) => pad.l + (i / (n - 1)) * (w - pad.l - pad.r);
  const Y = (v) => h - pad.b - (v / ymax) * (h - pad.t - pad.b);
  let s = `<svg class="chart" viewBox="0 0 ${w} ${h}"><line class="axis-line" x1="${pad.l}" x2="${w - pad.r}" y1="${h - pad.b}" y2="${h - pad.b}"/>`;
  series.forEach((se) => {
    const pts = se.values.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(" ");
    s += `<polygon points="${X(0)},${Y(0)} ${pts} ${X(n - 1)},${Y(0)}" fill="${se.color}" fill-opacity=".12"/>`;
    s += `<polyline points="${pts}" fill="none" stroke="${se.color}" stroke-width="1.8"/>`;
  });
  ticks.forEach((tv) => {
    const x = pad.l + ((tv - lo) / (hi - lo)) * (w - pad.l - pad.r);
    s += `<text x="${x}" y="${h - 5}" text-anchor="middle">${tv}</text>`;
  });
  return s + "</svg>";
};

function labelPalette(labelLists) {
  const count = {};
  labelLists.flat().forEach((l) => { count[l] = (count[l] || 0) + 1; });
  const ranked = Object.keys(count).sort((a, b) => count[b] - count[a]);
  const pal = {};
  ranked.slice(0, LABEL_PALETTE.length).forEach((l, i) => { pal[l] = LABEL_PALETTE[i]; });
  return pal;
}

function heatColor(v) {
  // v in [0,1] -> transparent yellow to strong red
  const a = Math.min(1, Math.max(0, v));
  const r = 255, g = Math.round(220 - 180 * a), b = Math.round(30 * (1 - a));
  return `rgba(${r},${g},${b},${(0.05 + 0.75 * a).toFixed(2)})`;
}

function agreeColor(v) {
  // 0.5 .. 1 -> pale to strong accent
  const a = Math.max(0, Math.min(1, (v - 0.4) / 0.6));
  return `rgba(47,111,237,${(0.08 + 0.8 * a).toFixed(2)})`;
}
