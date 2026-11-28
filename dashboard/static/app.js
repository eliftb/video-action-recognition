/* Dashboard front end: hash router, API calls, page renderers. */

const S = {
  lang: localStorage.getItem("lang") || "tr",
  status: null, system: null, models: [], M: {}, videos: [], vid: null,
  selected: ["slowfast", "videomae", "timesformer", "i3d"],
  results: {}, timeline: {}, temporal: {}, occlusion: {}, busy: {}, ip: {}, ipModel: "i3d", ipTime: null,
  bench: {}, benchMode: "gpu-fp32", benchRuns: 10, evaluation: null, classes: null,
  live: { state: null, timer: null, history: {}, log: [], source: null, models: null, max_window: 3, smoothing: 0.5, focus: true, targets: null, catalog: null },
  classQuery: "", classSort: { key: "ensemble", dir: 1 },
};

const COMPARABLE = ["slowfast", "videomae", "timesformer", "i3d"];
// Measured with demo.py on the RTX 4060 Laptop GPU (README). Shown until the
// benchmark is run from the Performance page, then the fresh numbers replace them.
const REF_BENCH = {
  slowfast: { params_m: 34.6, latency_ms: 49.7, end_to_end_ms: 62.5, clips_per_s: 16.0, weights_mb: 132, peak_mem_mb: 228 },
  videomae: { params_m: 86.5, latency_ms: 96.9, end_to_end_ms: 102.3, clips_per_s: 9.8, weights_mb: 330, peak_mem_mb: 271 },
  timesformer: { params_m: 121.6, latency_ms: 80.1, end_to_end_ms: 82.6, clips_per_s: 12.1, weights_mb: 464, peak_mem_mb: 88 },
  i3d: { params_m: 28.0, latency_ms: 20.3, end_to_end_ms: 22.7, clips_per_s: 44.1, weights_mb: 107, peak_mem_mb: 159 },
};

const t = (k, vars) => {
  let s = (I18N[S.lang] && I18N[S.lang][k]) ?? I18N.en[k] ?? k;
  if (vars) for (const [a, b] of Object.entries(vars)) s = s.replaceAll(`{${a}}`, b);
  return s;
};
const L = (obj) => (obj && typeof obj === "object" && "tr" in obj ? obj[S.lang] ?? obj.en : obj);
const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const name = (k) => S.M[k]?.name || k;
const color = (k) => S.M[k]?.color || "#888";
const tag = (k) => `<span class="model-tag"><span class="swatch" style="background:${color(k)}"></span>${esc(name(k))}</span>`;

async function api(path, body, opts = {}) {
  const init = body instanceof FormData ? { method: "POST", body }
    : body !== undefined ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : {};
  const r = await fetch(path, { ...init, ...opts });
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return r.json();
}

function toast(msg, err = false) {
  const el = $("#toast");
  el.textContent = msg;
  el.className = "toast show" + (err ? " err" : "");
  clearTimeout(el._t);
  el._t = setTimeout(() => (el.className = "toast"), err ? 6000 : 3000);
}

const spin = (txt) => `<div class="loading-block"><span class="spinner"></span>${esc(txt || t("working"))}</div>`;

/* ---------------------------------------------------------------- nav */

const ICONS = {
  overview: '<path d="M3 13h8V3H3zM13 21h8V11h-8zM3 21h8v-6H3zM13 3v6h8V3z"/>',
  analyze: '<path d="M4 5h11a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2z"/><path d="M17 10l5-3v10l-5-3"/>',
  imageproc: '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="M21 15l-5-5L5 21"/>',
  explain: '<circle cx="12" cy="12" r="3"/><path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/>',
  performance: '<path d="M12 14l4-4"/><path d="M3.3 19a10 10 0 1 1 17.4 0"/>',
  accuracy: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
  live: '<circle cx="12" cy="12" r="3"/><path d="M5 5a10 10 0 0 0 0 14M19 5a10 10 0 0 1 0 14M8 8a5 5 0 0 0 0 8M16 8a5 5 0 0 1 0 8"/>',
  architectures: '<path d="M12 2l9 5-9 5-9-5z"/><path d="M3 12l9 5 9-5"/><path d="M3 17l9 5 9-5"/>',
  classes: '<path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/>',
  faq: '<circle cx="12" cy="12" r="9"/><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3M12 17h.01"/>',
  system: '<rect x="4" y="4" width="16" height="16" rx="2"/><path d="M9 9h6v6H9zM9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
};
const PAGES = [
  ["g_project", ["overview"]],
  ["g_demo", ["analyze", "imageproc", "explain", "live"]],
  ["g_results", ["accuracy", "performance"]],
  ["g_reference", ["architectures", "classes", "faq", "system"]],
];
const RENDER = {};

function renderNav() {
  const cur = location.hash.slice(1) || "overview";
  let i = 0;
  $("#nav").innerHTML = PAGES.map(([g, ids]) => `<div class="nav-group">${t(g)}</div>` + ids.map((id) => {
    i++;
    return `<a href="#${id}" class="${cur === id ? "active" : ""}" title="${i}"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${ICONS[id]}</svg>${t("nav_" + id)}</a>`;
  }).join("")).join("");
  $("#lang-btn").textContent = S.lang === "tr" ? "EN" : "TR";
}

function route() {
  const id = location.hash.slice(1) || "overview";
  // Leaving the live page stops the camera: it should never run unseen,
  // and it would slow every other analysis by sharing the GPU.
  if (id !== "live" && (S.live.timer || S.status?.live)) { liveStop(); if (S.status) S.status.live = false; }
  renderNav();
  $("#crumbs").innerHTML = `${t("brand_short")} / <b>${t("nav_" + id)}</b>`;
  // A fresh container per visit: a page still loading from the previous visit
  // keeps writing into its own (now detached) container, never into this one.
  const old = $("#content");
  const el = document.createElement("div");
  el.id = "content";
  old.replaceWith(el);
  el.className = "content fade-in";
  (RENDER[id] || RENDER.overview)(el);
  window.scrollTo(0, 0);
}

/* ---------------------------------------------------------------- status */

async function pollStatus() {
  try {
    S.status = await api("/api/status");
    const st = S.status;
    const dot = $("#status-dot"), txt = $("#status-text");
    if (st.error) { dot.className = "dot err"; txt.textContent = t("status_error"); txt.title = st.error; }
    else if (!st.ready) { dot.className = "dot busy"; txt.textContent = t("status_loading", { n: st.loaded.length, total: st.expected.length, m: st.loading ? name(st.loading) : "" }); }
    else { dot.className = "dot ok"; txt.textContent = t("status_ready", { n: st.loaded.length, dev: st.device.toUpperCase() }); }
    if (st.gpu) {
      const f = st.gpu.used_mb / st.gpu.total_mb;
      $("#gpu-meter").innerHTML = `<span>GPU</span><span class="bar"><i style="width:${f * 100}%"></i></span><span>${(st.gpu.used_mb / 1024).toFixed(1)} / ${(st.gpu.total_mb / 1024).toFixed(1)} GB</span>`;
    }
    if (st.ready && !S._paramsLoaded) { S._paramsLoaded = true; await loadModels(); if ((location.hash.slice(1) || "overview") === "overview" || location.hash === "#architectures") route(); }
  } catch (e) {
    $("#status-dot").className = "dot err";
    $("#status-text").textContent = t("status_offline");
  }
  setTimeout(pollStatus, S.status?.ready ? 4000 : 1200);
}

async function loadModels() {
  S.models = await api("/api/models");
  S.M = Object.fromEntries(S.models.map((m) => [m.key, m]));
}

async function ensureVideos() {
  S.videos = await api("/api/videos");
  if (!S.vid || !S.videos.find((v) => v.id === S.vid)) S.vid = (S.videos.find((v) => v.name === "archery.mp4") || S.videos[0])?.id || null;
}
const curVideo = () => S.videos.find((v) => v.id === S.vid);
const benchFor = (k) => (S.bench["gpu-fp32"]?.results || []).find((r) => r.key === k) || REF_BENCH[k];

/* ---------------------------------------------------------------- shared widgets */

function modelChips(keys, sel, act = "toggle-model") {
  return `<div class="row">${keys.map((k) => `<label class="chk"><input type="checkbox" data-act="${act}" data-key="${k}" ${sel.includes(k) ? "checked" : ""}><span class="swatch" style="background:${color(k)}"></span>${esc(name(k))}</label>`).join("")}</div>`;
}

function videoSelect(id = "video-select") {
  return `<select id="${id}" data-act="pick-video-select">${S.videos.map((v) => `<option value="${v.id}" ${v.id === S.vid ? "selected" : ""}>${esc(v.name)} · ${fmt(v.duration, 1)} s</option>`).join("")}</select>`;
}

function needModels(el) {
  if (S.status?.ready) return false;
  el.innerHTML += `<div class="note warn">${t("models_loading_note")}</div>`;
  return false;
}

/* ================================================================ OVERVIEW */

RENDER.overview = async (el) => {
  if (!S.models.length) await loadModels();
  if (!S.evaluation) api("/api/evaluation").then((e) => { S.evaluation = e; if (location.hash.slice(1) in { "": 1, overview: 1 } || !location.hash) route(); }).catch(() => {});
  if (!S._benchLoaded) { S._benchLoaded = true; api("/api/benchmark/saved").then((b) => { S.bench = b; }).catch(() => {}); }
  const ev = S.evaluation?.available ? S.evaluation : null;
  const measured = (k) => ev?.models[k]?.top1 ?? (S.evaluation?.summary?.[k]?.top1 != null ? S.evaluation.summary[k].top1 / 100 : null);
  const best = COMPARABLE.map((k) => [k, measured(k)]).filter((x) => x[1] != null).sort((a, b) => b[1] - a[1])[0];
  const fastest = COMPARABLE.map((k) => [k, benchFor(k).clips_per_s]).sort((a, b) => b[1] - a[1])[0];
  const comp = S.models.filter((m) => m.comparable);

  el.innerHTML = `
  <div class="page-head"><div><h1>${t("ov_title")}</h1><p>${t("ov_sub")}</p></div>
    <div class="row"><a class="btn primary" href="#analyze">${t("ov_cta")}</a><a class="btn" href="#faq">${t("nav_faq")}</a></div></div>
  <div class="grid g4">
    <div class="card kpi"><div class="label">${t("kpi_models")}</div><div class="value">4 <small>+1</small></div><div class="sub">${t("kpi_models_sub")}</div></div>
    <div class="card kpi"><div class="label">${t("kpi_classes")}</div><div class="value">400</div><div class="sub">Kinetics-400 · ${t("kpi_classes_sub")}</div></div>
    <div class="card kpi"><div class="label">${t("kpi_best")}</div><div class="value">${best ? pct(best[1]) : "–"}</div><div class="sub">${best ? esc(name(best[0])) : ""} · ${t("kpi_best_sub", { n: ev?.n || 1000 })}</div></div>
    <div class="card kpi"><div class="label">${t("kpi_fast")}</div><div class="value">${fmt(fastest[1], 1)} <small>${t("clips_s")}</small></div><div class="sub">${esc(name(fastest[0]))} · ${S.bench["gpu-fp32"] ? esc(S.bench["gpu-fp32"].device) : t("ref_bench")}</div></div>
  </div>

  <h2 class="section-title">${t("ov_pipeline")}</h2>
  <div class="card"><div class="pipeline">${[
    ["pl_1", "pl_1d"], ["pl_2", "pl_2d"], ["pl_3", "pl_3d"], ["pl_4", "pl_4d"], ["pl_5", "pl_5d"], ["pl_6", "pl_6d"],
  ].map(([a, b], i) => `${i ? '<div class="arrow">→</div>' : ""}<div class="step"><b>${i + 1}. ${t(a)}</b><span>${t(b)}</span></div>`).join("")}</div></div>

  <h2 class="section-title">${t("ov_models")}<span class="faint">${t("ov_models_sub")}</span></h2>
  <div class="grid g4">${comp.map((m) => {
    const b = benchFor(m.key);
    return `<a class="card arch" href="#architectures" style="border-left-color:${m.color};color:inherit;text-decoration:none">
      <div class="row between"><h3>${esc(m.name)}</h3><span class="badge">${m.source === "huggingface" ? "HF" : "PTV"}</span></div>
      <div class="small muted" style="margin:4px 0 12px">${esc(L(CONTENT.arch[m.key]?.family) || m.family)}</div>
      <div class="kv small">
        <div>${t("input")}</div><div>${m.num_frames} × ${m.crop}² · ${t("stride")} ${m.sampling_rate}</div>
        <div>${t("span")}</div><div>${fmt(m.span_s, 1)} s</div>
        <div>${t("params")}</div><div>${fmt(m.params_m ?? b.params_m, 1)} M</div>
        <div>${t("measured_top1")}</div><div><b>${pct(measured(m.key))}</b> <span class="faint">(${t("published")} ${pct((m.k400_top1) / 100)})</span></div>
        <div>${t("latency")}</div><div>${fmt(b.end_to_end_ms, 1)} ms</div>
      </div></a>`;
  }).join("")}</div>

  <div class="grid g2" style="margin-top:16px">
    <div class="card"><div class="card-head"><div><h3>${t("ov_findings")}</h3><p>${t("ov_findings_sub")}</p></div></div>
      <ul style="margin:0;padding-left:18px" class="stack small">${findings().map((f) => `<li style="margin:0">${f}</li>`).join("")}</ul></div>
    <div class="card"><div class="card-head"><div><h3>${t("ov_flow")}</h3><p>${t("ov_flow_sub")}</p></div><button class="btn sm" data-act="present">${t("present_mode")} (P)</button></div>
      <ol style="margin:0;padding-left:20px" class="small">${CONTENT.flow.map((f) => `<li style="margin:6px 0"><b><a href="#${f.page}">${esc(L(f.title))}</a></b> <span class="faint">· ${f.time}</span><br><span class="muted">${L(f.text)}</span></li>`).join("")}</ol></div>
  </div>`;
};

function findings() {
  const ev = S.evaluation?.available ? S.evaluation : null;
  const out = [];
  if (ev) {
    const m = ev.models;
    const sorted = COMPARABLE.slice().sort((a, b) => m[b].top1 - m[a].top1);
    const p = ev.significance[`videomae|timesformer`] || ev.significance[`timesformer|videomae`];
    out.push(t("f_best", { a: name(sorted[0]), b: name(sorted[1]), x: pct(m[sorted[0]].top1), y: pct(m[sorted[1]].top1), p: p ? p.p.toFixed(2) : "–" }));
    out.push(t("f_ens", { e: pct(m.ensemble.top1), o: pct(ev.oracle_top1), a: pct(ev.all_right) }));
    const cal = COMPARABLE.map((k) => [k, m[k].calibration.ece]).sort((a, b) => a[1] - b[1]);
    out.push(t("f_cal", { a: name(cal[0][0]), x: pct(cal[0][1]), b: name(cal[cal.length - 1][0]), y: pct(cal[cal.length - 1][1]) }));
  } else {
    out.push(t("f_noeval"));
  }
  const b = Object.fromEntries(COMPARABLE.map((k) => [k, benchFor(k)]));
  out.push(t("f_speed", { a: name("i3d"), x: fmt(b.i3d.end_to_end_ms, 0), b: name("videomae"), y: fmt(b.videomae.end_to_end_ms, 0), r: fmt(b.videomae.end_to_end_ms / b.i3d.end_to_end_ms, 1) }));
  out.push(t("f_gap"));
  return out;
}

/* ================================================================ ANALYZE */

RENDER.analyze = async (el) => {
  if (!S.models.length) await loadModels();
  await ensureVideos();
  const v = curVideo();
  el.innerHTML = `
  <div class="page-head"><div><h1>${t("an_title")}</h1><p>${t("an_sub")}</p></div></div>
  <div class="grid g-side">
    <div class="stack">
      <div class="player" id="player">${v ? `<video id="video" src="/api/videos/${v.id}/file" controls muted loop playsinline></video>` : `<div class="placeholder">${t("no_video")}</div>`}
        <div class="overlay" id="overlay"></div></div>
      <div class="card" style="padding:14px 16px">
        <div class="row between">
          <div class="stack" style="gap:8px">${modelChips(S.models.map((m) => m.key), S.selected)}</div>
          <button class="btn primary" data-act="analyze" ${!v ? "disabled" : ""} id="an-btn">${t("an_run")}</button>
        </div>
        <div class="tiny faint" style="margin-top:8px">${t("an_k600_note")}</div>
      </div>
    </div>
    <div class="card"><div class="card-head"><div><h3>${t("an_pick")}</h3><p>${t("an_pick_sub")}</p></div></div>
      <div class="picker" id="picker">${S.videos.map((x) => `<div class="vcard ${x.id === S.vid ? "on" : ""}" data-act="pick-video" data-id="${x.id}">
        <div class="t" title="${esc(x.name)}">${esc(x.name)}</div><div class="m">${t("kind_" + x.kind)} · ${fmt(x.duration, 1)} s · ${x.width}×${x.height}</div></div>`).join("")}
        <label class="drop" id="drop"><input type="file" accept="video/*" hidden data-act="upload"><b>＋ ${t("upload")}</b><span class="tiny">${t("upload_sub")}</span></label>
      </div>
      <div class="row" style="margin-top:12px"><input type="text" id="url-in" placeholder="${t("url_ph")}" style="flex:1"><button class="btn" data-act="url">${t("fetch")}</button></div>
      <div class="hr"></div>
      <div id="video-meta" class="kv small">${v ? videoMeta(v) : ""}</div>
    </div>
  </div>
  <div id="an-results"></div>`;
  bindDrop();
  bindVideoOverlay();
  if (S.results[S.vid]) renderAnalysis();
  needModels(el);
};

function videoMeta(v, r) {
  const d = r?.video;
  return `<div>${t("file")}</div><div class="mono">${esc(v.name)}</div>
    <div>${t("resolution")}</div><div>${v.width} × ${v.height}${d?.resized_from ? ` <span class="badge warn">${t("downscaled")}</span>` : ""}</div>
    <div>${t("fps")}</div><div>${fmt(v.fps, 2)}</div>
    <div>${t("duration")}</div><div>${fmt(v.duration, 2)} s · ${v.frames} ${t("frames")}${d?.trimmed ? ` <span class="badge warn">${t("trimmed")}</span>` : ""}</div>
    <div>${t("size")}</div><div>${fmt(v.size_mb, 2)} MB</div>
    ${r ? `<div>${t("analysis_time")}</div><div>${fmt(r.elapsed_ms, 0)} ms (${r.predictions.length} ${t("models_lc")})</div>` : ""}`;
}

function bindDrop() {
  const d = $("#drop");
  if (!d) return;
  ["dragenter", "dragover"].forEach((e) => d.addEventListener(e, (ev) => { ev.preventDefault(); d.classList.add("over"); }));
  ["dragleave", "drop"].forEach((e) => d.addEventListener(e, (ev) => { ev.preventDefault(); d.classList.remove("over"); }));
  d.addEventListener("drop", (ev) => { const f = ev.dataTransfer.files[0]; if (f) uploadFile(f); });
}

async function uploadFile(f) {
  const fd = new FormData();
  fd.append("file", f);
  toast(t("uploading", { f: f.name }));
  try {
    const v = await api("/api/videos/upload", fd);
    S.vid = v.id;
    toast(t("uploaded"));
    route();
  } catch (e) { toast(e.message, true); }
}

function bindVideoOverlay() {
  const video = $("#video");
  if (!video) return;
  const draw = () => {
    const r = S.results[S.vid];
    const ov = $("#overlay");
    if (!ov || !r) return;
    const tl = S.timeline[S.vid];
    const now = video.currentTime;
    ov.innerHTML = r.predictions.map((p) => {
      let label = p.top_labels[0], prob = p.top_probs[0];
      const m = tl?.models.find((x) => x.key === p.key);
      if (m) {
        let best = 0;
        m.times.forEach((tt, i) => { if (Math.abs(tt - now) < Math.abs(m.times[best] - now)) best = i; });
        label = m.labels[best]; prob = m.probs[best];
      }
      return `<span class="chip ${prob < 0.3 ? "dim" : ""}"><span class="swatch" style="background:${color(p.key)}"></span>${esc(name(p.key))}: <b>${esc(label)}</b><span class="p">${pct(prob, 0)}</span></span>`;
    }).join("");
    const cur = $("#tl-cursor");
    if (cur && tl) {
      const svg = $("#tl-svg"), w = 900, left = 130, right = 12;
      const x = left + (now / tl.duration) * (w - left - right);
      cur.setAttribute("x1", x); cur.setAttribute("x2", x); cur.setAttribute("opacity", 1);
    }
  };
  video.addEventListener("timeupdate", draw);
  video.addEventListener("seeked", draw);
  S._drawOverlay = draw;
}

async function runAnalyze() {
  if (!S.vid) return;
  const keys = S.selected.filter((k) => S.M[k]);
  if (!keys.length) return toast(t("pick_model"), true);
  const btn = $("#an-btn");
  btn.disabled = true; btn.innerHTML = `<span class="spinner"></span> ${t("analyzing")}`;
  $("#an-results").innerHTML = spin(t("analyzing_long"));
  const vid = S.vid;
  try {
    S.results[vid] = await api("/api/analyze", { video_id: vid, models: keys });
    delete S.timeline[vid];
    if (S.vid === vid) { renderAnalysis(); S._drawOverlay?.(); }
    S.busy.timeline = true;
    renderTimelineCard();
    S.timeline[vid] = await api("/api/timeline", { video_id: vid, models: keys });
  } catch (e) { toast(e.message, true); $("#an-results").innerHTML = `<div class="note bad">${esc(e.message)}</div>`; }
  S.busy.timeline = false;
  if (S.vid === vid && $("#an-results")) { renderTimelineCard(); S._drawOverlay?.(); }
  if ($("#an-btn")) { $("#an-btn").disabled = false; $("#an-btn").textContent = t("an_run"); }
}

function renderAnalysis() {
  const r = S.results[S.vid];
  const box = $("#an-results");
  if (!r || !box) return;
  $("#video-meta").innerHTML = videoMeta(curVideo(), r);
  const e = r.ensemble;
  const comparable = r.predictions.filter((p) => COMPARABLE.includes(p.key));
  const agree = e ? e.votes : 0;
  const dur = r.video.decoded_frames / r.video.fps;
  box.innerHTML = `
  ${e ? `<div class="card consensus fade-in" style="margin-top:18px">
    <div><h4>${t("ensemble")}</h4><div class="big">${esc(e.top_labels[0])}</div>
      <div class="small muted">${t("ens_sub", { p: pct(e.top_probs[0]), n: e.voters })}</div></div>
    <div style="margin-left:auto;text-align:right"><h4>${t("agreement")}</h4>
      <div class="big">${agree}/${e.voters}</div>
      <div class="votes" style="justify-content:flex-end">${comparable.map((p) => `<i style="background:${p.top_labels[0] === e.top_labels[0] ? color(p.key) : "var(--surface-2)"}" data-tip="${esc(name(p.key))}: ${esc(p.top_labels[0])}"></i>`).join("")}</div></div>
    <div style="min-width:260px;max-width:340px;flex:1">${Charts.hbars(e.top_labels.map((l, i) => ({ name: l, value: e.top_probs[i], display: pct(e.top_probs[i]), color: "var(--ink-2)" })), { max: 1 })}</div>
  </div>` : ""}
  <h2 class="section-title">${t("per_model")}<span class="faint">${t("per_model_sub")}</span></h2>
  <div class="grid g4">${r.predictions.map((p) => {
    const conf = p.top_probs[0];
    const lvl = conf >= 0.7 ? "good" : conf >= 0.3 ? "warn" : "bad";
    const ent = p.entropy / p.max_entropy;
    return `<div class="card pred-card fade-in" style="border-top:3px solid ${color(p.key)}">
      <div class="top">${tag(p.key)}<span class="badge ${lvl}">${pct(conf)}</span></div>
      <div class="label">${esc(p.top_labels[0])}</div>
      <div class="tiny faint" style="margin-bottom:12px">${t("pred_meta", { pre: fmt(p.preprocess_ms, 1), inf: fmt(p.inference_ms, 1), ent: fmt(ent * 100, 0) })}</div>
      ${Charts.hbars(p.top_labels.map((l, i) => ({ name: l, value: p.top_probs[i], display: pct(p.top_probs[i]), color: color(p.key), dim: i > 0 })), { max: 1 })}
      ${e && COMPARABLE.includes(p.key) && p.top_labels[0] !== e.top_labels[0] ? `<div class="note warn small" style="margin-top:12px">${t("disagrees")}</div>` : ""}
    </div>`;
  }).join("")}</div>

  <h2 class="section-title">${t("timeline")}<span class="faint">${t("timeline_sub")}</span></h2>
  <div class="card" id="tl-card"></div>

  <h2 class="section-title">${t("sampling")}<span class="faint">${t("sampling_sub")}</span></h2>
  <div class="card">
    <div class="lanes">${r.predictions.map((p) => {
      const s = r.sampling[p.key];
      // The window a model covers is num_frames x stride frames long (the last
      // sampled frame stands for one stride), unless the video is shorter.
      const a = s.times[0], spec = S.M[p.key];
      const b = Math.min(dur, a + (spec.num_frames * spec.sampling_rate) / r.video.fps);
      return `<div class="lane"><span>${tag(p.key)}</span><div class="track">
        <span class="span" style="left:${(a / dur) * 100}%;width:${Math.max(0.5, ((b - a) / dur) * 100)}%;background:${color(p.key)}"></span>
        ${s.times.map((tt, i) => `<span class="tick" style="left:${(tt / dur) * 100}%;background:${color(p.key)}" data-tip="${esc(name(p.key))} · ${t("frame")} ${s.indices[i]} · ${tt.toFixed(2)} s"></span>`).join("")}
      </div><span class="tiny muted">${s.indices.length} ${t("frames")} · ${fmt(b - a, 1)} s</span></div>`;
    }).join("")}
      <div class="axis"><span></span><div class="scale"><span>0 s</span><span>${fmt(dur / 2, 1)} s</span><span>${fmt(dur, 1)} s</span></div><span></span></div>
    </div>
    <div class="hr"></div>
    <div class="row between" style="margin-bottom:8px"><h3>${t("frames_seen")}</h3>
      <div class="seg" id="thumb-seg">${r.predictions.map((p, i) => `<button class="${i === 0 ? "on" : ""}" data-act="thumb-model" data-key="${p.key}">${esc(name(p.key))}</button>`).join("")}</div></div>
    <div class="thumbs" id="thumbs"></div>
    <div class="tiny faint">${t("frames_seen_sub")}</div>
  </div>

  <h2 class="section-title">${t("model_input")}<span class="faint">${t("model_input_sub")}</span></h2>
  <div class="grid g-side">
    <div class="card"><div class="views">${r.predictions.map((p) => `<div class="view"><figure><img src="${r.sampling[p.key].model_view}"><figcaption>${tag(p.key)}<br><span class="tiny faint">${esc(S.M[p.key].input_shape)}</span></figcaption></figure></div>`).join("")}</div></div>
    <div class="card"><h3 style="margin-bottom:10px">${t("crop_regions")}</h3>
      <div class="frame-box" id="crop-frame" style="width:100%"><img src="${r.middle_frame}" style="width:100%">
        ${r.predictions.map((p) => { const [x0, y0, x1, y1] = r.sampling[p.key].crop_box; const [W, H] = r.video.decoded_size; return `<span class="box" style="border-color:${color(p.key)};left:${(x0 / W) * 100}%;top:${(y0 / H) * 100}%;width:${((x1 - x0) / W) * 100}%;height:${((y1 - y0) / H) * 100}%"></span>`; }).join("")}
      </div>
      <p class="small muted" style="margin-top:10px">${t("crop_note")}</p></div>
  </div>
  <div class="row" style="margin-top:18px"><button class="btn" data-act="export">${t("export_json")}</button><a class="btn" href="#explain">${t("go_explain")} →</a></div>`;
  showThumbs(r.predictions[0].key);
  renderTimelineCard();
}

function showThumbs(key) {
  const r = S.results[S.vid];
  if (!r || !$("#thumbs")) return;
  const idx = new Set(r.sampling[key].indices);
  $("#thumbs").innerHTML = r.sampling[key].indices.map((i) => `<img src="${r.thumbs[i]}" data-tip="${t("frame")} ${i} · ${(i / r.video.fps).toFixed(2)} s" class="sel">`).join("");
  $$("#thumb-seg button").forEach((b) => b.classList.toggle("on", b.dataset.key === key));
}

function renderTimelineCard() {
  const c = $("#tl-card");
  if (!c) return;
  const tl = S.timeline[S.vid];
  if (!tl) { c.innerHTML = S.busy.timeline ? spin(t("timeline_busy")) : `<div class="empty">${t("timeline_empty")}</div>`; return; }
  const pal = labelPalette(tl.models.map((m) => m.labels));
  const changes = tl.models.map((m) => m.labels.filter((l, i) => i && l !== m.labels[i - 1]).length);
  c.innerHTML = `${Charts.timeline(tl.models.map((m) => ({ ...m, name: name(m.key) })), tl.duration, pal)}
    <div class="row between" style="margin-top:10px"><div class="legend">${Object.entries(pal).map(([l, col]) => `<span><span class="swatch" style="background:${col}"></span>${esc(l)}</span>`).join("")}</div>
    </div>
    <div class="tiny faint" style="margin-top:6px">${tl.models.map((m, i) => `${esc(name(m.key))}: ${m.times.length} ${t("windows")} × ${fmt(m.span_s, 1)} s, ${changes[i]} ${t("label_changes")}`).join(" · ")}</div>`;
  $("#tl-svg")?.addEventListener("click", (ev) => {
    const svg = ev.currentTarget, rect = svg.getBoundingClientRect();
    const x = ((ev.clientX - rect.left) / rect.width) * 900;
    const time = ((x - 130) / (900 - 142)) * tl.duration;
    const v = $("#video");
    if (v && time >= 0) { v.currentTime = Math.min(time, v.duration || time); }
  });
}

/* ================================================================ IMAGE PROCESSING */

RENDER.imageproc = async (el) => {
  el.innerHTML = spin();
  if (!S.models.length) await loadModels();
  await ensureVideos();
  const v = curVideo();
  const dur = v ? v.duration : 0;
  if (S.ipTime != null && S.ipTime > dur) S.ipTime = null;   // null: server picks the busiest frame
  el.innerHTML = `
  <div class="page-head"><div><h1>${t("ip_title")}</h1><p>${t("ip_sub")}</p></div></div>
  <div class="card" style="padding:14px 16px"><div class="row between">
    <div class="row">${videoSelect()}
      <div class="seg">${COMPARABLE.map((k) => `<button class="${S.ipModel === k ? "on" : ""}" data-act="ip-model" data-key="${k}">${esc(name(k))}</button>`).join("")}</div>
      <label class="small muted">${t("ip_time")} <input type="range" id="ip-time" min="0" max="${Math.max(0, dur - 0.1).toFixed(1)}" step="0.1" value="${S.ipTime ?? dur / 2}" data-act="ip-time" style="width:200px"> <b id="ip-time-v">${S.ipTime == null ? "…" : fmt(S.ipTime, 1) + " s"}</b></label>
    </div>
    <button class="btn primary" data-act="ip-run" id="ip-btn">${t("ip_run")}</button></div>
    <div class="tiny faint" style="margin-top:8px">${t("ip_model_note")}</div></div>
  <div id="ip-out" style="margin-top:6px">${spin()}</div>`;
  runImageProc();
};

const ipKey = () => `${S.vid}|${S.ipModel}|${S.ipTime}`;

async function runImageProc() {
  const key = ipKey();
  if (!S.ip[key]) {
    const box = $("#ip-out");
    if (box) box.innerHTML = spin(t("ip_busy"));
    try { S.ip[key] = await api("/api/imageproc", { video_id: S.vid, model: S.ipModel, time: S.ipTime }); }
    catch (e) { if ($("#ip-out")) $("#ip-out").innerHTML = `<div class="note bad">${esc(e.message)}</div>`; return; }
  }
  const r = S.ip[key];
  if (S.ipTime == null) {            // remember the moment the server chose
    S.ipTime = +r.time.toFixed(1);
    S.ip[ipKey()] = r;
    if ($("#ip-time")) { $("#ip-time").value = S.ipTime; $("#ip-time-v").textContent = fmt(S.ipTime, 1) + " s"; }
  }
  if ($("#ip-out") && (key === ipKey() || S.ip[ipKey()] === r)) $("#ip-out").innerHTML = imageProcHtml(r);
}

function fig(src, title, sub, { pixelated = false } = {}) {
  return `<figure style="margin:0;min-width:0"><img src="${src}" style="width:100%;border-radius:8px;display:block;background:#000;${pixelated ? "image-rendering:pixelated" : ""}">
    <figcaption style="margin-top:6px"><b class="small">${title}</b>${sub ? `<div class="tiny faint">${sub}</div>` : ""}</figcaption></figure>`;
}

function kernelHtml(k) {
  return `<table style="width:auto;font-family:var(--mono);font-size:12px">${k.map((r) => `<tr>${r.map((v) => `<td style="padding:3px 8px;text-align:right;border:1px solid var(--border);color:${v > 0 ? "var(--good)" : v < 0 ? "var(--bad)" : "var(--ink-3)"}">${v}</td>`).join("")}</tr>`).join("")}</table>`;
}

function imageProcHtml(r) {
  const p = r.preprocessing, im = p.images, e = r.edges, m = r.motion, F = r.filters || {};
  const [ow, oh] = p.size.original, [rw, rh] = p.size.resized, c = p.size.crop;
  const RGB = ["#e5484d", "#30a46c", "#3e63dd"];
  const statRow = (st, lbl) => `<tr><td>${lbl}</td>${[0, 1, 2].map((i) => `<td class="num">${fmt(st.mean[i], 3)}</td><td class="num">${fmt(st.std[i], 3)}</td>`).join("")}</tr>`;
  const arrow = '<div class="arrow" style="align-self:center">→</div>';
  return `
  <h2 class="section-title">1. ${t("ip_pre")}<span class="faint">${t("ip_pre_sub", { m: esc(name(r.model)) })}</span></h2>
  <div class="card"><div style="display:grid;grid-template-columns:1fr 26px 1fr 26px 1fr 26px 0.8fr 26px 0.8fr;gap:4px;align-items:start">
    ${fig(im.bgr, t("ip_bgr"), t("ip_bgr_d"))}${arrow}
    ${fig(im.rgb, t("ip_rgb"), `${ow}×${oh} · cv2.cvtColor(BGR→RGB)`)}${arrow}
    ${fig(im.resized, t("ip_resize"), `${ow}×${oh} → ${rw}×${rh} (×${fmt(p.scale, 2)}) · ${t("ip_bilinear")}`)}${arrow}
    ${fig(im.crop, t("ip_crop"), `${c}×${c} ${t("ip_center")}`)}${arrow}
    ${fig(im.normalized, t("ip_norm"), `(x/255 − μ) / σ`)}
  </div>
  <div class="grid g2" style="margin-top:18px">
    <div><h4 style="margin-bottom:6px">${t("ip_hist_before")}</h4>${Charts.hist([0, 1, 2].map((i) => ({ color: RGB[i], values: p.hist_before[i] })), { lo: 0, hi: 1, ticks: [0, 0.25, 0.5, 0.75, 1], h: 115 })}</div>
    <div><h4 style="margin-bottom:6px">${t("ip_hist_after")}</h4>${Charts.hist([0, 1, 2].map((i) => ({ color: RGB[i], values: p.hist_after[i] })), { lo: -2.5, hi: 2.5, ticks: [-2, -1, 0, 1, 2], h: 115 })}</div>
  </div>
  <div class="legend" style="margin:6px 0 12px"><span><span class="swatch" style="background:${RGB[0]}"></span>R</span><span><span class="swatch" style="background:${RGB[1]}"></span>G</span><span><span class="swatch" style="background:${RGB[2]}"></span>B</span></div>
  <div class="grid g2"><div class="table-wrap"><table><thead><tr><th></th><th class="num" style="text-transform:none">μ R</th><th class="num" style="text-transform:none">σ R</th><th class="num" style="text-transform:none">μ G</th><th class="num" style="text-transform:none">σ G</th><th class="num" style="text-transform:none">μ B</th><th class="num" style="text-transform:none">σ B</th></tr></thead><tbody>
    ${statRow(p.stats_before, t("ip_before"))}${statRow(p.stats_after, t("ip_after"))}
    <tr><td class="faint">${t("ip_used")}</td>${[0, 1, 2].map((i) => `<td class="num faint">${p.mean[i]}</td><td class="num faint">${p.std[i]}</td>`).join("")}</tr></tbody></table></div>
    <div class="note small">${t("ip_pre_note")}</div></div></div>

  <h2 class="section-title">2. ${t("ip_edges")}<span class="faint">${t("ip_edges_sub")}</span></h2>
  <div class="card"><div class="grid" style="grid-template-columns:repeat(5,minmax(0,1fr))">
    ${fig(e.images.gray, t("ip_gray"), "0.299R + 0.587G + 0.114B")}
    ${fig(e.images.sobel_x, "Sobel x", t("ip_sx"))}
    ${fig(e.images.sobel_y, "Sobel y", t("ip_sy"))}
    ${fig(e.images.magnitude, t("ip_mag"), "√(Gx² + Gy²)")}
    ${fig(e.images.canny, "Canny", t("ip_canny", { p: pct(e.edge_share, 0) }))}
  </div>
  <div class="row" style="margin-top:16px;gap:28px;align-items:flex-start">
    <div><h4 style="margin-bottom:6px">Sobel x</h4>${kernelHtml(e.kernels.sobel_x)}</div>
    <div><h4 style="margin-bottom:6px">Sobel y</h4>${kernelHtml(e.kernels.sobel_y)}</div>
    <div class="note small" style="flex:1;min-width:280px">${t("ip_edges_note")}</div></div></div>

  <h2 class="section-title">3. ${t("ip_motion")}<span class="faint">${t("ip_motion_sub")}</span></h2>
  <div class="card"><div class="grid" style="grid-template-columns:repeat(5,minmax(0,1fr))">
    ${fig(m.images.a, t("ip_frame") + " " + m.frames[0], fmt(m.times[0], 2) + " s")}
    ${fig(m.images.b, t("ip_frame") + " " + m.frames[1], fmt(m.times[1], 2) + " s")}
    ${fig(m.images.difference, t("ip_diff"), t("ip_diff_d", { p: pct(m.moving_share, 0) }))}
    ${fig(m.images.energy, t("ip_energy"), t("ip_energy_d"))}
    ${fig(m.images.flow, t("ip_flow"), t("ip_flow_d", { a: fmt(m.mean_flow_px, 2), b: fmt(m.max_flow_px, 1) }))}
  </div>
  <div class="row" style="margin-top:14px;gap:18px;align-items:center"><img src="${m.images.wheel}" style="width:72px;height:72px;border-radius:50%">
    <div class="note small" style="flex:1">${t("ip_motion_note")}</div></div></div>

  <h2 class="section-title">4. ${t("ip_learned")}<span class="faint">${t("ip_learned_sub")}</span></h2>
  ${F.i3d ? `<div class="grid g-side">
    <div class="card"><h3>I3D R50 · ${t("ip_first_conv")} <span class="badge mono">${F.i3d.shape.join("×")}</span></h3>
      <p class="small muted" style="margin:4px 0 12px">${t("ip_i3d_grid")}</p>
      <img src="${F.i3d.grid}" style="width:100%;max-width:520px;image-rendering:pixelated;border-radius:6px"></div>
    <div class="card"><h3>${t("ip_time_filters")}</h3><p class="small muted" style="margin:4px 0 12px">${t("ip_time_filters_d")}</p>
      <div class="stack" style="gap:8px">${F.i3d.temporal.map((f) => `<div class="row" style="gap:10px"><span class="tiny faint mono" style="width:36px">#${f.index}</span><img src="${f.image}" style="height:36px;image-rendering:pixelated"><span class="tiny" data-tip="${t("ip_spread")}: ${pct(f.spread, 0)} · ${t("ip_consistency")}: ${fmt(f.consistency, 2)}"><b>${t("ip_kind_" + f.kind)}</b></span></div>`).join("")}</div>
      <div class="tiny faint" style="margin-top:10px">${t("ip_share", { s: pct(F.i3d.share_single, 0), m: pct(F.i3d.share_motion, 0) })}</div></div>
  </div>` : `<div class="note warn">${t("models_loading_note")}</div>`}
  ${F.slowfast ? `<div class="grid g2" style="margin-top:16px">
    <div class="card"><h3>SlowFast · ${t("ip_slow")} <span class="badge mono">${F.slowfast.slow_shape.join("×")}</span></h3><p class="small muted" style="margin:4px 0 12px">${t("ip_slow_d")}</p>
      <img src="${F.slowfast.slow}" style="width:100%;max-width:420px;image-rendering:pixelated;border-radius:6px"></div>
    <div class="card"><h3>SlowFast · ${t("ip_fast")} <span class="badge mono">${F.slowfast.fast_shape.join("×")}</span></h3><p class="small muted" style="margin:4px 0 12px">${t("ip_fast_d")}</p>
      <img src="${F.slowfast.fast}" style="width:100%;max-width:520px;image-rendering:pixelated;border-radius:6px"></div>
  </div>` : ""}
  ${F.videomae ? `<div class="card" style="margin-top:16px"><h3>VideoMAE · ${t("ip_patch")} <span class="badge mono">${F.videomae.shape.join("×")}</span></h3><p class="small muted" style="margin:4px 0 12px">${t("ip_patch_d")}</p>
      <img src="${F.videomae.grid}" style="width:100%;max-width:760px;image-rendering:pixelated;border-radius:6px"></div>` : ""}
  ${r.feature_maps.length ? `<div class="card" style="margin-top:16px"><h3>${t("ip_fmaps")}</h3><p class="small muted" style="margin:4px 0 12px">${t("ip_fmaps_d")}</p>
    <div class="grid" style="grid-template-columns:repeat(8,minmax(0,1fr))">${r.feature_maps.map((f) => fig(f.image, `${t("ip_channel")} ${f.channel}`, `${t("ip_mean_act")} ${fmt(f.mean, 2)}`)).join("")}</div></div>` : ""}
  <div class="note" style="margin-top:16px">${t("ip_summary")}</div>`;
}

/* ================================================================ EXPLAIN */

RENDER.explain = async (el) => {
  if (!S.models.length) await loadModels();
  await ensureVideos();
  const keys = COMPARABLE.filter((k) => S.M[k]);
  el.innerHTML = `
  <div class="page-head"><div><h1>${t("ex_title")}</h1><p>${t("ex_sub")}</p></div>
    <div class="row">${videoSelect()}</div></div>

  <div class="card"><div class="card-head"><div><h3>${t("occ_title")}</h3><p>${t("occ_sub")}</p></div>
    <div class="row"><select id="occ-grid"><option value="5">5×5</option><option value="7" selected>7×7</option><option value="10">10×10</option></select>
    <button class="btn primary" data-act="occlusion" id="occ-btn">${t("occ_run")}</button></div></div>
    <div id="occ-out">${occlusionHtml()}</div>
    <div class="row" style="margin-top:12px;gap:16px"><span class="tiny faint">${t("occ_legend_low")}</span><div class="legend-grad" style="width:200px"></div><span class="tiny faint">${t("occ_legend_high")}</span></div>
  </div>

  <div class="card" style="margin-top:16px"><div class="card-head"><div><h3>${t("tmp_title")}</h3><p>${t("tmp_sub")}</p></div>
    <button class="btn primary" data-act="temporal" id="tmp-btn">${t("tmp_run")}</button></div>
    <div class="grid g4" style="margin-bottom:14px">${["original", "reversed", "shuffled", "static"].map((v) => `<div class="note small" style="background:var(--surface-2);border-color:var(--border)"><b>${t("var_" + v)}</b><br><span class="muted">${t("var_" + v + "_d")}</span></div>`).join("")}</div>
    <div id="tmp-out">${temporalHtml()}</div>
  </div>
  <div class="note" style="margin-top:16px">${t("ex_note")}</div>`;
  needModels(el);
};

function occlusionHtml() {
  const o = S.occlusion[S.vid];
  if (S.busy.occlusion) return spin(t("occ_busy"));
  if (!o) return `<div class="empty">${t("occ_empty")}</div>`;
  return `<div class="grid g4">${Object.entries(o).map(([k, r]) => {
    const g = r.grid, mx = Math.max(r.max_score, 1e-6), drops = r.drop.flat(), flips = r.flips.flat();
    return `<div><div class="row between" style="margin-bottom:8px">${tag(k)}<span class="badge">${esc(r.label)} ${pct(r.prob, 0)}</span></div>
      <div class="heat"><img src="${r.crop}"><div class="cells" style="grid-template-columns:repeat(${g},1fr);grid-template-rows:repeat(${g},1fr)">
      ${r.score.flat().map((d, i) => `<div style="background:${heatColor(d / mx)};${flips[i] ? "outline:2px solid white;outline-offset:-2px" : ""}" data-tip="${t("occ_cell", { d: pct(drops[i], 1), l: fmt(d, 2) })}${flips[i] ? "<br>" + t("occ_flip") : ""}"></div>`).join("")}</div></div>
      <div class="tiny faint" style="margin-top:6px">${t("occ_stats", { m: pct(r.max_drop, 0), n: r.forward_passes, ms: fmt(r.elapsed_ms / 1000, 1), f: flips.filter(Boolean).length })}</div></div>`;
  }).join("")}</div>`;
}

async function runOcclusion() {
  const keys = COMPARABLE.filter((k) => S.M[k]);
  const grid = +$("#occ-grid").value;
  const vid = S.vid;
  S.busy.occlusion = true; S.occlusion[vid] = null;
  $("#occ-out").innerHTML = occlusionHtml();
  $("#occ-btn").disabled = true;
  const out = {};
  try {
    for (const k of keys) {
      out[k] = await api("/api/occlusion", { video_id: vid, model: k, grid });
      S.occlusion[vid] = { ...out };
      S.busy.occlusion = false;
      if ($("#occ-out") && S.vid === vid) $("#occ-out").innerHTML = occlusionHtml() + (Object.keys(out).length < keys.length ? spin(t("occ_busy")) : "");
    }
  } catch (e) { toast(e.message, true); }
  S.busy.occlusion = false;
  if ($("#occ-out")) { $("#occ-out").innerHTML = occlusionHtml(); $("#occ-btn").disabled = false; }
}

function temporalHtml() {
  const r = S.temporal[S.vid];
  if (S.busy.temporal) return spin(t("tmp_busy"));
  if (!r) return `<div class="empty">${t("tmp_empty")}</div>`;
  const V = ["original", "reversed", "shuffled", "static"];
  return `<div class="table-wrap"><table><thead><tr><th>${t("model")}</th>${V.map((v) => `<th>${t("var_" + v)}</th>`).join("")}<th>${t("tmp_reading")}</th></tr></thead><tbody>
    ${r.map((m) => {
      const o = m.variants.original;
      return `<tr><td>${tag(m.key)}<div class="tiny faint">${esc(m.reference_label)}</div></td>
        ${V.map((v) => {
          const x = m.variants[v];
          const same = x.labels[0] === m.reference_label;
          const rel = x.reference_prob / Math.max(o.reference_prob, 1e-9);
          return `<td style="min-width:150px;white-space:normal"><div class="bar" style="margin-bottom:5px"><i style="width:${x.reference_prob * 100}%;background:${color(m.key)}"></i></div>
            <span class="small"><b>${pct(x.reference_prob, 0)}</b>${v !== "original" ? ` <span class="faint">(${signed((rel - 1) * 100)}%)</span>` : ""}</span>
            ${same ? "" : `<div class="tiny" style="color:var(--bad)">→ ${esc(x.labels[0])} ${pct(x.probs[0], 0)}</div>`}</td>`;
        }).join("")}
        <td style="white-space:normal;max-width:300px" class="small">${temporalReading(m)}</td></tr>`;
    }).join("")}</tbody></table></div>`;
}

function signed(v) {
  const r = Math.round(v);
  return r === 0 ? "±0" : (r > 0 ? "+" : "−") + Math.abs(r);
}

function temporalReading(m) {
  const o = m.variants.original.reference_prob;
  const st = m.variants.static, sh = m.variants.shuffled, rv = m.variants.reversed;
  const keepStatic = st.labels[0] === m.reference_label && st.reference_prob >= 0.6 * o;
  const keepShuf = sh.labels[0] === m.reference_label && sh.reference_prob >= 0.6 * o;
  const out = [];
  if (keepStatic) out.push(t("tr_static_ok"));
  else out.push(t("tr_static_bad"));
  if (!keepShuf) out.push(t("tr_order"));
  else if (!keepStatic) out.push(t("tr_bag"));
  if (rv.change > 0.25) out.push(t("tr_dir"));
  return out.join(" ");
}

async function runTemporal() {
  const keys = COMPARABLE.filter((k) => S.M[k]);
  const vid = S.vid;
  S.busy.temporal = true;
  $("#tmp-out").innerHTML = temporalHtml();
  try { S.temporal[vid] = await api("/api/temporal", { video_id: vid, models: keys }); } catch (e) { toast(e.message, true); }
  S.busy.temporal = false;
  if ($("#tmp-out")) $("#tmp-out").innerHTML = temporalHtml();
}

/* ================================================================ PERFORMANCE */

RENDER.performance = async (el) => {
  el.innerHTML = spin();
  if (!S.models.length) await loadModels();
  await ensureVideos();
  if (!S._benchLoaded2) { S._benchLoaded2 = true; try { S.bench = await api("/api/benchmark/saved"); } catch (_) {} }
  if (!S.evaluation) { try { S.evaluation = await api("/api/evaluation"); } catch (_) {} }
  const b = S.bench[S.benchMode];
  el.innerHTML = `
  <div class="page-head"><div><h1>${t("pf_title")}</h1><p>${t("pf_sub")}</p></div></div>
  <div class="card" style="padding:14px 16px"><div class="row between">
    <div class="row">
      <div class="seg">${["gpu-fp32", "gpu-fp16", "cpu-fp32"].map((m) => `<button class="${S.benchMode === m ? "on" : ""}" data-act="bench-mode" data-mode="${m}">${t("mode_" + m)}</button>`).join("")}</div>
      <select id="bench-runs">${[5, 10, 20, 30].map((n) => `<option ${n === S.benchRuns ? "selected" : ""}>${n}</option>`).join("")}</select><span class="small muted">${t("runs")}</span>
      ${videoSelect()}
    </div>
    <button class="btn primary" data-act="benchmark" id="bench-btn">${t("pf_run")}</button></div>
    ${S.benchMode === "cpu-fp32" ? `<div class="note warn small" style="margin-top:10px">${t("cpu_note")}</div>` : ""}
  </div>
  <div id="bench-out" style="margin-top:16px">${benchHtml(b)}</div>`;
  needModels(el);
};

function benchHtml(b) {
  if (S.busy.bench) return spin(t("pf_busy"));
  const ref = !b;
  const rows = b ? b.results : COMPARABLE.map((k) => ({ key: k, model: name(k), ...REF_BENCH[k], latency_std_ms: null, frames_per_s: null, label: null }));
  const ev = S.evaluation?.available ? S.evaluation : null;
  const acc = (k) => ev?.models[k] ? ev.models[k].top1 * 100 : S.M[k]?.k400_top1;
  const best = (f, dir = 1) => rows.map((r) => r[f]).filter((x) => x != null).sort((a, c) => dir * (c - a))[0];
  const fp32 = S.bench["gpu-fp32"], fp16 = S.bench["gpu-fp16"];
  return `
  ${ref ? `<div class="note" style="margin-bottom:16px">${t("pf_ref_note")}</div>` : `<div class="small muted" style="margin-bottom:12px">${t("pf_meta", { d: esc(b.device), r: b.runs, v: esc(b.video), t: esc(b.time) })}</div>`}
  <div class="grid g2">
    <div class="card"><div class="card-head"><div><h3>${t("pf_latency")}</h3><p>${t("pf_latency_sub")}</p></div></div>
      ${Charts.hbars(rows.map((r) => ({ name: name(r.key), value: r.end_to_end_ms, color: color(r.key), display: fmt(r.end_to_end_ms, 1) + " ms", swatch: true, marker: r.latency_ms, markerTip: `forward ${fmt(r.latency_ms, 1)} ms${r.latency_std_ms != null ? " ± " + fmt(r.latency_std_ms, 1) : ""}`, tip: `${t("forward")}: ${fmt(r.latency_ms, 1)} ms · ${t("preprocess")}: ${fmt(r.end_to_end_ms - r.latency_ms, 1)} ms` })))}
      <div class="tiny faint" style="margin-top:8px">${t("pf_marker")}</div></div>
    <div class="card"><div class="card-head"><div><h3>${t("pf_throughput")}</h3><p>${t("pf_throughput_sub")}</p></div></div>
      ${Charts.hbars(rows.map((r) => ({ name: name(r.key), value: r.clips_per_s, color: color(r.key), display: fmt(r.clips_per_s, 1), swatch: true })))}
      <div class="tiny faint" style="margin-top:8px">${t("realtime_note")}</div></div>
    <div class="card"><div class="card-head"><div><h3>${t("pf_memory")}</h3><p>${t("pf_memory_sub")}</p></div></div>
      ${Charts.hbars(rows.map((r) => ({ name: name(r.key), value: r.weights_mb + r.peak_mem_mb, color: color(r.key), display: fmt(r.weights_mb + r.peak_mem_mb, 0) + " MB", swatch: true, marker: r.weights_mb, markerTip: `${t("weights")} ${fmt(r.weights_mb, 0)} MB`, tip: `${t("weights")}: ${fmt(r.weights_mb, 0)} MB · ${t("activations")}: ${fmt(r.peak_mem_mb, 0)} MB` })))}
      <div class="tiny faint" style="margin-top:8px">${t("pf_mem_marker")}</div></div>
    <div class="card"><div class="card-head"><div><h3>${t("pf_tradeoff")}</h3><p>${t(ev ? "pf_tradeoff_sub" : "pf_tradeoff_sub_pub")}</p></div></div>
      ${Charts.scatter(rows.map((r) => ({ x: r.end_to_end_ms, y: acc(r.key), r: 6 + Math.sqrt(r.params_m) * 0.9, color: color(r.key), label: name(r.key), tip: `${name(r.key)}<br>${fmt(r.end_to_end_ms, 1)} ms · top-1 ${pct((acc(r.key)) / 100)} · ${fmt(r.params_m, 1)}M params` })), { xLabel: t("pf_x"), yLabel: t("pf_y"), xFmt: (v) => v.toFixed(0), yFmt: (v) => v.toFixed(0), xMin: 0 })}
      <div class="tiny faint">${t("pf_pareto")}</div></div>
  </div>
  <div class="card flush" style="margin-top:16px"><div class="table-wrap"><table>
    <thead><tr><th>${t("model")}</th><th class="num">${t("params")}</th><th class="num">${t("forward")}</th><th class="num">E2E</th><th class="num">${t("clips_s")}</th><th class="num">${t("frames_s")}</th><th class="num">${t("weights")}</th><th class="num">${t("activations")}</th><th class="num">${t(ev ? "measured_top1" : "published")}</th>${b?.mode !== "gpu-fp32" && b ? `<th>${t("same_pred")}</th>` : ""}</tr></thead>
    <tbody>${rows.map((r) => `<tr><td><div class="cell-model"><span class="swatch" style="background:${color(r.key)}"></span>${esc(name(r.key))}</div></td>
      <td class="num">${fmt(r.params_m, 1)} M</td>
      <td class="num ${r.latency_ms === best("latency_ms", -1) ? "best" : ""}">${fmt(r.latency_ms, 1)}${r.latency_std_ms != null ? ` <span class="faint">± ${fmt(r.latency_std_ms, 1)}</span>` : ""} ms</td>
      <td class="num">${fmt(r.end_to_end_ms, 1)} ms</td>
      <td class="num ${r.clips_per_s === best("clips_per_s") ? "best" : ""}">${fmt(r.clips_per_s, 1)}</td>
      <td class="num">${r.frames_per_s != null ? fmt(r.frames_per_s, 0) : "–"}</td>
      <td class="num">${fmt(r.weights_mb, 0)} MB</td><td class="num">${fmt(r.peak_mem_mb, 0)} MB</td>
      <td class="num">${pct((acc(r.key)) / 100)}</td>
      ${b?.mode !== "gpu-fp32" && b ? `<td>${r.same_as_fp32 ? `<span class="badge good">✓ ${esc(r.label)}</span>` : `<span class="badge bad">✗ ${esc(r.label)}</span>`}</td>` : ""}</tr>`).join("")}</tbody></table></div></div>
  ${fp32 && fp16 ? `<div class="card" style="margin-top:16px"><div class="card-head"><div><h3>${t("pf_fp16")}</h3><p>${t("pf_fp16_sub")}</p></div></div>
    ${Charts.hbars(fp16.results.map((r) => { const a = fp32.results.find((x) => x.key === r.key); return { name: name(r.key), value: a.end_to_end_ms / r.end_to_end_ms, color: color(r.key), display: "×" + fmt(a.end_to_end_ms / r.end_to_end_ms, 2), swatch: true, tip: `fp32 ${fmt(a.end_to_end_ms, 1)} ms → fp16 ${fmt(r.end_to_end_ms, 1)} ms` }; }))}</div>` : ""}
  <div class="note" style="margin-top:16px">${t("pf_method")}</div>`;
}

async function runBenchmark() {
  const keys = COMPARABLE.filter((k) => S.M[k]);
  S.benchRuns = +$("#bench-runs").value;
  S.busy.bench = true;
  $("#bench-out").innerHTML = benchHtml();
  $("#bench-btn").disabled = true;
  try { S.bench[S.benchMode] = await api("/api/benchmark", { video_id: S.vid, models: keys, runs: S.benchRuns, mode: S.benchMode }); }
  catch (e) { toast(e.message, true); }
  S.busy.bench = false;
  if ($("#bench-out")) { $("#bench-out").innerHTML = benchHtml(S.bench[S.benchMode]); $("#bench-btn").disabled = false; }
}

/* ================================================================ ACCURACY */

RENDER.accuracy = async (el) => {
  if (!S.models.length) await loadModels();
  el.innerHTML = spin();
  try { S.evaluation = await api("/api/evaluation"); } catch (e) { el.innerHTML = `<div class="note bad">${esc(e.message)}</div>`; return; }
  const ev = S.evaluation;
  if (!ev.available) {
    el.innerHTML = `<div class="page-head"><div><h1>${t("ac_title")}</h1><p>${t("ac_sub")}</p></div></div><div class="note warn">${t("ac_missing")}</div>
      <pre style="margin-top:12px">python tools/k400_val_subset.py\npython evaluate.py data/eval</pre>`;
    return;
  }
  const m = ev.models, K = ev.keys;
  const sorted = [...K].sort((a, b) => m[b].top1 - m[a].top1);
  el.innerHTML = `
  <div class="page-head"><div><h1>${t("ac_title")}</h1><p>${t("ac_sub")}</p></div></div>
  <div class="grid g4">
    <div class="card kpi"><div class="label">${t("ac_n")}</div><div class="value">${ev.n}</div><div class="sub">${t("ac_n_sub", { c: ev.num_classes })}</div></div>
    <div class="card kpi"><div class="label">${t("ac_best")}</div><div class="value">${pct(m[sorted[0]].top1)}</div><div class="sub">${esc(name(sorted[0]))} · 95% CI ${pct(m[sorted[0]].top1_ci[0], 0)}–${pct(m[sorted[0]].top1_ci[1], 0)}</div></div>
    <div class="card kpi"><div class="label">${t("ac_ens")}</div><div class="value">${pct(m.ensemble.top1)}</div><div class="sub">${t("ac_ens_sub", { d: fmt((m.ensemble.top1 - m[sorted[0]].top1) * 100, 1) })}</div></div>
    <div class="card kpi"><div class="label">${t("ac_oracle")}</div><div class="value">${pct(ev.oracle_top1)}</div><div class="sub">${t("ac_oracle_sub", { a: pct(ev.all_right) })}</div></div>
  </div>

  <div class="grid g2" style="margin-top:16px">
    <div class="card"><div class="card-head"><div><h3>Top-1</h3><p>${t("ac_top1_sub")}</p></div></div>
      ${Charts.hbars([...K, "ensemble"].map((k) => ({ name: k === "ensemble" ? t("ensemble") : name(k), value: m[k].top1 * 100, err: m[k].top1_ci.map((x) => x * 100), marker: S.M[k]?.k400_top1, markerColor: "var(--bad)", markerTip: `${t("published")}: ${pct((S.M[k]?.k400_top1) / 100)}`, color: k === "ensemble" ? "var(--ink-2)" : color(k), display: pct(m[k].top1), swatch: true, tip: `95% CI: ${pct(m[k].top1_ci[0])} – ${pct(m[k].top1_ci[1])}` })), { max: 100 })}
      <div class="legend" style="margin-top:10px"><span><span class="errbar" style="position:relative;display:inline-block;width:14px;height:10px"></span>${t("ci95")}</span><span><span style="display:inline-block;width:3px;height:12px;background:var(--bad);border-radius:2px"></span>${t("published_marker")}</span></div></div>
    <div class="card"><div class="card-head"><div><h3>Top-5</h3><p>${t("ac_top5_sub")}</p></div></div>
      ${Charts.hbars([...K, "ensemble"].map((k) => ({ name: k === "ensemble" ? t("ensemble") : name(k), value: m[k].top5 * 100, err: m[k].top5_ci.map((x) => x * 100), marker: S.M[k]?.k400_top5, markerColor: "var(--bad)", markerTip: `${t("published")}: ${pct((S.M[k]?.k400_top5) / 100)}`, color: k === "ensemble" ? "var(--ink-2)" : color(k), display: pct(m[k].top5), swatch: true })), { max: 100 })}
      <div class="note small" style="margin-top:14px">${t("ac_gap_note")}</div></div>
  </div>

  <div class="grid g2" style="margin-top:16px">
    <div class="card"><div class="card-head"><div><h3>${t("ac_agree")}</h3><p>${t("ac_agree_sub")}</p></div></div>
      <div class="matrix" style="grid-template-columns:110px repeat(${K.length},1fr)"><div></div>${K.map((k) => `<div class="h">${esc(name(k))}</div>`).join("")}
      ${K.map((a, i) => `<div class="h" style="text-align:right">${esc(name(a))}</div>${K.map((b, j) => `<div class="c" style="background:${i === j ? "var(--surface-2)" : agreeColor(ev.agreement[i][j])};color:${i !== j && ev.agreement[i][j] > 0.75 ? "white" : "var(--ink)"}">${i === j ? "–" : pct(ev.agreement[i][j], 0)}</div>`).join("")}`).join("")}</div></div>
    <div class="card"><div class="card-head"><div><h3>${t("ac_sig")}</h3><p>${t("ac_sig_sub")} · <span class="badge good">p</span> ${t("significant")}, <span class="badge">p</span> ${t("not_significant")} (α = 0.05)</p></div></div>
      <div class="table-wrap"><table><thead><tr><th>${t("pair")}</th><th class="num">${t("only_a")}</th><th class="num">${t("only_b")}</th><th class="num">p</th></tr></thead><tbody>
      ${Object.entries(ev.significance).map(([pair, s]) => { const [a, b] = pair.split("|"); return `<tr><td style="white-space:normal">${esc(name(a))} <span class="faint">vs</span> ${esc(name(b))}</td><td class="num">${s.only_a}</td><td class="num">${s.only_b}</td><td class="num"><span class="badge ${s.p < 0.05 ? "good" : ""}" data-tip="${t(s.p < 0.05 ? "significant" : "not_significant")} (α = 0.05)">${s.p < 0.001 ? "&lt;0.001" : s.p.toFixed(3)}</span></td></tr>`; }).join("")}
      </tbody></table></div></div>
  </div>

  <h2 class="section-title">${t("ac_cal")}<span class="faint">${t("ac_cal_sub")}</span></h2>
  <div class="grid g4">${K.map((k) => { const c = m[k].calibration; return `<div class="card">${tag(k)}
    <div class="row" style="margin:8px 0 4px;gap:14px"><span class="small">ECE <b>${pct(c.ece)}</b></span><span class="small muted">${t("mean_conf")} ${pct(c.mean_confidence, 0)} · ${t("acc")} ${pct(c.accuracy, 0)}</span></div>
    ${Charts.reliability(c.bins, color(k))}<div class="tiny faint">${t(c.mean_confidence < c.accuracy ? "underconf" : "overconf")}</div></div>`; }).join("")}</div>

  <div class="grid g-side" style="margin-top:16px">
    <div class="card flush"><div style="padding:16px 18px 10px" class="row between"><div><h3>${t("ac_classes")}</h3><p class="small muted" style="margin:3px 0 0">${t("ac_classes_sub")}</p></div>
      <input type="search" placeholder="${t("search")}" data-act="class-filter" value="${esc(S.classQuery)}" style="width:170px"></div>
      <div class="table-wrap scroll-y" id="class-table">${classTable()}</div></div>
    <div class="card flush"><div style="padding:16px 18px 10px"><h3>${t("ac_conf")}</h3><p class="small muted" style="margin:3px 0 0">${t("ac_conf_sub")}</p></div>
      <div class="table-wrap scroll-y"><table><thead><tr><th>${t("true_class")}</th><th>${t("predicted")}</th><th class="num">${t("count")}</th></tr></thead><tbody>
      ${ev.confusions.map((c) => `<tr><td>${esc(c.true)}</td><td>${esc(c.predicted)}</td><td class="num">${c.count}</td></tr>`).join("")}</tbody></table></div></div>
  </div>

  <h2 class="section-title">${t("ac_hard")}<span class="faint">${t("ac_hard_sub", { n: Math.round((1 - ev.oracle_top1) * ev.n) })}</span></h2>
  <div class="grid g-side">
    <div class="card flush"><div class="table-wrap scroll-y"><table><thead><tr><th>${t("true_class")}</th>${K.map((k) => `<th>${esc(name(k))}</th>`).join("")}<th></th></tr></thead><tbody>
      ${ev.hard_examples.map((h, i) => `<tr><td><b>${esc(h.true)}</b></td>${K.map((k) => `<td class="small">${esc(h.predictions[k][0])} <span class="faint">${pct(h.predictions[k][1], 0)}</span></td>`).join("")}
        <td>${ev.has_videos ? `<button class="btn sm" data-act="hard-play" data-i="${i}">▶</button>` : ""}</td></tr>`).join("")}</tbody></table></div></div>
    <div class="card" id="hard-player"><div class="empty">${ev.has_videos ? t("ac_hard_pick") : t("ac_no_videos")}</div></div>
  </div>`;
};

function classTable() {
  const ev = S.evaluation;
  const K = [...ev.keys, "ensemble"];
  const q = S.classQuery.toLowerCase();
  const rows = ev.per_class.filter((r) => r.class.includes(q));
  const { key, dir } = S.classSort;
  rows.sort((a, b) => (key === "class" ? dir * a.class.localeCompare(b.class) : dir * (a[key] - b[key]) || a.class.localeCompare(b.class)));
  return `<table><thead><tr><th class="sortable" data-act="class-sort" data-key="class">${t("class")}</th><th class="num">n</th>${K.map((k) => `<th class="num sortable" data-act="class-sort" data-key="${k}">${esc(k === "ensemble" ? t("ensemble_short") : name(k).split(/[ -]/)[0])}${key === k ? (dir > 0 ? " ↑" : " ↓") : ""}</th>`).join("")}</tr></thead><tbody>
    ${rows.map((r) => `<tr><td>${esc(r.class)}</td><td class="num faint">${r.n}</td>${K.map((k) => `<td class="num" style="color:${r[k] >= 0.999 ? "var(--good)" : r[k] < 0.34 ? "var(--bad)" : "inherit"}">${pct(r[k], 0)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}

async function playHard(i) {
  const h = S.evaluation.hard_examples[i];
  const box = $("#hard-player");
  box.innerHTML = `<div class="player" style="margin-bottom:12px"><video src="/api/kinetics/video?path=${encodeURIComponent(h.path)}" controls autoplay muted loop playsinline></video></div>
    <div class="row between"><div><h4>${t("true_class")}</h4><div style="font-size:18px;font-weight:700">${esc(h.true)}</div></div>
    <button class="btn" data-act="hard-analyze" data-i="${i}">${t("open_in_analyze")} →</button></div>
    <div class="stack small" style="margin-top:10px;gap:4px">${Object.entries(h.predictions).map(([k, [l, p]]) => `<div class="row between">${tag(k)}<span>${esc(l)} <b>${pct(p, 0)}</b></span></div>`).join("")}</div>
    <div class="tiny faint" style="margin-top:10px">${t("hard_note")}</div>`;
}

/* ================================================================ LIVE */

RENDER.live = async (el) => {
  if (!S.models.length) await loadModels();
  let cams = { cameras: [], files: [] };
  try { cams = await api("/api/live/cameras"); } catch (_) {}
  S.videos = cams.files;
  const lv = S.live;
  if (!lv.models) lv.models = S.models.map((m) => m.key);
  if (!lv.source) lv.source = cams.cameras.length ? cams.cameras[0] : (cams.files.find((f) => f.name === "archery.mp4") || cams.files[0])?.id;
  if (!lv.catalog) { try { lv.catalog = await api("/api/live/classes"); } catch (_) { lv.catalog = { demo: [], all: {} }; } }
  if (!lv.targets) lv.targets = [...lv.catalog.demo];
  el.innerHTML = `
  <div class="page-head"><div><h1>${t("lv_title")}</h1><p>${t("lv_sub")}</p></div></div>
  ${cams.cameras.length ? "" : `<div class="note warn" style="margin-bottom:16px">${t("lv_nocam")}</div>`}
  <div class="card" style="padding:14px 16px;margin-bottom:16px"><div class="row between">
    <div class="row"><select id="live-src">
      ${cams.cameras.map((c) => `<option value="${c}" ${lv.source === c ? "selected" : ""}>📷 ${t("camera")} ${c}</option>`).join("")}
      ${cams.files.map((f) => `<option value="${f.id}" ${lv.source === f.id ? "selected" : ""}>🎞 ${esc(f.name)}</option>`).join("")}</select>
      <label class="small muted">${t("lv_window")} <input type="range" min="1" max="6" step="0.5" value="${lv.max_window}" id="live-win" data-act="live-param"> <b id="live-win-v">${lv.max_window} s</b></label>
      <label class="small muted">${t("lv_smooth")} <input type="range" min="0.1" max="1" step="0.05" value="${lv.smoothing}" id="live-sm" data-act="live-param"> <b id="live-sm-v">${lv.smoothing}</b></label>
    </div>
    <div class="row"><button class="btn primary" data-act="live-start" id="live-start">${t("lv_start")}</button><button class="btn danger" data-act="live-stop">${t("lv_stop")}</button></div></div>
    <div style="margin-top:10px">${modelChips(S.models.map((m) => m.key), lv.models, "live-model")}</div>
    <div class="hr"></div>
    <div class="row between"><div class="seg">
      <button class="${lv.focus ? "on" : ""}" data-act="live-focus" data-on="1">${t("lv_focus_on", { n: lv.targets.length })}</button>
      <button class="${lv.focus ? "" : "on"}" data-act="live-focus" data-on="0">${t("lv_focus_off")}</button></div>
      <span class="small muted" style="max-width:640px">${t(lv.focus ? "lv_focus_d" : "lv_focus_off_d")}</span></div>
    <div id="live-targets" style="margin-top:10px;${lv.focus ? "" : "display:none"}">${liveTargetsHtml()}</div></div>
  <div class="grid g-side">
    <div class="stack"><div class="player" id="live-player"><div class="placeholder">${t("lv_idle")}</div><div class="overlay" id="live-overlay"></div></div>
      <div class="card"><div class="card-head"><div><h3>${t("lv_history")}</h3><p>${t("lv_history_sub")}</p></div></div><div id="live-hist"></div></div></div>
    <div class="stack"><div class="card"><div class="row between"><h3>${t("lv_now")}</h3><span class="small muted" id="live-stat"></span></div><div id="live-results" class="stack" style="margin-top:12px;gap:14px"><div class="empty">${t("lv_idle")}</div></div></div>
      <div class="card"><h3 style="margin-bottom:8px">${t("lv_log")}</h3><div id="live-log" class="small scroll-y" style="max-height:220px"></div></div>
      <div class="note small">${t("lv_tips")}</div>
      <div class="note small">${t("lv_how")}</div></div>
  </div>`;
  const st = await api("/api/live/state").catch(() => null);
  if (st?.running) attachLive();
};

async function liveStart() {
  const lv = S.live;
  lv.source = $("#live-src").value;
  if (!lv.models.length) return toast(t("pick_model"), true);
  $("#live-start").disabled = true;
  try {
    if (lv.focus && !lv.targets.length) { toast(t("lv_pick_class"), true); $("#live-start").disabled = false; return; }
    const st = await api("/api/live/start", { source: lv.source, models: lv.models, max_window: +lv.max_window, smoothing: +lv.smoothing, target_classes: lv.focus ? lv.targets : null });
    if (st.skipped?.length) toast(t("lv_skipped", { m: st.skipped.map(name).join(", ") }));
    lv.history = {}; lv.log = []; lv.t0 = performance.now();
    attachLive();
  } catch (e) { toast(e.message, true); }
  if ($("#live-start")) $("#live-start").disabled = false;
}

function attachLive() {
  $("#live-player").innerHTML = `<img id="live-img" src="/api/live/stream?ts=${Date.now()}"><div class="overlay" id="live-overlay"></div>`;
  stopLivePolling();
  S.live.t0 = S.live.t0 || performance.now();
  S.live.timer = setInterval(pollLive, 250);
}

function liveTargetsHtml() {
  const lv = S.live, all = lv.catalog?.all || {};
  const pool = [...new Set([...lv.catalog.demo, ...lv.targets])];
  const who = (c) => (all[c] || []);
  return `<div class="row" style="gap:6px">${pool.map((c) => {
      const ks = who(c), on = lv.targets.includes(c);
      const only = ks.length && ks.every((k) => k === "timesformer-k600") ? ` <span class="badge accent" style="padding:0 6px">${t("lv_k600_only")}</span>` : "";
      return `<label class="chk" data-tip="${esc(ks.map(name).join(", ") || "–")}"><input type="checkbox" data-act="live-target" data-c="${esc(c)}" ${on ? "checked" : ""}>${esc(c)}${only}</label>`;
    }).join("")}
    <input type="text" list="live-class-list" id="live-add" placeholder="${t("lv_add_ph")}" style="width:210px" data-act="live-add">
    <datalist id="live-class-list">${Object.keys(all).map((c) => `<option value="${esc(c)}">`).join("")}</datalist></div>`;
}

function stopLivePolling() { clearInterval(S.live.timer); S.live.timer = null; }

async function liveStop() {
  stopLivePolling();
  try { await api("/api/live/stop", {}); } catch (_) {}
  if ($("#live-player")) $("#live-player").innerHTML = `<div class="placeholder">${t("lv_stopped")}</div>`;
}

async function pollLive() {
  let st;
  try { st = await api("/api/live/state"); } catch (_) { return; }
  if (!$("#live-results")) return stopLivePolling();
  if (!st.running) { stopLivePolling(); return; }
  if (st.error) toast(st.error, true);
  const lv = S.live, now = (performance.now() - lv.t0) / 1000;
  $("#live-stat").textContent = `${fmt(st.fps, 0)} fps · ${fmt(st.uptime, 0)} s`;
  $("#live-overlay").innerHTML = (st.target_classes?.length ? `<span class="chip" style="background:rgba(47,111,237,.85)">${t("lv_focus_badge", { n: st.target_classes.length })}</span>` : "") + st.results.map((r) => r.labels.length ? `<span class="chip ${r.probs[0] < 0.3 ? "dim" : ""}"><span class="swatch" style="background:${color(r.key)}"></span>${esc(name(r.key))}: <b>${esc(r.labels[0])}</b><span class="p">${pct(r.probs[0], 0)}</span></span>` : `<span class="chip dim">${esc(name(r.key))}: ${t("collecting")}</span>`).join("");
  $("#live-results").innerHTML = st.results.map((r) => `<div><div class="row between" style="margin-bottom:6px">${tag(r.key)}<span class="tiny faint">${r.labels.length ? `${fmt(r.latency_ms, 0)} ms · ${fmt(r.updates_per_s, 1)} ${t("updates_s")}` : t("collecting")}</span></div>
    ${r.labels.length ? Charts.hbars(r.labels.slice(0, 3).map((l, i) => ({ name: l, value: r.probs[i], display: pct(r.probs[i], 0), color: color(r.key), dim: i > 0 })), { max: 1 }) : ""}</div>`).join("");
  st.results.forEach((r) => {
    if (!r.labels.length) return;
    const h = (lv.history[r.key] = lv.history[r.key] || []);
    h.push([now, r.probs[0], r.labels[0]]);
    while (h.length && h[0][0] < now - 60) h.shift();
    const prev = lv["last_" + r.key];
    if (prev !== r.labels[0]) { lv["last_" + r.key] = r.labels[0]; lv.log.unshift([now, r.key, r.labels[0], r.probs[0]]); lv.log = lv.log.slice(0, 80); }
  });
  $("#live-hist").innerHTML = Charts.lines(Object.entries(lv.history).map(([k, pts]) => ({ color: color(k), points: pts })), { tMin: Math.max(0, now - 60), tMax: Math.max(now, 10) })
    + `<div class="legend" style="margin-top:6px">${Object.keys(lv.history).map((k) => `<span><span class="swatch" style="background:${color(k)}"></span>${esc(name(k))}</span>`).join("")}</div>`;
  $("#live-log").innerHTML = lv.log.map(([tt, k, l, p]) => `<div class="row" style="gap:8px;padding:3px 0;border-bottom:1px solid var(--border)"><span class="mono faint">${tt.toFixed(1)}s</span><span class="swatch" style="background:${color(k)}"></span><span>${esc(name(k))}</span><b>${esc(l)}</b><span class="faint">${pct(p, 0)}</span></div>`).join("");
}

/* ================================================================ ARCHITECTURES */

RENDER.architectures = async (el) => {
  if (!S.models.length) await loadModels();
  const comp = S.models;
  el.innerHTML = `
  <div class="page-head"><div><h1>${t("ar_title")}</h1><p>${t("ar_sub")}</p></div></div>
  <div class="card flush"><div class="table-wrap"><table>
    <thead><tr><th>${t("model")}</th><th>${t("family")}</th><th>${t("paper")}</th><th class="num">${t("params")}</th><th>${t("input")}</th><th class="num">${t("span")}</th><th>${t("norm")}</th><th class="num">${t("published")} top-1</th></tr></thead>
    <tbody>${comp.map((m) => `<tr><td><div class="cell-model"><span class="swatch" style="background:${m.color}"></span>${esc(m.name)}</div></td><td>${esc(L(CONTENT.arch[m.key]?.family) || m.family)}</td><td class="small">${esc(CONTENT.arch[m.key]?.paper || "")}</td><td class="num">${fmt(m.params_m ?? REF_BENCH[m.key]?.params_m, 1)} M</td><td class="mono small">${m.num_frames}×${m.crop}², s=${m.sampling_rate}</td><td class="num">${fmt(m.span_s, 1)} s</td><td class="small">${m.mean[0] === 0.45 ? "Kinetics" : "ImageNet"}</td><td class="num">${m.k400_top1 != null ? pct(m.k400_top1 / 100) : `<span class="faint">K600</span>`}</td></tr>`).join("")}</tbody></table></div></div>
  <div class="grid g2" style="margin-top:16px">${comp.map((m) => {
    const a = CONTENT.arch[m.key] || {};
    return `<div class="card arch" style="border-left-color:${m.color}">
      <div class="row between"><h2>${esc(m.name)}</h2><span class="badge">${esc(a.paper || "")}</span></div>
      <p class="muted small" style="margin-top:6px">${L(a.idea) || ""}</p>
      ${a.flow ? `<div class="pipeline" style="margin-top:10px">${L(a.flow).map((s, i) => `${i ? '<div class="arrow">→</div>' : ""}<div class="step" style="min-width:100px"><span>${s}</span></div>`).join("")}</div>` : ""}
      <dl><dt>${t("checkpoint")}</dt><dd class="mono small">${esc(m.checkpoint)}</dd>
        <dt>${t("tensor")}</dt><dd class="mono small">${esc(m.input_shape)}</dd>
        <dt>${t("sampling_rule")}</dt><dd>${t("sampling_desc", { n: m.num_frames, s: m.sampling_rate, f: m.span_frames, sec: fmt(m.span_s, 1) })}</dd>
        <dt>${t("preprocessing")}</dt><dd>${t("prep_desc", { s: m.short_side, c: m.crop })} · mean ${m.mean.join("/")}</dd>
        <dt>${t("accuracy_src")}</dt><dd class="small">${esc(m.accuracy_source)}</dd></dl>
      <div class="procon"><div><h4 style="color:var(--good)">${t("pros")}</h4><ul>${(L(a.pros) || []).map((x) => `<li>${x}</li>`).join("")}</ul></div>
        <div><h4 style="color:var(--bad)">${t("cons")}</h4><ul>${(L(a.cons) || []).map((x) => `<li>${x}</li>`).join("")}</ul></div></div>
    </div>`;
  }).join("")}</div>
  <div class="card" style="margin-top:16px"><h3 style="margin-bottom:8px">${t("ar_kinetics")}</h3><p class="small muted">${L(CONTENT.kinetics)}</p></div>`;
};

/* ================================================================ CLASSES */

RENDER.classes = async (el) => {
  if (!S.classes) { el.innerHTML = spin(); S.classes = (await api("/api/classes")).classes; }
  const q = (S.classQ || "").toLowerCase();
  const list = S.classes.filter((c) => c.name.includes(q));
  const withEval = S.classes.filter((c) => c.eval).length;
  el.innerHTML = `
  <div class="page-head"><div><h1>${t("cl_title")}</h1><p>${t("cl_sub", { n: withEval })}</p></div>
    <input type="search" id="cls-q" placeholder="${t("search_classes")}" value="${esc(S.classQ || "")}" data-act="cls-search" style="width:260px"></div>
  <div class="card"><div class="row between" style="margin-bottom:12px"><span class="small muted">${t("cl_count", { n: list.length })}</span>
    <span class="legend"><span><span class="swatch" style="background:var(--good)"></span>${t("cl_good")}</span><span><span class="swatch" style="background:var(--warn)"></span>${t("cl_mid")}</span><span><span class="swatch" style="background:var(--bad)"></span>${t("cl_bad")}</span><span><span class="swatch" style="background:var(--surface-2);border:1px solid var(--border)"></span>${t("cl_none")}</span></span></div>
    <div class="pill-list">${list.map((c) => {
      const e = c.eval;
      const v = e ? e.ensemble : null;
      const col = v == null ? "" : v >= 0.8 ? "var(--good)" : v >= 0.5 ? "var(--warn)" : "var(--bad)";
      return `<span style="${col ? `box-shadow:inset 3px 0 0 ${col}` : ""}" data-tip="${e ? `${esc(c.name)} · n=${e.n}<br>${COMPARABLE.map((k) => `${esc(name(k))}: ${pct(e[k], 0)}`).join("<br>")}<br>${t("ensemble")}: ${pct(e.ensemble, 0)}` : esc(c.name)}">${esc(c.name)}</span>`;
    }).join("")}</div></div>
  <div class="note small" style="margin-top:16px">${t("cl_note")}</div>`;
  const inp = $("#cls-q");
  inp.focus(); inp.setSelectionRange(inp.value.length, inp.value.length);
};

/* ================================================================ FAQ */

RENDER.faq = async (el) => {
  if (!S.models.length) await loadModels();
  if (!S.evaluation) { try { S.evaluation = await api("/api/evaluation"); } catch (_) {} }
  const d = faqData();
  const cats = [...new Set(CONTENT.faq.map((f) => f.cat))];
  el.innerHTML = `
  <div class="page-head"><div><h1>${t("fq_title")}</h1><p>${t("fq_sub")}</p></div>
    <div class="row"><button class="btn sm" data-act="faq-all">${t("expand_all")}</button></div></div>
  <div class="faq">${cats.map((c) => `<h2 class="section-title">${t("cat_" + c)}</h2>${CONTENT.faq.filter((f) => f.cat === c).map((f) => `
    <details><summary>${L(f.q)}${f.page ? `<a class="tag badge accent" href="#${f.page}" onclick="event.stopPropagation()">${t("nav_" + f.page)} →</a>` : ""}</summary><div class="a">${f.a[S.lang] ? f.a[S.lang](d) : f.a.en(d)}</div></details>`).join("")}`).join("")}</div>`;
};

function faqData() {
  const ev = S.evaluation?.available ? S.evaluation : null;
  const m = ev?.models;
  const d = { ev, n: ev?.n ?? 1000, name, pct, fmt };
  if (m) {
    d.top1 = Object.fromEntries(Object.entries(m).map(([k, v]) => [k, pct(v.top1)]));
    d.ci = Object.fromEntries(Object.entries(m).map(([k, v]) => [k, `${pct(v.top1_ci[0])}–${pct(v.top1_ci[1])}`]));
    d.ece = Object.fromEntries(Object.entries(m).map(([k, v]) => [k, pct(v.calibration.ece)]));
    d.conf = Object.fromEntries(Object.entries(m).map(([k, v]) => [k, pct(v.calibration.mean_confidence)]));
    d.oracle = pct(ev.oracle_top1); d.allright = pct(ev.all_right);
    const s = ev.significance["videomae|timesformer"];
    d.p_vt = s ? s.p.toFixed(2) : "–";
    const s2 = ev.significance["slowfast|i3d"];
    d.p_si = s2 ? (s2.p < 0.001 ? "< 0.001" : s2.p.toFixed(3)) : "–";
    const half = Math.max(...COMPARABLE.map((k) => (m[k].top1_ci[1] - m[k].top1_ci[0]) / 2));
    d.margin = fmt(half * 100, 1);
  } else {
    d.top1 = { slowfast: "69.0%", videomae: "77.0%", timesformer: "77.5%", i3d: "64.3%", ensemble: "–" };
    d.ci = {}; d.ece = {}; d.conf = {}; d.oracle = "–"; d.allright = "–"; d.p_vt = "–"; d.p_si = "–"; d.margin = "3";
  }
  d.b = Object.fromEntries(COMPARABLE.map((k) => [k, benchFor(k)]));
  return d;
}

/* ================================================================ SYSTEM */

RENDER.system = async (el) => {
  if (!S.system) { el.innerHTML = spin(); S.system = await api("/api/system"); }
  const s = S.system;
  el.innerHTML = `
  <div class="page-head"><div><h1>${t("sy_title")}</h1><p>${t("sy_sub")}</p></div></div>
  <div class="grid g2">
    <div class="card"><h3 style="margin-bottom:12px">${t("hardware")}</h3><div class="kv">
      <div>GPU</div><div>${esc(s.gpu || "–")}${s.gpu_memory_gb ? ` · ${fmt(s.gpu_memory_gb, 1)} GB` : ""}</div>
      <div>${t("compute_cap")}</div><div>${esc(s.gpu_capability || "–")}</div>
      <div>${t("driver")}</div><div>${esc(s.driver || "–")}</div>
      <div>CPU</div><div>${esc(s.cpu)} · ${s.cpu_cores}C/${s.cpu_threads}T</div>
      <div>RAM</div><div>${fmt(s.ram_gb, 1)} GB</div>
      <div>OS</div><div>${esc(s.os)}</div></div></div>
    <div class="card"><h3 style="margin-bottom:12px">${t("software")}</h3><div class="kv">
      <div>Python</div><div>${esc(s.python)}</div>
      ${Object.entries(s.packages).map(([k, v]) => `<div>${esc(k === "cv2" ? "opencv" : k)}</div><div class="mono">${esc(v || "–")}</div>`).join("")}
      <div>CUDA / cuDNN</div><div class="mono">${esc(s.cuda || "–")} / ${esc(s.cudnn || "–")}</div>
      <div>git commit</div><div class="mono">${esc(s.commit || "–")}</div></div></div>
  </div>
  <div class="grid g2" style="margin-top:16px">
    <div class="card"><h3 style="margin-bottom:10px">${t("repro")}</h3><pre>source env.sh
python app.py                      # ${t("this_dashboard")}
python demo.py --video assets/archery.mp4
python webcam.py --source assets/archery.mp4
python tools/k400_val_subset.py    # 1.5 GB → data/
python evaluate.py data/eval       # ~14 min, RTX 4060
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests</pre></div>
    <div class="card"><h3 style="margin-bottom:10px">${t("structure")}</h3><div class="kv small">${CONTENT.files.map(([f, d]) => `<div class="mono">${f}</div><div>${L(d)}</div>`).join("")}</div></div>
  </div>
  <div class="card" style="margin-top:16px"><h3 style="margin-bottom:10px">${t("limits")}</h3><ul class="small muted" style="margin:0;padding-left:18px">${L(CONTENT.limits).map((x) => `<li style="margin:5px 0">${x}</li>`).join("")}</ul></div>
  <div class="card" style="margin-top:16px"><h3 style="margin-bottom:10px">${t("sources")}</h3><ul class="small" style="margin:0;padding-left:18px">${CONTENT.sources.map((x) => `<li style="margin:5px 0">${x}</li>`).join("")}</ul></div>`;
};

/* ================================================================ events */

const ACT = {
  "toggle-model": (e) => { const k = e.dataset.key; S.selected = e.checked ? [...S.selected, k] : S.selected.filter((x) => x !== k); },
  "live-model": (e) => { const k = e.dataset.key; S.live.models = e.checked ? [...S.live.models, k] : S.live.models.filter((x) => x !== k); },
  "pick-video": (e) => { S.vid = e.dataset.id; route(); },
  "pick-video-select": (e) => { S.vid = e.value; S.ipTime = null; route(); },
  "ip-time": () => runImageProc(),
  analyze: runAnalyze,
  occlusion: runOcclusion,
  temporal: runTemporal,
  benchmark: runBenchmark,
  "bench-mode": (e) => { S.benchMode = e.dataset.mode; route(); },
  "thumb-model": (e) => showThumbs(e.dataset.key),
  url: async () => {
    const u = $("#url-in").value.trim();
    if (!u) return;
    toast(t("downloading"));
    try { const v = await api("/api/videos/url", { url: u }); S.vid = v.id; route(); } catch (e) { toast(e.message, true); }
  },
  export: () => {
    const r = S.results[S.vid];
    const blob = new Blob([JSON.stringify({ result: r && { ...r, thumbs: undefined, sampling: Object.fromEntries(Object.entries(r.sampling).map(([k, v]) => [k, { ...v, model_view: undefined }])) }, timeline: S.timeline[S.vid], temporal: S.temporal[S.vid] }, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = (curVideo()?.name || "video") + "_analysis.json"; a.click();
  },
  "class-sort": (e) => { const k = e.dataset.key; S.classSort = { key: k, dir: S.classSort.key === k ? -S.classSort.dir : k === "class" ? 1 : -1 }; $("#class-table").innerHTML = classTable(); },
  "hard-play": (e) => playHard(+e.dataset.i),
  "hard-analyze": async (e) => {
    const h = S.evaluation.hard_examples[+e.dataset.i];
    try { const v = await api("/api/kinetics/register?path=" + encodeURIComponent(h.path), {}); S.vid = v.id; await ensureVideos(); S.videos.push(v); location.hash = "analyze"; setTimeout(() => { S.vid = v.id; route(); }, 0); } catch (err) { toast(err.message, true); }
  },
  "live-start": liveStart,
  "ip-model": (e) => { S.ipModel = e.dataset.key; $$('[data-act="ip-model"]').forEach((b) => b.classList.toggle("on", b === e)); runImageProc(); },
  "ip-run": () => runImageProc(),
  "live-focus": (e) => { S.live.focus = e.dataset.on === "1"; route(); },
  "live-target": (e) => { const c = e.dataset.c; S.live.targets = e.checked ? [...new Set([...S.live.targets, c])] : S.live.targets.filter((x) => x !== c); updateFocusCount(); },
  "live-stop": liveStop,
  present: () => togglePresent(),
  "faq-all": () => { const all = $$(".faq details"); const open = all.some((d) => !d.open); all.forEach((d) => (d.open = open)); },
};

document.addEventListener("click", (ev) => {
  const el = ev.target.closest("[data-act]");
  if (!el || el.tagName === "INPUT" || el.tagName === "SELECT") return;
  ACT[el.dataset.act]?.(el, ev);
});
document.addEventListener("change", (ev) => {
  const el = ev.target;
  if (el.dataset.act === "upload" && el.files[0]) return uploadFile(el.files[0]);
  if (el.dataset.act && el.tagName !== "BUTTON" && ACT[el.dataset.act]) ACT[el.dataset.act](el, ev);
});
document.addEventListener("input", (ev) => {
  const el = ev.target;
  if (el.dataset.act === "class-filter") { S.classQuery = el.value; $("#class-table").innerHTML = classTable(); }
  if (el.dataset.act === "cls-search") { S.classQ = el.value; RENDER.classes($("#content")); }
  if (el.dataset.act === "live-add") {
    const c = el.value.trim().toLowerCase();
    if (S.live.catalog?.all[c] && !S.live.targets.includes(c)) {
      S.live.targets.push(c);
      $("#live-targets").innerHTML = liveTargetsHtml();
      updateFocusCount();
      $("#live-add")?.focus();
    }
  }
  if (el.dataset.act === "ip-time") { S.ipTime = +el.value; $("#ip-time-v").textContent = fmt(S.ipTime, 1) + " s"; }
  if (el.dataset.act === "live-param") {
    S.live.max_window = +$("#live-win").value; S.live.smoothing = +$("#live-sm").value;
    $("#live-win-v").textContent = S.live.max_window + " s"; $("#live-sm-v").textContent = S.live.smoothing;
  }
});

// Tooltips for anything with data-tip.
const tip = $("#tip");
document.addEventListener("mousemove", (ev) => {
  const el = ev.target.closest?.("[data-tip]");
  if (!el || !el.dataset.tip) { tip.style.opacity = 0; return; }
  tip.innerHTML = el.dataset.tip;
  const x = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 10);
  tip.style.left = x + "px"; tip.style.top = ev.clientY + 16 + "px"; tip.style.opacity = 1;
});

window.addEventListener("scroll", () => { tip.style.opacity = 0; }, { passive: true });

function updateFocusCount() {
  const b = $$('[data-act="live-focus"]')[0];
  if (b) b.textContent = t("lv_focus_on", { n: S.live.targets.length });
}

function togglePresent() { document.body.classList.toggle("present"); }
document.addEventListener("keydown", (ev) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(ev.target.tagName)) return;
  if (ev.key === "p" || ev.key === "P") togglePresent();
  if (ev.key === "Escape") document.body.classList.remove("present");
  const order = PAGES.flatMap((p) => p[1]);
  if (/^[1-9]$/.test(ev.key) && order[+ev.key - 1]) location.hash = order[+ev.key - 1];
  if (ev.key === "0" && order[9]) location.hash = order[9];
});

$("#lang-btn").addEventListener("click", () => { S.lang = S.lang === "tr" ? "en" : "tr"; localStorage.setItem("lang", S.lang); document.documentElement.lang = S.lang; route(); pollStatusOnce(); });
$("#theme-btn").addEventListener("click", () => { const th = document.documentElement.dataset.theme === "dark" ? "light" : "dark"; document.documentElement.dataset.theme = th; localStorage.setItem("theme", th); });
$("#present-btn").addEventListener("click", togglePresent);
window.addEventListener("hashchange", route);
async function pollStatusOnce() { try { S.status = await api("/api/status"); } catch (_) {} }

document.documentElement.lang = S.lang;
pollStatus();
route();
