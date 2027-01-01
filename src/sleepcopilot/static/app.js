"use strict";

const token = new URLSearchParams(location.search).get("t") || "";
const $ = (id) => document.getElementById(id);
const ORDER = ["W", "R", "N1", "N2", "N3"]; // hypnogram rows, top to bottom
const KEYS = { w: "W", 1: "N1", 2: "N2", 3: "N3", r: "R" };
const RANGE = { eeg: 75, eog: 150, emg: 50 }; // µV from a lane's centre to its edge at gain 1
const GUTTER = 104;

let S = null; // state from the server
let cur = 0;
let gain = 1;
let win = null; // traces and probabilities of the current epoch
const cache = new Map();

const color = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

async function api(path, body) {
  const init = body === undefined
    ? { headers: { "X-Token": token } }
    : { method: "POST", headers: { "Content-Type": "application/json", "X-Token": token }, body: JSON.stringify(body) };
  const res = await fetch(path, init);
  const json = await res.json();
  if (!res.ok) throw new Error(json.error || res.statusText);
  return json;
}

function decode(s, Type) {
  const bytes = Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
  return new Type(bytes.buffer);
}

function load(state) {
  const n = state.epochs;
  const votes = decode(state.votes, Int8Array);
  S = {
    ...state,
    cons: decode(state.consensus, Int8Array),
    conf: decode(state.confidence, Float32Array),
    votesBy: state.scorers.map((_, i) => votes.subarray(i * n, (i + 1) * n)),
    flagged: state.flag.flatMap((f, e) => (f ? [e] : [])),
  };
}

const stageOf = (i) => (i >= 0 ? S.stages[i] : null);
const final = (e) => S.decisions[e] || stageOf(S.cons[e]);
const open = () => S.flagged.filter((e) => !(e in S.decisions));

function nextOpen(from) {
  const list = open();
  return list.find((e) => e > from) ?? list[0] ?? from;
}
function stepFlag(dir) {
  const f = S.flagged;
  if (!f.length) return cur;
  return dir > 0 ? f.find((e) => e > cur) ?? f[0] : [...f].reverse().find((e) => e < cur) ?? f[f.length - 1];
}

function fail(err) {
  $("error").textContent = err.message || String(err);
  $("error").hidden = false;
}

async function fetchEpoch(e) {
  if (!cache.has(e)) {
    cache.set(e, api(`/api/epoch?epoch=${e}`).then((w) => ({ ...w, data: decode(w.data, Float32Array) })));
  }
  return cache.get(e);
}

async function go(e) {
  cur = Math.max(0, Math.min(S.epochs - 1, e));
  renderPanel();
  drawNight();
  try {
    const w = await fetchEpoch(cur);
    if (w.last < cur || w.first > cur) return;
    win = { ...w, epoch: cur };
    drawTraces();
    renderOpinions();
    fetchEpoch(nextOpen(cur)).catch(() => {}); // the likely next stop
  } catch (err) {
    fail(err);
  }
}

async function decide(stage, advance = true) {
  $("error").hidden = true;
  try {
    load(await api("/api/decide", { epochs: [cur], stage }));
    renderHeader();
    if (advance && stage && open().length) return go(nextOpen(cur));
    renderPanel();
    renderOpinions();
    drawNight();
  } catch (err) {
    fail(err);
  }
}

/* ---------- header ---------- */

function renderHeader() {
  const hours = (S.epochs * S.epoch_s) / 3600;
  $("file").textContent = S.file;
  $("meta").textContent = `${hours.toFixed(1)} h · ${S.epochs} epochs · ${S.scorers.join(", ")}`;
  const done = S.flagged.length - open().length;
  $("progress").innerHTML = S.flagged.length
    ? `<b>${done}</b> of ${plural(S.flagged.length, "flagged epoch")} reviewed${S.signed ? " · signed" : ""}`
    : "No epochs flagged";
  document.title = `${S.file} · sleep-copilot`;
}

/* ---------- whole-night overview ---------- */

const night = $("night");
const ROW = 11;
const GAP = 3;
const HYP = 64;

function nightLayout() {
  const rows = S.scorers.length;
  const top = 6;
  const hyp = top + rows * (ROW + GAP) + 8;
  const review = hyp + HYP + 8;
  return { top, hyp, review, axis: review + ROW + 6, height: review + ROW + 22 };
}

function sizeCanvas(canvas, height) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = height ?? canvas.clientHeight;
  if (height) canvas.style.height = `${height}px`;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawNight() {
  if (!S) return;
  const L = nightLayout();
  const { ctx, w } = sizeCanvas(night, L.height);
  const n = S.epochs;
  const x = (e) => GUTTER + (e * (w - GUTTER)) / n;
  const bw = Math.max((w - GUTTER) / n, 1);
  const ink2 = color("--ink-2");
  const stageColor = Object.fromEntries(S.stages.map((s) => [s, color(`--${s}`)]));
  ctx.font = `11px ${color("--font")}`;
  ctx.textBaseline = "middle";
  ctx.fillStyle = color("--surface");
  ctx.fillRect(GUTTER, 0, w - GUTTER, L.height);

  const label = (text, y) => {
    ctx.fillStyle = ink2;
    ctx.textAlign = "right";
    ctx.fillText(text.length > 14 ? `${text.slice(0, 13)}…` : text, GUTTER - 10, y);
  };

  S.scorers.forEach((name, i) => {
    const y = L.top + i * (ROW + GAP);
    label(name, y + ROW / 2);
    const v = S.votesBy[i];
    for (let e = 0; e < n; e++) {
      if (v[e] < 0) continue;
      ctx.fillStyle = stageColor[S.stages[v[e]]];
      ctx.fillRect(x(e), y, bw + 0.5, ROW);
    }
  });

  const rowH = HYP / ORDER.length;
  ORDER.forEach((s, r) => {
    const y = L.hyp + r * rowH + rowH / 2;
    ctx.fillStyle = ink2;
    ctx.textAlign = "right";
    ctx.fillText(s, GUTTER - 10, y);
    ctx.fillStyle = color("--track");
    ctx.fillRect(GUTTER, y, w - GUTTER, 1);
  });
  ctx.strokeStyle = color("--ink");
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  let prev = null;
  for (let e = 0; e < n; e++) {
    const s = final(e);
    if (!s) { prev = null; continue; }
    const y = L.hyp + ORDER.indexOf(s) * rowH + rowH / 2;
    if (prev === null) ctx.moveTo(x(e), y); else ctx.lineTo(x(e), y);
    ctx.lineTo(x(e + 1), y);
    prev = y;
  }
  ctx.stroke();

  label("Flagged", L.review + ROW / 2);
  for (const e of S.flagged) {
    const reviewed = e in S.decisions;
    ctx.fillStyle = reviewed ? color("--track") : color("--open");
    ctx.fillRect(x(e), L.review, bw + 0.5, ROW);
  }

  ctx.fillStyle = ink2;
  ctx.textAlign = "center";
  const perHour = 3600 / S.epoch_s;
  const step = Math.ceil(n / perHour / Math.max(1, (w - GUTTER) / 90)) * perHour;
  for (let e = 0; e < n; e += step) ctx.fillText(S.clock[e].slice(0, 5), Math.max(x(e), GUTTER + 16), L.axis + 6);

  ctx.fillStyle = color("--focus");
  ctx.globalAlpha = 0.16;
  ctx.fillRect(x(cur) - 2, 0, bw + 4, L.review + ROW);
  ctx.globalAlpha = 1;
  ctx.fillRect(x(cur) + bw / 2 - 0.75, 0, 1.5, L.review + ROW);
}

function epochAt(clientX) {
  const r = night.getBoundingClientRect();
  return Math.floor(((clientX - r.left - GUTTER) / (r.width - GUTTER)) * S.epochs);
}

night.addEventListener("pointerdown", (ev) => {
  night.setPointerCapture(ev.pointerId);
  go(epochAt(ev.clientX));
});
night.addEventListener("pointermove", (ev) => {
  const e = epochAt(ev.clientX);
  if (e < 0 || e >= S.epochs) return (night.title = "");
  night.title = `Epoch ${e + 1} · ${S.clock[e]} · ${final(e) || "unscored"}${S.flag[e] ? " · flagged" : ""}`;
  if (night.hasPointerCapture(ev.pointerId)) go(e);
});

/* ---------- traces ---------- */

const traces = $("traces");

function drawTraces() {
  const { ctx, w, h } = sizeCanvas(traces);
  ctx.clearRect(0, 0, w, h);
  if (!win) return;
  const per = Math.round(S.epoch_s * win.sfreq);
  const shown = $("context").checked ? [win.first, win.last] : [win.epoch, win.epoch];
  const epochs = shown[1] - shown[0] + 1;
  const total = (win.last - win.first + 1) * per;
  const start = (shown[0] - win.first) * per;
  const len = epochs * per;
  const plotW = w - GUTTER - 12;
  const X = (i) => GUTTER + (i / len) * plotW;
  const chans = S.channels;
  const lane = (h - 28) / chans.length;
  const ink2 = color("--ink-2");
  ctx.font = `12px ${color("--font")}`;

  // grid: seconds, with stronger lines every 5 s and at epoch edges
  for (let s = 0; s <= epochs * S.epoch_s; s++) {
    const gx = Math.round(X(s * win.sfreq)) + 0.5;
    ctx.fillStyle = color(s % S.epoch_s === 0 ? "--ink-3" : "--track");
    ctx.globalAlpha = s % S.epoch_s === 0 ? 0.6 : s % 5 === 0 ? 1 : 0.45;
    ctx.fillRect(gx, 0, 1, h - 22);
  }
  ctx.globalAlpha = 1;

  ctx.strokeStyle = color("--trace");
  ctx.lineWidth = 1;
  chans.forEach((ch, c) => {
    const mid = lane * c + lane / 2;
    const k = (lane / 2 / (RANGE[ch.kind] / gain));
    const row = win.data.subarray(c * total + start, c * total + start + len);
    ctx.save();
    ctx.beginPath();
    ctx.rect(GUTTER, lane * c, plotW, lane);
    ctx.clip();
    ctx.beginPath();
    const perPx = len / plotW;
    if (perPx > 2) {
      for (let px = 0; px < plotW; px++) {
        const a = Math.floor(px * perPx);
        const b = Math.min(len, Math.floor((px + 1) * perPx) + 1);
        let lo = Infinity;
        let hi = -Infinity;
        for (let i = a; i < b; i++) {
          const v = row[i];
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
        ctx.moveTo(GUTTER + px + 0.5, mid - hi * k);
        ctx.lineTo(GUTTER + px + 0.5, mid - lo * k + 0.5);
      }
    } else {
      for (let i = 0; i < len; i++) (i ? ctx.lineTo : ctx.moveTo).call(ctx, X(i), mid - row[i] * k);
    }
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = color("--ink");
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(ch.name.replace(/^(EEG|EOG|EMG)\s+/i, ""), GUTTER - 12, mid - 7);
    ctx.fillStyle = ink2;
    ctx.fillText(`${ch.kind.toUpperCase()} ±${Math.round(RANGE[ch.kind] / gain)}`, GUTTER - 12, mid + 8);
  });

  // dim the neighbour epochs and label each epoch edge with its clock time
  for (let e = shown[0]; e <= shown[1]; e++) {
    const x0 = X((e - shown[0]) * per);
    const x1 = X((e - shown[0] + 1) * per);
    if (e !== win.epoch) {
      ctx.fillStyle = color("--dim");
      ctx.fillRect(x0, 0, x1 - x0, h - 22);
    }
    ctx.fillStyle = e === win.epoch ? color("--ink") : ink2;
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(`${S.clock[e]}${e === win.epoch ? "" : ` · ${final(e) || "–"}`}`, x0 + 4, h - 6);
  }
}

/* ---------- epoch panel ---------- */

function reasonText(e) {
  const votes = S.votesBy.map((v) => stageOf(v[e])).filter(Boolean);
  const count = {};
  votes.forEach((v) => (count[v] = (count[v] || 0) + 1));
  const split = Object.entries(count).sort((a, b) => b[1] - a[1]).map(([s, c]) => `${c} ${c === 1 ? "says" : "say"} ${s}`);
  const same = split.length === 1;
  const said = same ? `All scorers say ${stageOf(S.cons[e])}` : split.join(", ");
  const pct = `${Math.round(S.conf[e] * 100)}%`;
  const tag = { split: "Disagree", unsure: "Unsure", unscored: "Unscored" }[S.flag[e]] || (same ? "Agreed" : "Clear");
  if (S.flag[e] === "unscored") return [tag, "No scorer gave a stage for this epoch."];
  return [tag, `${said}. Consensus ${pct}${S.flag[e] ? `, below ${Math.round(S.threshold * 100)}%` : ""}.`];
}

function probBar(p) {
  if (p[0] < 0) return `<div class="probs"><i style="flex:1;--c:var(--track)"></i></div>`;
  return `<div class="probs">${S.stages.map((s, i) => (p[i] > 0.005
    ? `<i style="flex:${p[i].toFixed(3)};--c:var(--${s})" title="${s} ${Math.round(p[i] * 100)}%"></i>` : "")).join("")}</div>`;
}

function renderOpinions() {
  const e = cur;
  const ready = win && win.epoch === e;
  const probs = ready ? win.probs : S.scorers.map(() => [-1]);
  const valid = probs.filter((p) => p[0] >= 0);
  const mean = S.stages.map((_, i) => valid.reduce((a, p) => a + p[i], 0) / (valid.length || 1));
  const rows = S.scorers.map((name, i) => `<li class="op"><span class="name">${esc(name)}</span>
    <span class="vote">${stageOf(S.votesBy[i][e]) || "–"}</span>${probBar(probs[i])}</li>`);
  const cons = stageOf(S.cons[e]);
  rows.push(`<li class="op consensus"><span class="name">Consensus · ${Math.round(S.conf[e] * 100)}%</span>
    <span class="vote">${cons || "–"}</span>${probBar(valid.length ? mean : [-1])}</li>`);
  rows.push(`<li class="legend">${S.stages.map((s) => `<span style="--c:var(--${s})">${s}</span>`).join("")}</li>`);
  $("opinions").innerHTML = rows.join("");
}

function renderPanel() {
  const e = cur;
  const [tag, text] = reasonText(e);
  const mine = S.decisions[e];
  const cons = stageOf(S.cons[e]);
  $("epoch-title").textContent = `Epoch ${e + 1}`;
  $("epoch-time").textContent = `${S.clock[e]} · ${e + 1} of ${S.epochs}`;
  $("reason").innerHTML = `<span class="tag">${tag}</span>${esc(text)}`;
  $("stages").innerHTML = S.stages.map((s) => {
    const key = Object.keys(KEYS).find((k) => KEYS[k] === s).toUpperCase();
    return `<button class="stage${s === cons ? " suggested" : ""}" role="radio" aria-checked="${s === mine}"
      data-stage="${s}" style="--c:var(--${s})" tabindex="${s === (mine || cons || "W") ? 0 : -1}"
      aria-keyshortcuts="${key}" title="Key ${key}">${s}</button>`;
  }).join("");
  const accept = $("accept");
  accept.disabled = !cons;
  accept.textContent = mine ? `Scored ${mine} · next open epoch` : cons ? `Accept ${cons} and go on` : "No consensus";
  $("clear").hidden = !mine;
  const left = open().length;
  $("sign").hidden = left > 0 || S.signed || !S.flagged.length;
  $("sign-note").textContent = "All flagged epochs have a reviewer's stage. Sign to mark the hypnogram final.";
  $("reviewer").value ||= S.reviewer;
  renderOpinions();
}

/* ---------- events ---------- */

$("stages").addEventListener("click", (ev) => {
  const b = ev.target.closest(".stage");
  if (b) decide(b.dataset.stage);
});
$("stages").addEventListener("keydown", (ev) => {
  if (ev.key !== "ArrowLeft" && ev.key !== "ArrowRight") return;
  const all = [...$("stages").children];
  const i = all.indexOf(document.activeElement) + (ev.key === "ArrowRight" ? 1 : -1);
  all[(i + all.length) % all.length].focus();
  ev.preventDefault();
  ev.stopPropagation();
});
$("accept").addEventListener("click", () => {
  const mine = S.decisions[cur];
  if (mine) return go(nextOpen(cur));
  decide(stageOf(S.cons[cur]));
});
$("clear").addEventListener("click", () => decide(null, false));
$("next-flag").addEventListener("click", () => go(stepFlag(1)));
$("prev-flag").addEventListener("click", () => go(stepFlag(-1)));
$("context").addEventListener("change", drawTraces);

function setGain(g) {
  gain = Math.min(8, Math.max(0.25, g));
  $("gain").textContent = `Gain ×${gain < 1 ? gain.toFixed(2) : gain}`;
  drawTraces();
}
$("gain-up").addEventListener("click", () => setGain(gain * 2));
$("gain-down").addEventListener("click", () => setGain(gain / 2));

$("sign-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  try {
    load(await api("/api/sign", { reviewer: $("reviewer").value }));
    renderHeader();
    renderPanel();
    await exportFiles();
  } catch (err) {
    fail(err);
  }
});

async function exportFiles() {
  $("error").hidden = true;
  const btn = $("export");
  btn.disabled = true;
  try {
    load(await api("/api/export", {}));
    const f = S.exported;
    const left = open().length;
    $("done-text").textContent = S.signed
      ? `Signed by ${S.reviewer}. Files written:`
      : left ? `Draft written with ${plural(left, "open flagged epoch")}:` : "Draft written. Sign off to make it final:";
    $("files").innerHTML = [
      `<li><a href="/report?t=${encodeURIComponent(token)}" target="_blank" rel="noopener">Open the report</a></li>`,
      ...Object.values(f).map((p) => `<li>${esc(p)}</li>`),
    ].join("");
    $("done").hidden = false;
  } catch (err) {
    fail(err);
  } finally {
    btn.disabled = false;
  }
}
$("export").addEventListener("click", exportFiles);

$("help-open").addEventListener("click", () => $("help").showModal());

document.addEventListener("keydown", (ev) => {
  if (!S || ev.metaKey || ev.ctrlKey || ev.altKey || ev.target.closest("input, dialog")) return;
  const key = ev.key.toLowerCase();
  if (KEYS[key]) decide(KEYS[key]);
  else if (key === "enter" && !ev.target.closest("button")) $("accept").click();
  else if (key === "j") go(stepFlag(1));
  else if (key === "k") go(stepFlag(-1));
  else if (key === "arrowright" && !ev.target.closest(".stages")) go(cur + 1);
  else if (key === "arrowleft" && !ev.target.closest(".stages")) go(cur - 1);
  else if (key === "+" || key === "=") setGain(gain * 2);
  else if (key === "-") setGain(gain / 2);
  else if (key === "backspace") decide(null, false);
  else if (key === "?") $("help").showModal();
  else return;
  ev.preventDefault();
});

new ResizeObserver(() => { drawNight(); drawTraces(); }).observe(document.body);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { drawNight(); drawTraces(); });

api("/api/state")
  .then((state) => {
    load(state);
    renderHeader();
    setGain(1);
    go(open()[0] ?? S.flagged[0] ?? 0);
  })
  .catch(fail);
