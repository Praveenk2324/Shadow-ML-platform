// Bespoke high-craft SVG visualization library — zero external CDN dependencies

const tooltipEl = () => document.getElementById("chartTooltip");

export function showTooltip(evt, html) {
  const el = tooltipEl();
  if (!el) return;
  el.innerHTML = html;
  el.classList.add("visible");
  const pad = 14;
  const x = Math.min(window.innerWidth - 275, evt.clientX + pad);
  const y = Math.min(window.innerHeight - 130, evt.clientY + pad);
  el.style.left = `${Math.max(8, x)}px`;
  el.style.top = `${Math.max(8, y)}px`;
}

export function hideTooltip() {
  const el = tooltipEl();
  if (el) el.classList.remove("visible");
}

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function bindHoverTooltips(container) {
  container.querySelectorAll("[data-tip]").forEach((node) => {
    node.addEventListener("mousemove", (e) => showTooltip(e, node.getAttribute("data-tip")));
    node.addEventListener("mouseleave", hideTooltip);
  });
}

// ─── 1. Live Animated Architecture Signal Flow ───────────────────────────────
export function renderArchitectureFlow(container, overview, onNavigate) {
  const champVer = overview.mlflow?.aliases?.champion?.version ?? "—";
  const challVer = overview.mlflow?.aliases?.challenger?.version ?? "—";
  const prevVer = overview.mlflow?.aliases?.["previous-champion"]?.version ?? "—";
  const pgOnline = !!overview.services?.postgres?.connected;
  const apiOnline = !!overview.services?.fastapi?.online;
  const driftPromoted = overview.mlflow?.latest_retrain?.promoted;

  const totalRows = overview.project?.total_rows || 750000;
  const fmtRows = totalRows >= 1000 ? `${Math.round(totalRows / 1000)}K` : String(totalRows);

  const nodes = [
    { id: "data", x: 24, y: 92, w: 148, h: 78, title: "Criteo_x1 Stream", sub: `${fmtRows} rows • 39 feats`, badge: "DVC TRACKED", color: "#38bdf8", view: "data" },
    { id: "train", x: 218, y: 18, w: 158, h: 70, title: "Training & MLflow", sub: `XGB + PyTorch • ${overview.mlflow?.stats?.total_versions || 0} vers`, badge: "SQLITE REGISTRY", color: "#a78bfa", view: "training" },
    { id: "router", x: 218, y: 146, w: 158, h: 76, title: "FastAPI CTR Router", sub: apiOnline ? "LIVE :8000" : "OFFLINE (Arena ready)", badge: apiOnline ? "ONLINE" : "STANDBY", color: apiOnline ? "#34d399" : "#fbbf24", view: "arena" },
    { id: "champ", x: 430, y: 80, w: 168, h: 70, title: `@champion v${champVer}`, sub: "XGBoost • Sync Path", badge: "SERVING", color: "#22d3ee", view: "arena" },
    { id: "chall", x: 430, y: 192, w: 168, h: 70, title: `@challenger v${challVer}`, sub: "PyTorch MLP • Async", badge: "SHADOW", color: "#a78bfa", view: "arena" },
    { id: "pg", x: 648, y: 136, w: 156, h: 72, title: "PostgreSQL Logs", sub: pgOnline ? `${overview.services.postgres.prediction_logs_count} logged` : "Offline snapshot", badge: pgOnline ? "CONNECTED" : "OFFLINE", color: pgOnline ? "#34d399" : "#64748b", view: "drift" },
    { id: "drift", x: 846, y: 66, w: 154, h: 72, title: "Drift Observatory", sub: `PSI / KS • ${overview.reports_count || 0} reports`, badge: "EVIDENTLY AI", color: "#fbbf24", view: "drift" },
    { id: "retrain", x: 846, y: 192, w: 154, h: 72, title: "Auto-Retrain Gate", sub: driftPromoted ? `v${prevVer} → v${champVer} promoted` : "3-Gate Safety", badge: "SAGEMAKER / LOCAL", color: "#34d399", view: "retraining" },
  ];

  const edges = [
    { d: "M 172 118 C 195 118, 195 53, 218 53", color: "#a78bfa", dash: false },
    { d: "M 172 146 C 195 146, 195 184, 218 184", color: "#38bdf8", dash: false },
    { d: "M 376 168 C 402 168, 402 115, 430 115", color: "#22d3ee", dash: false },
    { d: "M 376 196 C 402 196, 402 227, 430 227", color: "#a78bfa", dash: true },
    { d: "M 598 115 C 622 115, 622 160, 648 160", color: "#22d3ee", dash: false },
    { d: "M 598 227 C 622 227, 622 184, 648 184", color: "#a78bfa", dash: true },
    { d: "M 804 162 C 825 162, 825 102, 846 102", color: "#fbbf24", dash: false },
    { d: "M 923 138 L 923 192", color: "#34d399", dash: false },
    { d: "M 923 264 C 923 295, 297 295, 297 88", color: "#34d399", dash: true, subtle: true },
  ];

  const edgeSvg = edges
    .map(
      (e) => `
      <path d="${e.d}" fill="none" stroke="${e.color}" stroke-opacity="${e.subtle ? 0.16 : 0.25}" stroke-width="${e.subtle ? 1.5 : 2}" />
      <path d="${e.d}" fill="none" stroke="${e.color}" stroke-opacity="${e.subtle ? 0.45 : 0.85}" stroke-width="${e.subtle ? 1.4 : 2}"
        stroke-dasharray="${e.dash ? "5 7" : "8 10"}" stroke-linecap="round" class="flow-edge-anim" />
    `
    )
    .join("");

  const nodeSvg = nodes
    .map(
      (n) => `
      <g class="flow-node" data-view="${n.view}" data-tip="<strong>${esc(n.title)}</strong><br/>${esc(n.sub)}<br/><span style='color:${n.color}'>Click to open →</span>">
        <rect x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="12" fill="rgba(11, 18, 34, 0.94)" stroke="${n.color}" stroke-opacity="0.48" stroke-width="1.35"/>
        <rect x="${n.x}" y="${n.y}" width="${n.w}" height="3" rx="1.5" fill="${n.color}" fill-opacity="0.85"/>
        <text x="${n.x + 12}" y="${n.y + 22}" fill="${n.color}" font-size="9" font-weight="700" letter-spacing="0.08em" font-family="ui-monospace, monospace">${esc(n.badge)}</text>
        <text x="${n.x + 12}" y="${n.y + 42}" fill="#f8fafc" font-size="13" font-weight="700">${esc(n.title)}</text>
        <text x="${n.x + 12}" y="${n.y + 59}" fill="#94a3b8" font-size="10.5" font-family="ui-monospace, monospace">${esc(n.sub)}</text>
      </g>
    `
    )
    .join("");

  container.innerHTML = `
    <svg class="flow-svg" viewBox="0 0 1024 304" role="img" aria-label="Shadow ML Platform Architecture Signal Flow">
      <defs>
        <marker id="arrowGreen" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#34d399"/>
        </marker>
      </defs>
      ${edgeSvg}
      <text x="595" y="294" fill="#34d399" font-size="10" font-family="ui-monospace, monospace" text-anchor="middle" opacity="0.8">
        Zero-downtime promotion feedback loop → MLflow @champion alias → POST /reload-models
      </text>
      ${nodeSvg}
    </svg>
  `;

  bindHoverTooltips(container);
  container.querySelectorAll(".flow-node").forEach((el) => {
    el.addEventListener("click", () => {
      hideTooltip();
      const v = el.getAttribute("data-view");
      if (v && onNavigate) onNavigate(v);
    });
  });
}

// ─── 2. Multi-Series Line Chart (Epoch Curves) ───────────────────────────────
export function renderLineChart(container, series, opts = {}) {
  const W = opts.width || 620;
  const H = opts.height || 260;
  const pad = { top: 20, right: 20, bottom: 36, left: 54 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const allPts = series.flatMap((s) => s.points || []);
  if (!allPts.length) {
    container.innerHTML = `<div class="empty-box">No epoch metric history recorded.</div>`;
    return;
  }

  const xs = allPts.map((p) => p.x);
  const ys = allPts.map((p) => p.y);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  let yMin = Math.min(...ys);
  let yMax = Math.max(...ys);
  const yPad = (yMax - yMin) * 0.14 || 0.01;
  yMin -= yPad;
  yMax += yPad;

  const sx = (x) => pad.left + ((x - xMin) / Math.max(xMax - xMin, 1e-9)) * pw;
  const sy = (y) => pad.top + ph - ((y - yMin) / Math.max(yMax - yMin, 1e-9)) * ph;

  // Grid lines
  let gridSvg = "";
  for (let i = 0; i <= 4; i++) {
    const val = yMin + (i / 4) * (yMax - yMin);
    const y = sy(val);
    gridSvg += `
      <line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="rgba(148,163,184,0.12)" stroke-dasharray="3 4"/>
      <text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="#64748b" font-size="10" font-family="ui-monospace, monospace">${val.toFixed(4)}</text>
    `;
  }

  const uniqueXs = [...new Set(xs)].sort((a, b) => a - b);
  const xTicks = uniqueXs
    .map(
      (x) =>
        `<text x="${sx(x)}" y="${H - 12}" text-anchor="middle" fill="#64748b" font-size="10" font-family="ui-monospace, monospace">${esc(opts.xPrefix || "E")}${x}</text>`
    )
    .join("");

  const seriesSvg = series
    .map((s, idx) => {
      const pts = s.points || [];
      if (!pts.length) return "";
      const pathD = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(p.x).toFixed(1)} ${sy(p.y).toFixed(1)}`).join(" ");
      const areaD = `${pathD} L ${sx(pts[pts.length - 1].x).toFixed(1)} ${pad.top + ph} L ${sx(pts[0].x).toFixed(1)} ${pad.top + ph} Z`;
      const dots = pts
        .map(
          (p) =>
            `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="4.2" fill="${s.color}" stroke="#090f1d" stroke-width="2"
              data-tip="<strong>${esc(s.label)}</strong><br/>Epoch ${p.x}: <span class='mono' style='color:${s.color}'>${p.y.toFixed(5)}</span>"/>`
        )
        .join("");
      return `
        <defs>
          <linearGradient id="lg_${idx}_${opts.id || "c"}" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="${s.color}" stop-opacity="0.22"/>
            <stop offset="100%" stop-color="${s.color}" stop-opacity="0"/>
          </linearGradient>
        </defs>
        ${s.fill ? `<path d="${areaD}" fill="url(#lg_${idx}_${opts.id || "c"})"/>` : ""}
        <path d="${pathD}" fill="none" stroke="${s.color}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
        ${dots}
      `;
    })
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
      ${gridSvg}
      ${xTicks}
      ${seriesSvg}
    </svg>
  `;
  bindHoverTooltips(container);
}

// ─── 3. Grouped Bar Chart ────────────────────────────────────────────────────
export function renderGroupedBarChart(container, items, opts = {}) {
  const W = opts.width || 560;
  const H = opts.height || 240;
  const pad = { top: 22, right: 16, bottom: 38, left: 52 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  if (!items.length) {
    container.innerHTML = `<div class="empty-box">No comparison data available.</div>`;
    return;
  }

  const maxVal = opts.maxVal ?? Math.max(...items.map((d) => d.value || 0)) * 1.15;
  const minVal = opts.minVal ?? 0;
  const span = Math.max(maxVal - minVal, 1e-6);

  const sy = (v) => pad.top + ph - ((v - minVal) / span) * ph;
  const slotW = pw / items.length;
  const barW = Math.min(54, slotW * 0.56);

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const val = minVal + (i / 4) * span;
    const y = sy(val);
    grid += `
      <line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="rgba(148,163,184,0.1)"/>
      <text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="#64748b" font-size="10" font-family="ui-monospace, monospace">${val.toFixed(opts.digits ?? 3)}</text>
    `;
  }

  const bars = items
    .map((d, i) => {
      const x = pad.left + i * slotW + (slotW - barW) / 2;
      const y = sy(Math.max(minVal, d.value ?? 0));
      const h = Math.max(2, pad.top + ph - y);
      const valTxt = d.value != null ? d.value.toFixed(opts.digits ?? 4) : "—";
      return `
        <g data-tip="<strong>${esc(d.label)}</strong><br/>${esc(opts.metricLabel || "Value")}: <span class='mono' style='color:${d.color}'>${valTxt}${esc(opts.unit || "")}</span>${d.note ? `<br/><span class='text-muted'>${esc(d.note)}</span>` : ""}">
          <rect x="${x}" y="${y}" width="${barW}" height="${h}" rx="6" fill="${d.color}" fill-opacity="0.82"/>
          <text x="${x + barW / 2}" y="${y - 6}" text-anchor="middle" fill="#e2e8f0" font-size="10.5" font-weight="700" font-family="ui-monospace, monospace">${valTxt}${esc(opts.unit || "")}</text>
          <text x="${x + barW / 2}" y="${H - 14}" text-anchor="middle" fill="#94a3b8" font-size="10.5">${esc(d.label)}</text>
        </g>
      `;
    })
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
      ${grid}
      ${bars}
    </svg>
  `;
  bindHoverTooltips(container);
}

// ─── 4. Chronological CTR Waveform (750K Rows) ───────────────────────────────
export function renderCtrTimeline(container, timeline) {
  const pts = timeline?.points || [];
  if (!pts.length) {
    container.innerHTML = `<div class="empty-box">No CTR timeline data.</div>`;
    return;
  }
  const W = 980;
  const H = 220;
  const pad = { top: 24, right: 20, bottom: 34, left: 52 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const total = timeline.total_rows || 1;
  const ctrs = pts.map((p) => p.ctr);
  const yMin = Math.max(0, Math.min(...ctrs) - 0.02);
  const yMax = Math.min(1, Math.max(...ctrs) + 0.02);
  const sx = (row) => pad.left + (row / total) * pw;
  const sy = (c) => pad.top + ph - ((c - yMin) / Math.max(yMax - yMin, 1e-6)) * ph;

  const splitColors = {
    baseline_train: "#22d3ee",
    baseline_val: "#a78bfa",
    live_stream: "#34d399",
  };
  const splitLabels = {
    baseline_train: "TRAIN (500K)",
    baseline_val: "VAL (100K)",
    live_stream: "LIVE STREAM (150K)",
  };

  const zones = (timeline.splits || [])
    .map((sp) => {
      const x0 = sx(sp.start_row);
      const x1 = sx(sp.end_row);
      const col = splitColors[sp.split] || "#64748b";
      return `
        <rect x="${x0}" y="${pad.top}" width="${Math.max(1, x1 - x0)}" height="${ph}" fill="${col}" fill-opacity="0.06"/>
        <line x1="${x0}" y1="${pad.top}" x2="${x0}" y2="${pad.top + ph}" stroke="${col}" stroke-opacity="0.35" stroke-dasharray="3 3"/>
        <text x="${(x0 + x1) / 2}" y="${pad.top + 14}" text-anchor="middle" fill="${col}" font-size="9.5" font-weight="700" font-family="ui-monospace, monospace">${splitLabels[sp.split] || sp.split}</text>
      `;
    })
    .join("");

  let yGrid = "";
  for (let i = 0; i <= 4; i++) {
    const v = yMin + (i / 4) * (yMax - yMin);
    const y = sy(v);
    yGrid += `
      <line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="rgba(148,163,184,0.1)"/>
      <text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="#64748b" font-size="10" font-family="ui-monospace, monospace">${(v * 100).toFixed(1)}%</text>
    `;
  }

  const lineD = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(p.mid_row).toFixed(1)} ${sy(p.ctr).toFixed(1)}`).join(" ");
  const areaD = `${lineD} L ${sx(pts[pts.length - 1].mid_row).toFixed(1)} ${pad.top + ph} L ${sx(pts[0].mid_row).toFixed(1)} ${pad.top + ph} Z`;

  const dots = pts
    .map((p) => {
      const col = splitColors[p.split] || "#22d3ee";
      return `<circle cx="${sx(p.mid_row).toFixed(1)}" cy="${sy(p.ctr).toFixed(1)}" r="3.4" fill="${col}" stroke="#06090f" stroke-width="1.2"
        data-tip="<strong>${esc(p.split)}</strong><br/>Rows ${p.start_row.toLocaleString()}–${p.end_row.toLocaleString()}<br/>CTR: <span class='mono' style='color:${col}'>${(p.ctr * 100).toFixed(2)}%</span> (${p.positives.toLocaleString()} clicks)"/>`;
    })
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
      <defs>
        <linearGradient id="ctrArea" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#22d3ee" stop-opacity="0.25"/>
          <stop offset="100%" stop-color="#22d3ee" stop-opacity="0.01"/>
        </linearGradient>
      </defs>
      ${zones}
      ${yGrid}
      <path d="${areaD}" fill="url(#ctrArea)"/>
      <path d="${lineD}" fill="none" stroke="#e2e8f0" stroke-width="1.8" stroke-opacity="0.9"/>
      ${dots}
      <text x="${pad.left}" y="${H - 10}" fill="#64748b" font-size="10" font-family="ui-monospace, monospace">0</text>
      <text x="${W / 2}" y="${H - 10}" text-anchor="middle" fill="#64748b" font-size="10" font-family="ui-monospace, monospace">Chronological Row Index</text>
      <text x="${W - pad.right}" y="${H - 10}" text-anchor="end" fill="#64748b" font-size="10" font-family="ui-monospace, monospace">${total.toLocaleString()}</text>
    </svg>
  `;
  bindHoverTooltips(container);
}

// ─── 5. Feature Histogram Overlay ────────────────────────────────────────────
export function renderFeatureHistogram(container, detail) {
  const bins = detail?.bins || [];
  if (!bins.length) {
    container.innerHTML = `<div class="empty-box">No histogram bins.</div>`;
    return;
  }
  const W = 720;
  const H = 260;
  const pad = { top: 20, right: 44, bottom: 38, left: 48 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const maxPct = Math.max(...bins.flatMap((b) => [b.train_pct || 0, b.live_pct || 0, b.val_pct || 0]), 0.01) * 1.12;
  const bw = pw / bins.length;
  const sy = (v) => pad.top + ph - (v / maxPct) * ph;

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const v = (i / 4) * maxPct;
    const y = sy(v);
    grid += `
      <line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="rgba(148,163,184,0.1)"/>
      <text x="${pad.left - 6}" y="${y + 4}" text-anchor="end" fill="#64748b" font-size="10" font-family="ui-monospace, monospace">${(v * 100).toFixed(0)}%</text>
    `;
  }

  const bars = bins
    .map((b, i) => {
      const x = pad.left + i * bw + 1.5;
      const w = Math.max(2, bw - 3);
      const yTr = sy(b.train_pct || 0);
      const hTr = Math.max(1, pad.top + ph - yTr);
      const yLv = sy(b.live_pct || 0);
      const hLv = Math.max(1, pad.top + ph - yLv);
      return `
        <g data-tip="<strong>${esc(detail.name)} [${b.lo?.toFixed(3)} – ${b.hi?.toFixed(3)}]</strong><br/>Train: ${(b.train_pct * 100).toFixed(2)}%<br/>Val: ${(b.val_pct * 100).toFixed(2)}%<br/>Live: ${(b.live_pct * 100).toFixed(2)}%${b.train_ctr != null ? `<br/>Bin CTR: <span style='color:#fbbf24'>${(b.train_ctr * 100).toFixed(2)}%</span>` : ""}">
          <rect x="${x}" y="${yTr}" width="${w * 0.58}" height="${hTr}" rx="2" fill="#22d3ee" fill-opacity="0.65"/>
          <rect x="${x + w * 0.42}" y="${yLv}" width="${w * 0.56}" height="${hLv}" rx="2" fill="#34d399" fill-opacity="0.6"/>
        </g>
      `;
    })
    .join("");

  // Optional CTR curve on right axis
  const ctrPts = bins.map((b, i) => ({ x: pad.left + i * bw + bw / 2, y: b.train_ctr })).filter((p) => p.y != null);
  let ctrSvg = "";
  if (ctrPts.length > 2) {
    const cMin = Math.max(0, Math.min(...ctrPts.map((p) => p.y)) - 0.04);
    const cMax = Math.min(1, Math.max(...ctrPts.map((p) => p.y)) + 0.04);
    const syC = (v) => pad.top + ph - ((v - cMin) / Math.max(cMax - cMin, 1e-6)) * ph;
    const d = ctrPts.map((p, i) => `${i === 0 ? "M" : "L"} ${p.x.toFixed(1)} ${syC(p.y).toFixed(1)}`).join(" ");
    ctrSvg = `
      <path d="${d}" fill="none" stroke="#fbbf24" stroke-width="2" stroke-opacity="0.88"/>
      <text x="${W - pad.right + 6}" y="${pad.top + 8}" fill="#fbbf24" font-size="9.5" font-family="ui-monospace, monospace">${(cMax * 100).toFixed(0)}%</text>
      <text x="${W - pad.right + 6}" y="${pad.top + ph}" fill="#fbbf24" font-size="9.5" font-family="ui-monospace, monospace">${(cMin * 100).toFixed(0)}%</text>
    `;
  }

  const xLabels = bins
    .filter((_, i) => i % 4 === 0 || i === bins.length - 1)
    .map((b) => {
      const idx = bins.indexOf(b);
      return `<text x="${pad.left + idx * bw + bw / 2}" y="${H - 12}" text-anchor="middle" fill="#64748b" font-size="9.5" font-family="ui-monospace, monospace">${b.lo?.toFixed(2)}</text>`;
    })
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
      ${grid}
      ${bars}
      ${ctrSvg}
      ${xLabels}
    </svg>
  `;
  bindHoverTooltips(container);
}

// ─── 6. Horizontal PSI Threshold Chart ───────────────────────────────────────
export function renderPsiRadar(container, items, threshold = 0.2) {
  if (!items.length) {
    container.innerHTML = `<div class="empty-box">No PSI stats computed.</div>`;
    return;
  }
  const rowH = 26;
  const W = 620;
  const pad = { top: 24, right: 56, bottom: 26, left: 48 };
  const H = pad.top + pad.bottom + items.length * rowH;
  const pw = W - pad.left - pad.right;

  const maxPsi = Math.max(threshold * 1.45, ...items.map((x) => x.psi || 0)) * 1.08;
  const sx = (v) => pad.left + (Math.min(v, maxPsi) / Math.max(maxPsi, 1e-6)) * pw;
  const threshX = sx(threshold);

  const rows = items
    .map((it, i) => {
      const y = pad.top + i * rowH;
      const psi = it.psi || 0;
      const color = psi >= threshold ? "#fb7185" : psi >= 0.1 ? "#fbbf24" : "#34d399";
      const barW = Math.max(3, sx(psi) - pad.left);
      return `
        <g data-tip="<strong>${esc(it.feature)}</strong><br/>PSI: <span class='mono' style='color:${color}'>${psi.toFixed(4)}</span><br/>KS p-value: <span class='mono'>${it.ks_p_value}</span><br/>Ref mean: ${it.ref_mean} → Cur mean: ${it.cur_mean}<br/>Status: <strong>${it.drifted ? "DRIFTED" : "STABLE"}</strong>">
          <text x="${pad.left - 8}" y="${y + 15}" text-anchor="end" fill="#e2e8f0" font-size="11" font-weight="700" font-family="ui-monospace, monospace">${esc(it.feature)}</text>
          <rect x="${pad.left}" y="${y + 5}" width="${pw}" height="14" rx="4" fill="rgba(148,163,184,0.08)"/>
          <rect x="${pad.left}" y="${y + 5}" width="${barW}" height="14" rx="4" fill="${color}" fill-opacity="0.85"/>
          <text x="${pad.left + pw + 8}" y="${y + 15}" fill="${color}" font-size="10.5" font-weight="700" font-family="ui-monospace, monospace">${psi.toFixed(3)}</text>
        </g>
      `;
    })
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
      ${rows}
      <line x1="${threshX}" y1="${pad.top - 6}" x2="${threshX}" y2="${H - pad.bottom + 4}" stroke="#fb7185" stroke-width="1.5" stroke-dasharray="4 4"/>
      <text x="${threshX}" y="${pad.top - 10}" text-anchor="middle" fill="#fb7185" font-size="9.5" font-weight="700" font-family="ui-monospace, monospace">ALERT ${threshold.toFixed(2)}</text>
    </svg>
  `;
  bindHoverTooltips(container);
}

// ─── 7. Categorical Cardinality Galaxy (Log Scale) ───────────────────────────
export function renderCardinalityChart(container, cats, hashBuckets = 2048, onSelect) {
  if (!cats.length) {
    container.innerHTML = `<div class="empty-box">No categorical metadata.</div>`;
    return;
  }
  const sorted = [...cats].sort((a, b) => b.unique_train - a.unique_train);
  const W = 720;
  const H = 260;
  const pad = { top: 24, right: 20, bottom: 38, left: 54 };
  const pw = W - pad.left - pad.right;
  const ph = H - pad.top - pad.bottom;

  const logMax = Math.log10(Math.max(...sorted.map((c) => c.unique_train), hashBuckets) * 1.4);
  const sy = (v) => pad.top + ph - (Math.log10(Math.max(1, v)) / logMax) * ph;
  const slotW = pw / sorted.length;
  const bucketY = sy(hashBuckets);

  const ticks = [1, 10, 100, 1000, 10000, 100000]
    .filter((v) => Math.log10(v) <= logMax)
    .map(
      (v) => `
      <line x1="${pad.left}" y1="${sy(v)}" x2="${W - pad.right}" y2="${sy(v)}" stroke="rgba(148,163,184,0.09)"/>
      <text x="${pad.left - 8}" y="${sy(v) + 4}" text-anchor="end" fill="#64748b" font-size="9.5" font-family="ui-monospace, monospace">${v >= 1000 ? `${v / 1000}k` : v}</text>
    `
    )
    .join("");

  const bars = sorted
    .map((c, i) => {
      const x = pad.left + i * slotW + slotW * 0.16;
      const bw = Math.max(8, slotW * 0.68);
      const y = sy(c.unique_train);
      const h = Math.max(3, pad.top + ph - y);
      const color = c.unique_train > hashBuckets ? "#a78bfa" : "#22d3ee";
      return `
        <g class="flow-node" data-col="${esc(c.name)}" data-tip="<strong>${esc(c.name)}</strong><br/>Unique (train): <span class='mono' style='color:${color}'>${c.unique_train.toLocaleString()}</span><br/>Hash collision ratio: <span class='mono'>${c.collision_ratio}×</span><br/>Unseen in live sample: ${(c.live_unseen_rate_sample * 100).toFixed(2)}%">
          <rect x="${x}" y="${y}" width="${bw}" height="${h}" rx="4" fill="${color}" fill-opacity="0.78"/>
          <text x="${x + bw / 2}" y="${H - 14}" text-anchor="middle" fill="#94a3b8" font-size="9" font-family="ui-monospace, monospace" transform="rotate(-35 ${x + bw / 2} ${H - 14})">${esc(c.name)}</text>
        </g>
      `;
    })
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
      ${ticks}
      ${bars}
      <line x1="${pad.left}" y1="${bucketY}" x2="${W - pad.right}" y2="${bucketY}" stroke="#fbbf24" stroke-width="1.5" stroke-dasharray="5 4"/>
      <text x="${W - pad.right}" y="${bucketY - 6}" text-anchor="end" fill="#fbbf24" font-size="9.5" font-weight="700" font-family="ui-monospace, monospace">hash_buckets = ${hashBuckets}</text>
    </svg>
  `;
  bindHoverTooltips(container);
  container.querySelectorAll("[data-col]").forEach((el) => {
    el.addEventListener("click", () => {
      if (onSelect) onSelect(el.getAttribute("data-col"));
    });
  });
}

// ─── 8. Radial Probability Gauge Arc (Arena) ─────────────────────────────────
export function renderGaugeArc(container, prob, label, color, sublabel = "") {
  const p = Math.max(0, Math.min(1, prob ?? 0));
  const r = 64;
  const cx = 86;
  const cy = 84;
  const circ = Math.PI * r;
  const offset = circ * (1 - p);

  container.innerHTML = `
    <svg viewBox="0 0 172 110" style="width:100%;max-width:210px;display:block;margin:0 auto;">
      <path d="M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}" fill="none" stroke="rgba(148,163,184,0.14)" stroke-width="13" stroke-linecap="round"/>
      <path d="M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}" fill="none" stroke="${color}" stroke-width="13" stroke-linecap="round"
        stroke-dasharray="${circ}" stroke-dashoffset="${offset}" style="transition: stroke-dashoffset 0.45s cubic-bezier(0.22,1,0.36,1);"/>
      <text x="${cx}" y="${cy - 14}" text-anchor="middle" fill="#ffffff" font-size="25" font-weight="800" font-family="ui-monospace, monospace">${prob != null ? `${(p * 100).toFixed(1)}%` : "—"}</text>
      <text x="${cx}" y="${cy + 5}" text-anchor="middle" fill="${color}" font-size="10.5" font-weight="700" letter-spacing="0.08em">${esc(label)}</text>
      ${sublabel ? `<text x="${cx}" y="${cy + 20}" text-anchor="middle" fill="#94a3b8" font-size="9.5" font-family="ui-monospace, monospace">${esc(sublabel)}</text>` : ""}
    </svg>
  `;
}

// ─── 9. Model Version Lineage Graph ──────────────────────────────────────────
export function renderLineageGraph(container, versions) {
  if (!versions.length) {
    container.innerHTML = `<div class="empty-box">No registered model versions found.</div>`;
    return;
  }
  const W = Math.max(760, versions.length * 240);
  const H = 156;
  const gap = 228;
  const startX = 28;

  const edges = [];
  for (let i = 0; i < versions.length - 1; i++) {
    const x1 = startX + i * gap + 196;
    const x2 = startX + (i + 1) * gap;
    edges.push(`<path d="M ${x1} 76 L ${x2} 76" stroke="rgba(148,163,184,0.35)" stroke-width="2" stroke-dasharray="4 4"/>
      <polygon points="${x2 - 6},71 ${x2},76 ${x2 - 6},81" fill="#34d399"/>`);
  }

  const cards = versions
    .map((v, i) => {
      const x = startX + i * gap;
      const isChamp = v.aliases.includes("champion");
      const isChall = v.aliases.includes("challenger");
      const col = isChamp ? "#22d3ee" : isChall ? "#a78bfa" : "#64748b";
      const aliasStr = v.aliases.length ? v.aliases.map((a) => `@${a}`).join(" ") : "archived";
      const auc = v.metrics?.val_roc_auc ?? v.metrics?.best_val_roc_auc ?? v.metrics?.baseline_val_roc_auc;
      const ll = v.metrics?.val_log_loss ?? v.metrics?.best_val_log_loss ?? v.metrics?.baseline_val_log_loss;
      return `
        <g data-tip="<strong>v${v.version} — ${esc(v.run_name || "")}</strong><br/>Family: ${esc(v.model_family)}<br/>Aliases: ${esc(aliasStr)}<br/>AUC: ${auc != null ? auc.toFixed(4) : "—"} | LogLoss: ${ll != null ? ll.toFixed(4) : "—"}">
          <rect x="${x}" y="22" width="196" height="108" rx="12" fill="rgba(11,18,34,0.92)" stroke="${col}" stroke-opacity="${isChamp || isChall ? 0.7 : 0.35}" stroke-width="${isChamp ? 2 : 1.2}"/>
          <rect x="${x}" y="22" width="196" height="3" rx="1.5" fill="${col}"/>
          <text x="${x + 14}" y="44" fill="${col}" font-size="10" font-weight="700" font-family="ui-monospace, monospace">${esc(aliasStr.toUpperCase())}</text>
          <text x="${x + 14}" y="66" fill="#fff" font-size="16" font-weight="800">Model v${v.version}</text>
          <text x="${x + 14}" y="84" fill="#94a3b8" font-size="10.5">${esc(v.model_family)}</text>
          <text x="${x + 14}" y="104" fill="#e2e8f0" font-size="10.5" font-family="ui-monospace, monospace">AUC ${auc != null ? auc.toFixed(4) : "—"}  •  LL ${ll != null ? ll.toFixed(4) : "—"}</text>
        </g>
      `;
    })
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto;display:block;">
      ${edges.join("")}
      ${cards}
    </svg>
  `;
  bindHoverTooltips(container);
}
