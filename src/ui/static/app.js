import {
  renderArchitectureFlow,
  renderCardinalityChart,
  renderCtrTimeline,
  renderFeatureHistogram,
  renderGaugeArc,
  renderGroupedBarChart,
  renderLineChart,
  renderLineageGraph,
  renderPsiRadar,
} from "/static/charts.js";

const VIEW_META = {
  overview: { title: "Command Center", sub: "Zero-downtime CTR shadow deployment, drift telemetry & auto-retraining" },
  training: { title: "Training Lab & Lineage", sub: "MLflow experiment tracking, epoch convergence & model version comparison" },
  retraining: { title: "Retraining & Promotion Gates", sub: "Drift-triggered SageMaker / local pipeline & interactive gate simulator" },
  data: { title: "Data Universe", sub: "750,000 chronological Criteo_x1 rows — splits, distributions & cardinality" },
  drift: { title: "Drift Observatory", sub: "Interactive PSI / KS-test analyzer & Evidently AI HTML report viewer" },
  arena: { title: "Shadow Inference Arena", sub: "Real-time Champion vs Challenger predictions, latency race & disagreement" },
  ops: { title: "Ops, Config & Diagnostics", sub: "Pipeline controls, DVC lineage, YAML configuration & live console" },
};

const state = {
  view: "overview",
  overview: null,
  mlflow: null,
  timeline: null,
  featuresMeta: null,
  selectedFeature: "I2",
  selectedCat: "C1",
  sampleSplit: "live_stream",
  sampleOffset: 0,
  sampleLabel: "",
  selectedRunId: null,
  driftSim: null,
  driftIntensity: 0,
  driftWindow: 1000,
  driftLive: null,
  arenaFeatures: null,
  arenaLabel: null,
  arenaLast: null,
  arenaHistory: [],
  system: null,
  activeJobId: null,
  jobTimer: null,
  gateSim: { minImp: 0.0005, maxReg: 0.015, maxP95: 25.0 },
};

// ─── Utilities ───────────────────────────────────────────────────────────────
function esc(v) {
  return String(v ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtNum(v, d = 4) {
  return v == null || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(d);
}

function fmtDate(iso) {
  if (!iso) return "—";
  try {
    return new Date(iso).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  } catch {
    return iso;
  }
}

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`${res.status}: ${txt}`);
  }
  return res.json();
}

function toast(msg, kind = "info") {
  const stack = document.getElementById("toastStack");
  if (!stack) return;
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  stack.appendChild(el);
  setTimeout(() => el.remove(), 3400);
}

function updateChrome() {
  const meta = VIEW_META[state.view] || VIEW_META.overview;
  document.getElementById("pageTitle").textContent = meta.title;
  document.getElementById("pageSubtitle").textContent = meta.sub;
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === state.view));

  const ov = state.overview;
  if (ov) {
    const cv = ov.mlflow?.aliases?.champion?.version;
    const chv = ov.mlflow?.aliases?.challenger?.version;
    document.getElementById("topChampVer").textContent = cv != null ? `v${cv}` : "v—";
    document.getElementById("topChallVer").textContent = chv != null ? `v${chv}` : "v—";

    const stMl = document.getElementById("stMlflow");
    stMl.textContent = ov.services.mlflow.connected ? `${ov.mlflow.stats.total_runs} runs` : "missing";
    const pgOn = ov.services.postgres.connected;
    document.getElementById("dotPg").className = `dot ${pgOn ? "dot-emerald" : "dot-amber"}`;
    document.getElementById("stPg").textContent = pgOn ? `${ov.services.postgres.prediction_logs_count} logs` : "offline";
    const apiOn = ov.services.fastapi.online;
    document.getElementById("dotApi").className = `dot ${apiOn ? "dot-emerald" : "dot-muted"}`;
    document.getElementById("stApi").textContent = apiOn ? "online" : "standby";
  }
}

async function navigate(view, extra = {}) {
  if (!VIEW_META[view]) view = "overview";
  state.view = view;
  if (extra.feature) {
    if (extra.feature.startsWith("C")) state.selectedCat = extra.feature;
    else state.selectedFeature = extra.feature;
  }
  if (window.location.hash !== `#${view}`) window.location.hash = `#${view}`;
  document.getElementById("sidebar")?.classList.remove("open");
  updateChrome();
  await renderCurrentView();
}

function setViewHtml(html) {
  const vc = document.getElementById("viewContainer");
  vc.innerHTML = html;
  return vc;
}

// ─── View Renderers ──────────────────────────────────────────────────────────
async function renderCurrentView() {
  const vc = document.getElementById("viewContainer");
  vc.innerHTML = `<div class="loading-state"><div class="spinner"></div><span>Loading ${esc(VIEW_META[state.view].title)}…</span></div>`;
  try {
    if (!state.overview) state.overview = await api("/api/overview");
    updateChrome();
    switch (state.view) {
      case "overview":
        await renderOverview();
        break;
      case "training":
        await renderTraining();
        break;
      case "retraining":
        await renderRetraining();
        break;
      case "data":
        await renderDataUniverse();
        break;
      case "drift":
        await renderDriftObservatory();
        break;
      case "arena":
        await renderShadowArena();
        break;
      case "ops":
        await renderOpsConfig();
        break;
    }
  } catch (err) {
    vc.innerHTML = `<div class="card"><h3 class="card-title text-rose">Failed to load view</h3><p class="card-desc mono">${esc(err.message)}</p></div>`;
  }
}

// ── 1. Command Center ────────────────────────────────────────────────────────
async function renderOverview() {
  const ov = state.overview;
  const aliases = ov.mlflow?.aliases || {};
  const champ = aliases.champion;
  const chall = aliases.challenger;
  const prev = aliases["previous-champion"];
  const retrain = ov.mlflow?.latest_retrain;
  const rc = ov.params?.retraining || {};

  const kpis = [
    {
      label: "Total Dataset Rows",
      val: (ov.project.total_rows || 0).toLocaleString(),
      meta: `${ov.project.num_features} numeric • ${ov.project.cat_features} categorical`,
      accent: "#38bdf8",
    },
    {
      label: "Active Champion",
      val: champ ? `v${champ.version}` : "—",
      meta: `${champ?.model_family || "—"} • p95 ${fmtNum(champ?.metrics?.single_row_p95_ms, 2)} ms`,
      accent: "#22d3ee",
    },
    {
      label: "Shadow Challenger",
      val: chall ? `v${chall.version}` : "—",
      meta: `ROC-AUC ${fmtNum(chall?.metrics?.best_val_roc_auc, 4)} • ${fmtNum(chall?.metrics?.single_row_p95_ms, 2)} ms`,
      accent: "#a78bfa",
    },
    {
      label: "Latest Retrain Verdict",
      val: retrain ? (retrain.promoted ? "PROMOTED" : "HELD") : "NONE",
      meta: retrain ? `Drift #${retrain.trigger_drift_report_id} • ${retrain.train_rows.toLocaleString()} rows` : "No retrain runs yet",
      accent: retrain?.promoted ? "#34d399" : "#fbbf24",
    },
  ];

  const modelCard = (title, alias, mv, cls) => {
    if (!mv) return `<div class="model-slot"><span class="badge badge-muted">@${alias}</span><p class="text-muted">Not assigned</p></div>`;
    const m = mv.metrics || {};
    const auc = m.val_roc_auc ?? m.best_val_roc_auc ?? m.baseline_val_roc_auc;
    const ll = m.val_log_loss ?? m.best_val_log_loss ?? m.baseline_val_log_loss;
    const p95 = m.single_row_p95_ms;
    return `
      <div class="model-slot ${cls}">
        <div class="row between">
          <span class="badge ${cls === "champ" ? "badge-cyan" : cls === "chall" ? "badge-violet" : "badge-muted"}">@${alias}</span>
          <span class="mono text-muted" style="font-size:11px;">run ${esc(mv.short_run_id)}</span>
        </div>
        <div>
          <div style="font-size:17px;font-weight:800;color:#fff;">${title} <span class="mono">v${mv.version}</span></div>
          <div style="font-size:11.5px;color:var(--text-muted);">${esc(mv.model_family)} • ${fmtDate(mv.created_at)}</div>
        </div>
        <div class="model-slot-metrics">
          <div><div class="mini-metric-label">ROC-AUC</div><div class="mini-metric-val">${fmtNum(auc, 4)}</div></div>
          <div><div class="mini-metric-label">LogLoss</div><div class="mini-metric-val">${fmtNum(ll, 4)}</div></div>
          <div><div class="mini-metric-label">p95 ms</div><div class="mini-metric-val">${fmtNum(p95, 2)}</div></div>
        </div>
      </div>
    `;
  };

  const gateChips = retrain
    ? [
        ["Live LogLoss Gain", retrain.gates.live_improved, retrain.metrics.live_improvement != null ? `-${fmtNum(retrain.metrics.live_improvement, 4)}` : "—"],
        ["Baseline Stability", retrain.gates.baseline_safe, retrain.metrics.baseline_delta != null ? `+${fmtNum(retrain.metrics.baseline_delta, 4)}` : "—"],
        ["Latency Budget", retrain.gates.latency_safe, `${fmtNum(retrain.metrics.candidate_p95_ms, 2)} ms`],
      ]
        .map(
          ([lbl, pass, val]) => `
          <div class="row between" style="padding:8px 11px;border-radius:9px;background:rgba(15,23,42,0.65);border:1px solid ${pass ? "rgba(52,211,153,0.3)" : "rgba(251,113,133,0.35)"};">
            <span style="font-size:12.5px;">${lbl}</span>
            <div class="row" style="gap:8px;">
              <span class="mono" style="font-size:12px;">${val}</span>
              <span class="badge ${pass ? "badge-emerald" : "badge-rose"}">${pass ? "PASS" : "FAIL"}</span>
            </div>
          </div>`
        )
        .join("")
    : `<div class="empty-box">No retraining runs recorded in MLflow yet.</div>`;

  const vc = setViewHtml(`
    <div class="grid-4">
      ${kpis
        .map(
          (k) => `
        <div class="kpi-card" style="--kpi-accent:${k.accent}">
          <div class="kpi-label">${esc(k.label)}</div>
          <div class="kpi-value">${esc(k.val)}</div>
          <div class="kpi-meta">${esc(k.meta)}</div>
        </div>`
        )
        .join("")}
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title"><span class="dot dot-cyan"></span>Live Shadow ML Signal Flow</h2>
          <p class="card-desc">Interactive platform topology — click any node to dive into its observatory</p>
        </div>
        <div class="row">
          <button class="btn btn-primary btn-sm" id="btnQuickArena">⚡ Test Live Inference</button>
          <button class="btn btn-sm" id="btnQuickDrift">Simulate Drift</button>
        </div>
      </div>
      <div id="archFlow"></div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Registered Model Registry Podium</h2>
          <p class="card-desc">MLflow alias routing for <span class="mono">${esc(ov.params?.mlflow?.registered_model_name || "criteo-ctr-model")}</span></p>
        </div>
        <button class="btn btn-sm" id="btnGoTraining">Open Training Lab →</button>
      </div>
      <div class="grid-3">
        ${modelCard("Champion", "champion", champ, "champ")}
        ${modelCard("Challenger", "challenger", chall, "chall")}
        ${modelCard("Rollback Backup", "previous-champion", prev, "prev")}
      </div>
    </div>

    <div class="grid-2-1">
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">System Insights & Diagnostics</h2>
            <p class="card-desc">Automated checks across codebase, artifacts, and hyperparameters</p>
          </div>
        </div>
        <div class="col">
          ${(ov.diagnostics || [])
            .map(
              (d) => `
            <div class="diag-item ${d.severity}">
              <span class="dot ${d.severity === "warning" ? "dot-amber" : "dot-cyan"}" style="margin-top:6px;"></span>
              <div>
                <div style="font-weight:650;color:#fff;font-size:13px;">${esc(d.title)}</div>
                <div style="font-size:12px;color:var(--text-secondary);margin-top:2px;">${esc(d.detail)}</div>
                <div class="row" style="margin-top:6px;gap:6px;">
                  ${(d.files || []).map((f) => `<span class="badge badge-muted mono" style="font-size:10px;">${esc(f)}</span>`).join("")}
                </div>
              </div>
            </div>`
            )
            .join("")}
        </div>
      </div>

      <div class="col">
        <div class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Latest Promotion Gate</h2>
              <p class="card-desc">${retrain ? `${esc(retrain.backend)} • weight ${retrain.live_sample_weight}×` : "Safety thresholds"}</p>
            </div>
            <button class="btn btn-sm" id="btnGoRetrain">Simulate →</button>
          </div>
          <div class="col" style="gap:8px;">${gateChips}</div>
        </div>

        <div class="card">
          <div class="card-header">
            <h2 class="card-title">Local Artifacts</h2>
            <span class="badge badge-emerald">On Disk</span>
          </div>
          <div class="col" style="gap:6px;font-size:12px;">
            ${Object.entries(ov.artifacts || {})
              .map(
                ([k, info]) => `
              <div class="row between">
                <span class="text-secondary mono">${esc(k)}</span>
                <span class="mono ${info.exists ? "text-emerald" : "text-rose"}">${info.exists ? `${info.size_mb} MB` : "missing"}</span>
              </div>`
              )
              .join("")}
          </div>
        </div>
      </div>
    </div>
  `);

  renderArchitectureFlow(vc.querySelector("#archFlow"), ov, navigate);
  vc.querySelector("#btnQuickArena")?.addEventListener("click", () => navigate("arena"));
  vc.querySelector("#btnQuickDrift")?.addEventListener("click", () => navigate("drift"));
  vc.querySelector("#btnGoTraining")?.addEventListener("click", () => navigate("training"));
  vc.querySelector("#btnGoRetrain")?.addEventListener("click", () => navigate("retraining"));
}

// ── 2. Training Lab & Lineage ────────────────────────────────────────────────
async function renderTraining() {
  state.mlflow = await api("/api/mlflow");
  const ml = state.mlflow;
  const ptRun = ml.runs.find((r) => r.status === "FINISHED" && r.metric_history?.train_loss?.length);
  const finishedVersions = ml.model_versions || [];
  if (!state.selectedRunId && ml.runs.length) state.selectedRunId = ml.runs[0].run_id;

  const vc = setViewHtml(`
    <div class="grid-4">
      <div class="kpi-card" style="--kpi-accent:#22d3ee">
        <div class="kpi-label">Total MLflow Runs</div>
        <div class="kpi-value">${ml.stats.total_runs}</div>
        <div class="kpi-meta">${ml.stats.finished_runs} finished • ${ml.stats.failed_runs} failed</div>
      </div>
      <div class="kpi-card" style="--kpi-accent:#a78bfa">
        <div class="kpi-label">Registered Versions</div>
        <div class="kpi-value">${ml.stats.total_versions}</div>
        <div class="kpi-meta">Model: criteo-ctr-model</div>
      </div>
      <div class="kpi-card" style="--kpi-accent:#34d399">
        <div class="kpi-label">Best Baseline ROC-AUC</div>
        <div class="kpi-value">${fmtNum(Math.max(...finishedVersions.map((v) => v.metrics?.val_roc_auc ?? v.metrics?.best_val_roc_auc ?? v.metrics?.baseline_val_roc_auc ?? 0)), 4)}</div>
        <div class="kpi-meta">XGBoost baseline vs PyTorch MLP</div>
      </div>
      <div class="kpi-card" style="--kpi-accent:#fbbf24">
        <div class="kpi-label">Fastest p95 Latency</div>
        <div class="kpi-value">${fmtNum(Math.min(...finishedVersions.map((v) => v.metrics?.single_row_p95_ms ?? 999)), 2)} <span style="font-size:14px;">ms</span></div>
        <div class="kpi-meta">Single-row CPU inference</div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Model Version Lineage</h2>
          <p class="card-desc">Chronological evolution from baseline XGBoost → PyTorch shadow challenger → drift-retrained champion</p>
        </div>
      </div>
      <div id="lineageChart" style="overflow-x:auto;"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title"><span class="dot dot-violet"></span>PyTorch Epoch Loss Convergence</h2>
            <p class="card-desc">${ptRun ? `${esc(ptRun.name)} (${esc(ptRun.short_id)})` : "No epoch curves"}</p>
          </div>
          <div class="legend">
            <span class="legend-item"><span class="legend-swatch" style="background:#a78bfa"></span>Train Loss</span>
            <span class="legend-item"><span class="legend-swatch" style="background:#22d3ee"></span>Val LogLoss</span>
          </div>
        </div>
        <div id="epochLossChart"></div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title"><span class="dot dot-emerald"></span>PyTorch Validation ROC-AUC</h2>
            <p class="card-desc">Epoch-by-epoch ranking gain over 5 epochs</p>
          </div>
          <span class="badge badge-emerald">Best: ${fmtNum(ptRun?.metrics?.best_val_roc_auc, 4)}</span>
        </div>
        <div id="epochAucChart"></div>
      </div>
    </div>

    <div class="grid-3">
      <div class="card">
        <h3 class="card-title" style="margin-bottom:10px;">Baseline Val ROC-AUC</h3>
        <div id="barAuc"></div>
      </div>
      <div class="card">
        <h3 class="card-title" style="margin-bottom:10px;">Baseline Val LogLoss (lower better)</h3>
        <div id="barLl"></div>
      </div>
      <div class="card">
        <h3 class="card-title" style="margin-bottom:10px;">Single-Row p95 Latency (ms)</h3>
        <div id="barLat"></div>
      </div>
    </div>

    <div class="grid-2-1">
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">MLflow Runs Explorer</h2>
            <p class="card-desc">Click any row to inspect parameters, tags, and recorded metrics</p>
          </div>
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr><th>Run Name</th><th>ID</th><th>Status</th><th>Duration</th><th>Val AUC</th><th>LogLoss</th><th>p95 ms</th></tr>
            </thead>
            <tbody>
              ${ml.runs
                .map((r) => {
                  const auc = r.metrics.val_roc_auc ?? r.metrics.best_val_roc_auc ?? r.metrics.baseline_val_roc_auc;
                  const ll = r.metrics.val_log_loss ?? r.metrics.best_val_log_loss ?? r.metrics.baseline_val_log_loss;
                  const stCls = r.status === "FINISHED" ? "badge-emerald" : "badge-rose";
                  return `
                  <tr class="clickable ${r.run_id === state.selectedRunId ? "selected" : ""}" data-run-id="${esc(r.run_id)}">
                    <td style="color:#fff;font-weight:600;">${esc(r.name)}</td>
                    <td class="mono">${esc(r.short_id)}</td>
                    <td><span class="badge ${stCls}">${esc(r.status)}</span></td>
                    <td class="mono">${r.duration_s != null ? `${r.duration_s}s` : "—"}</td>
                    <td class="mono">${fmtNum(auc, 4)}</td>
                    <td class="mono">${fmtNum(ll, 4)}</td>
                    <td class="mono">${fmtNum(r.metrics.single_row_p95_ms, 2)}</td>
                  </tr>`;
                })
                .join("")}
            </tbody>
          </table>
        </div>
      </div>

      <div class="card" id="runInspectorCard"></div>
    </div>
  `);

  renderLineageGraph(vc.querySelector("#lineageChart"), finishedVersions);

  if (ptRun) {
    renderLineChart(
      vc.querySelector("#epochLossChart"),
      [
        { label: "Train Loss", color: "#a78bfa", fill: true, points: ptRun.metric_history.train_loss.map((p) => ({ x: p.step, y: p.value })) },
        { label: "Val LogLoss", color: "#22d3ee", fill: false, points: ptRun.metric_history.val_log_loss.map((p) => ({ x: p.step, y: p.value })) },
      ],
      { id: "loss" }
    );
    renderLineChart(
      vc.querySelector("#epochAucChart"),
      [{ label: "Val ROC-AUC", color: "#34d399", fill: true, points: ptRun.metric_history.val_roc_auc.map((p) => ({ x: p.step, y: p.value })) }],
      { id: "auc" }
    );
  }

  const barColors = ["#22d3ee", "#a78bfa", "#34d399", "#fbbf24"];
  renderGroupedBarChart(
    vc.querySelector("#barAuc"),
    finishedVersions.map((v, i) => ({
      label: `v${v.version}`,
      value: v.metrics?.val_roc_auc ?? v.metrics?.best_val_roc_auc ?? v.metrics?.baseline_val_roc_auc ?? 0,
      color: barColors[i % barColors.length],
      note: v.aliases.length ? `@${v.aliases.join(", @")}` : v.model_family,
    })),
    { minVal: 0.72, maxVal: 0.78, digits: 4, metricLabel: "ROC-AUC" }
  );
  renderGroupedBarChart(
    vc.querySelector("#barLl"),
    finishedVersions.map((v, i) => ({
      label: `v${v.version}`,
      value: v.metrics?.val_log_loss ?? v.metrics?.best_val_log_loss ?? v.metrics?.baseline_val_log_loss ?? 0,
      color: barColors[i % barColors.length],
      note: v.model_family,
    })),
    { minVal: 0.45, maxVal: 0.495, digits: 4, metricLabel: "LogLoss" }
  );
  renderGroupedBarChart(
    vc.querySelector("#barLat"),
    finishedVersions.map((v, i) => ({
      label: `v${v.version}`,
      value: v.metrics?.single_row_p95_ms ?? 0,
      color: barColors[i % barColors.length],
      note: "Single-row inference",
    })),
    { minVal: 0, digits: 2, unit: "ms", metricLabel: "p95 Latency" }
  );

  const renderInspector = () => {
    const run = ml.runs.find((r) => r.run_id === state.selectedRunId);
    const box = vc.querySelector("#runInspectorCard");
    if (!run) {
      box.innerHTML = `<div class="empty-box">Select a run to inspect.</div>`;
      return;
    }
    box.innerHTML = `
      <div class="card-header">
        <div>
          <h3 class="card-title">${esc(run.name)}</h3>
          <p class="card-desc mono">${esc(run.run_id)}</p>
        </div>
        <span class="badge ${run.status === "FINISHED" ? "badge-emerald" : "badge-rose"}">${esc(run.status)}</span>
      </div>
      <div class="col" style="gap:10px;font-size:12px;">
        <div>
          <div class="mini-metric-label" style="margin-bottom:4px;">Parameters</div>
          <div class="code-box" style="max-height:140px;">${esc(Object.keys(run.params).length ? JSON.stringify(run.params, null, 2) : "(no params logged)")}</div>
        </div>
        <div>
          <div class="mini-metric-label" style="margin-bottom:4px;">Final Metrics</div>
          <div class="code-box" style="max-height:140px;">${esc(Object.keys(run.metrics).length ? JSON.stringify(run.metrics, null, 2) : "(no metrics logged)")}</div>
        </div>
        ${Object.keys(run.tags).length ? `<div><div class="mini-metric-label" style="margin-bottom:4px;">Tags</div><div class="row" style="gap:5px;">${Object.entries(run.tags).map(([k, v]) => `<span class="badge badge-cyan mono" style="font-size:10px;">${esc(k)}=${esc(v)}</span>`).join("")}</div></div>` : ""}
      </div>
    `;
  };
  renderInspector();

  vc.querySelectorAll("[data-run-id]").forEach((tr) => {
    tr.addEventListener("click", () => {
      state.selectedRunId = tr.getAttribute("data-run-id");
      vc.querySelectorAll("[data-run-id]").forEach((r) => r.classList.toggle("selected", r === tr));
      renderInspector();
    });
  });
}

// ── 3. Retraining & Promotion Gates ──────────────────────────────────────────
async function renderRetraining() {
  if (!state.mlflow) state.mlflow = await api("/api/mlflow");
  const rt = state.mlflow.latest_retrain;
  const rc = state.overview.params?.retraining || {};
  const liveRows = rt ? Math.max(0, rt.train_rows - Number(rc.baseline_window_rows || 250000)) : 0;
  const baseRows = Number(rc.baseline_window_rows || 250000);
  const weight = rt ? rt.live_sample_weight : Number(rc.live_sample_weight || 25.0);
  const effBase = baseRows * 1;
  const effLive = liveRows * weight;
  const liveEffPct = effBase + effLive > 0 ? (effLive / (effBase + effLive)) * 100 : 0;

  if (rt) {
    state.gateSim = {
      minImp: rt.thresholds.min_logloss_improvement,
      maxReg: rt.thresholds.max_baseline_regression,
      maxP95: rt.thresholds.max_p95_latency_ms,
    };
  }

  const vc = setViewHtml(`
    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title"><span class="dot dot-emerald"></span>Adaptive Sample-Weighting Strategy</h2>
          <p class="card-desc">Recent drifted live feedback is up-weighted <strong>${weight}×</strong> so the retrained XGBoost adapts without catastrophic forgetting</p>
        </div>
        <span class="badge ${rt?.promoted ? "badge-emerald" : "badge-amber"}">${rt ? (rt.promoted ? "LAST RUN PROMOTED" : "LAST RUN HELD") : "NO RUN"}</span>
      </div>
      <div class="grid-3" style="margin-bottom:14px;">
        <div class="model-slot"><span class="mini-metric-label">Baseline Tail Rows (1×)</span><div class="kpi-value" style="font-size:22px;margin:2px 0;">${baseRows.toLocaleString()}</div><span class="text-muted" style="font-size:11.5px;">Preserves historical calibration</span></div>
        <div class="model-slot chall"><span class="mini-metric-label">Live Labeled Rows (${weight}×)</span><div class="kpi-value" style="font-size:22px;margin:2px 0;">${liveRows.toLocaleString()}</div><span class="text-muted" style="font-size:11.5px;">Effective weight: ${effLive.toLocaleString()} (${liveEffPct.toFixed(1)}%)</span></div>
        <div class="model-slot champ"><span class="mini-metric-label">Backend & Compute</span><div class="kpi-value" style="font-size:22px;margin:2px 0;">${esc((rt?.backend || "local").toUpperCase())}</div><span class="text-muted mono" style="font-size:11px;">SageMaker: ${esc(rc.sagemaker_instance_type || "ml.m5.xlarge")}</span></div>
      </div>
      <div style="font-size:11px;color:var(--text-muted);margin-bottom:5px;" class="row between">
        <span>Effective Training Gradient Influence</span>
        <span class="mono">Baseline ${(100 - liveEffPct).toFixed(1)}% vs Live ${liveEffPct.toFixed(1)}%</span>
      </div>
      <div class="latency-bar-track" style="height:14px;">
        <div style="width:${(100 - liveEffPct).toFixed(2)}%;background:linear-gradient(90deg,#0284c7,#22d3ee);"></div>
        <div style="width:${liveEffPct.toFixed(2)}%;background:linear-gradient(90deg,#7c3aed,#a78bfa);"></div>
      </div>
    </div>

    ${
      rt
        ? `
    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Interactive 3-Gate Promotion Simulator</h2>
          <p class="card-desc">Drag thresholds to stress-test whether <span class="mono">${esc(rt.job_name)}</span> promotes against previous champion</p>
        </div>
        <div id="simVerdictBadge"></div>
      </div>
      <div class="grid-3" id="gateCards"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3 class="card-title" style="margin-bottom:12px;">Live Holdout Comparison (Drifted Traffic)</h3>
        <div id="rtLiveBar"></div>
        <div class="row between" style="margin-top:10px;font-size:12px;">
          <span class="text-muted">Candidate Live ROC-AUC</span>
          <span class="mono text-emerald" style="font-weight:700;">${fmtNum(rt.metrics.candidate_live_roc_auc, 5)}</span>
        </div>
      </div>
      <div class="card">
        <h3 class="card-title" style="margin-bottom:12px;">Baseline Validation Stability (Anti-Regression)</h3>
        <div id="rtBaseBar"></div>
        <div class="row between" style="margin-top:10px;font-size:12px;">
          <span class="text-muted">Candidate Baseline ROC-AUC</span>
          <span class="mono text-cyan" style="font-weight:700;">${fmtNum(rt.metrics.candidate_baseline_roc_auc, 5)}</span>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="row between">
        <div>
          <h3 class="card-title">Trigger Retraining from Console</h3>
          <p class="card-desc">Runs <span class="mono">python -m src.retraining.orchestrate --backend local</span> or SageMaker (${esc(rc.aws_region || "ap-south-2")})</p>
        </div>
        <div class="row">
          <button class="btn btn-primary" id="btnRunRetrain">▶ Run Local Retrain</button>
          <button class="btn" id="btnGoOpsRetrain">Open Ops Console</button>
        </div>
      </div>
    </div>
    `
        : `<div class="empty-box">No retraining run found in MLflow. Trigger one from Ops & Config.</div>`
    }
  `);

  if (!rt) return;

  renderGroupedBarChart(
    vc.querySelector("#rtLiveBar"),
    [
      { label: "Prev Champion", value: rt.metrics.champion_live_log_loss, color: "#64748b", note: "LogLoss on live holdout" },
      { label: "Candidate v3", value: rt.metrics.candidate_live_log_loss, color: "#34d399", note: "Huge improvement on drifted data" },
    ],
    { minVal: 0, digits: 4, metricLabel: "Live LogLoss" }
  );
  renderGroupedBarChart(
    vc.querySelector("#rtBaseBar"),
    [
      { label: "Prev Champion", value: rt.metrics.champion_baseline_log_loss, color: "#22d3ee", note: "Baseline val LogLoss" },
      { label: "Candidate v3", value: rt.metrics.candidate_baseline_log_loss, color: "#a78bfa", note: `Delta +${fmtNum(rt.metrics.baseline_delta, 4)}` },
    ],
    { minVal: 0.44, maxVal: 0.50, digits: 4, metricLabel: "Baseline LogLoss" }
  );

  const renderGates = () => {
    const g = state.gateSim;
    const liveImp = rt.metrics.live_improvement ?? 0;
    const baseReg = rt.metrics.baseline_delta ?? 0;
    const p95 = rt.metrics.candidate_p95_ms ?? 999;

    const passLive = liveImp >= g.minImp;
    const passBase = baseReg <= g.maxReg;
    const passLat = p95 <= g.maxP95;
    const allPass = passLive && passBase && passLat;

    vc.querySelector("#simVerdictBadge").innerHTML = `<span class="badge ${allPass ? "badge-emerald" : "badge-rose"}" style="font-size:12px;padding:4px 12px;">${allPass ? "✓ PROMOTE TO @champion" : "✕ BLOCK PROMOTION"}</span>`;

    vc.querySelector("#gateCards").innerHTML = `
      <div class="gate-card ${passLive ? "pass" : "fail"}">
        <div class="row between"><strong style="color:#fff;">1. Live LogLoss Gain</strong><span class="badge ${passLive ? "badge-emerald" : "badge-rose"}">${passLive ? "PASS" : "FAIL"}</span></div>
        <div class="mono" style="font-size:20px;font-weight:800;color:${passLive ? "var(--emerald)" : "var(--rose)"};">-${fmtNum(liveImp, 4)}</div>
        <div class="gate-bar"><div class="gate-bar-fill" style="width:${Math.min(100, (liveImp / Math.max(g.minImp * 1.5, 0.001)) * 100)}%;background:${passLive ? "var(--emerald)" : "var(--rose)"};"></div></div>
        <label style="font-size:11px;color:var(--text-muted);">Min improvement ≥ <strong class="mono text-cyan">${g.minImp.toFixed(4)}</strong></label>
        <input type="range" id="slMinImp" min="0" max="0.30" step="0.0005" value="${g.minImp}" />
      </div>

      <div class="gate-card ${passBase ? "pass" : "fail"}">
        <div class="row between"><strong style="color:#fff;">2. Baseline Regression</strong><span class="badge ${passBase ? "badge-emerald" : "badge-rose"}">${passBase ? "PASS" : "FAIL"}</span></div>
        <div class="mono" style="font-size:20px;font-weight:800;color:${passBase ? "var(--emerald)" : "var(--rose)"};">+${fmtNum(baseReg, 4)}</div>
        <div class="gate-bar"><div class="gate-bar-fill" style="width:${Math.min(100, (baseReg / Math.max(g.maxReg, 0.001)) * 100)}%;background:${passBase ? "var(--emerald)" : "var(--rose)"};"></div></div>
        <label style="font-size:11px;color:var(--text-muted);">Max allowed regression ≤ <strong class="mono text-cyan">${g.maxReg.toFixed(4)}</strong></label>
        <input type="range" id="slMaxReg" min="0.001" max="0.05" step="0.0005" value="${g.maxReg}" />
      </div>

      <div class="gate-card ${passLat ? "pass" : "fail"}">
        <div class="row between"><strong style="color:#fff;">3. Latency Budget (p95)</strong><span class="badge ${passLat ? "badge-emerald" : "badge-rose"}">${passLat ? "PASS" : "FAIL"}</span></div>
        <div class="mono" style="font-size:20px;font-weight:800;color:${passLat ? "var(--emerald)" : "var(--rose)"};">${fmtNum(p95, 2)} ms</div>
        <div class="gate-bar"><div class="gate-bar-fill" style="width:${Math.min(100, (p95 / Math.max(g.maxP95, 0.1)) * 100)}%;background:${passLat ? "var(--emerald)" : "var(--rose)"};"></div></div>
        <label style="font-size:11px;color:var(--text-muted);">Max p95 latency ≤ <strong class="mono text-cyan">${g.maxP95.toFixed(1)} ms</strong></label>
        <input type="range" id="slMaxP95" min="1" max="40" step="0.5" value="${g.maxP95}" />
      </div>
    `;
    vc.querySelector("#slMinImp").addEventListener("input", (e) => { state.gateSim.minImp = parseFloat(e.target.value); renderGates(); });
    vc.querySelector("#slMaxReg").addEventListener("input", (e) => { state.gateSim.maxReg = parseFloat(e.target.value); renderGates(); });
    vc.querySelector("#slMaxP95").addEventListener("input", (e) => { state.gateSim.maxP95 = parseFloat(e.target.value); renderGates(); });
  };
  renderGates();

  vc.querySelector("#btnRunRetrain")?.addEventListener("click", async () => {
    const job = await api("/api/actions/run", { method: "POST", body: JSON.stringify({ action_id: "retrain_local" }) });
    state.activeJobId = job.job_id;
    toast(`Started retraining job #${job.job_id}`, "success");
    navigate("ops");
  });
  vc.querySelector("#btnGoOpsRetrain")?.addEventListener("click", () => navigate("ops"));
}

// ── 4. Data Universe ─────────────────────────────────────────────────────────
async function renderDataUniverse() {
  const [timeline, featMeta] = await Promise.all([
    state.timeline ? Promise.resolve(state.timeline) : api("/api/data/timeline"),
    state.featuresMeta ? Promise.resolve(state.featuresMeta) : api("/api/data/features"),
  ]);
  state.timeline = timeline;
  state.featuresMeta = featMeta;

  const hashBuckets = state.overview.params?.data?.hash_buckets || 2048;
  const splits = state.overview.splits || {};

  const vc = setViewHtml(`
    <div class="grid-3">
      ${[
        ["baseline_train", "Baseline Train", "#22d3ee"],
        ["baseline_val", "Baseline Validation", "#a78bfa"],
        ["live_stream", "Live Stream Replay", "#34d399"],
      ]
        .map(([k, lbl, col]) => {
          const sp = splits[k] || {};
          return `
        <div class="kpi-card" style="--kpi-accent:${col}">
          <div class="kpi-label">${lbl}</div>
          <div class="kpi-value">${(sp.rows || 0).toLocaleString()}</div>
          <div class="kpi-meta">CTR: <strong class="mono" style="color:${col}">${((sp.ctr || 0) * 100).toFixed(2)}%</strong> • <span class="mono">${k}.parquet</span></div>
        </div>`;
        })
        .join("")}
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Chronological CTR Waveform (750,000 Rows)</h2>
          <p class="card-desc">Click-through rate stability across chronological splits from <span class="mono">${esc(state.overview.project.dataset)}</span></p>
        </div>
      </div>
      <div id="ctrTimelineChart"></div>
    </div>

    <div class="grid-2-1">
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title"><span class="dot dot-cyan"></span>Numeric Feature Observatory</h2>
            <p class="card-desc">Distribution overlay: <span class="text-cyan">Train</span> vs <span class="text-emerald">Live</span> + <span class="text-amber">Bin CTR</span></p>
          </div>
          <span class="badge badge-cyan mono" id="numBadge">${esc(state.selectedFeature)}</span>
        </div>
        <div class="feature-pill-grid" id="numPills" style="margin-bottom:12px;">
          ${featMeta.numeric.map((f) => `<button class="feature-pill ${f.name === state.selectedFeature ? "active" : ""}" data-num="${f.name}">${f.name}</button>`).join("")}
        </div>
        <div id="numHistChart"><div class="loading-state" style="min-height:200px;"><div class="spinner"></div></div></div>
        <div id="numStatsRow" class="grid-3" style="margin-top:12px;"></div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Numeric Summary</h2>
            <p class="card-desc">Natural train-vs-live PSI</p>
          </div>
        </div>
        <div class="table-wrap" style="max-height:390px;overflow-y:auto;">
          <table class="data-table">
            <thead><tr><th>Feat</th><th>Zero%</th><th>Mean</th><th>PSI</th></tr></thead>
            <tbody>
              ${featMeta.numeric
                .map(
                  (f) => `
                <tr class="clickable" data-num="${f.name}">
                  <td class="mono" style="color:#fff;font-weight:700;">${f.name}</td>
                  <td class="mono">${(f.zero_rate * 100).toFixed(0)}%</td>
                  <td class="mono">${fmtNum(f.mean, 3)}</td>
                  <td class="mono ${(f.natural_psi || 0) >= 0.2 ? "text-rose" : (f.natural_psi || 0) >= 0.1 ? "text-amber" : "text-emerald"}">${fmtNum(f.natural_psi, 3)}</td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="grid-2-1">
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title"><span class="dot dot-violet"></span>Categorical Cardinality Galaxy (Log Scale)</h2>
            <p class="card-desc">Click any bar to inspect top categories & CTR • violet bars exceed <span class="mono">hash_buckets=${hashBuckets}</span></p>
          </div>
        </div>
        <div id="cardChart"></div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Top Categories — <span class="mono text-violet" id="catTitle">${esc(state.selectedCat)}</span></h2>
            <p class="card-desc" id="catDesc">Loading…</p>
          </div>
        </div>
        <div id="catTopBox" class="col" style="gap:7px;max-height:280px;overflow-y:auto;"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Raw Parquet Sample Explorer</h2>
          <p class="card-desc">Inspect actual chronological records from any dataset split</p>
        </div>
        <div class="row">
          <select id="sampleSplitSel">
            <option value="baseline_train" ${state.sampleSplit === "baseline_train" ? "selected" : ""}>baseline_train</option>
            <option value="baseline_val" ${state.sampleSplit === "baseline_val" ? "selected" : ""}>baseline_val</option>
            <option value="live_stream" ${state.sampleSplit === "live_stream" ? "selected" : ""}>live_stream</option>
          </select>
          <select id="sampleLabelSel">
            <option value="">All labels</option>
            <option value="1" ${state.sampleLabel === "1" ? "selected" : ""}>Click (1)</option>
            <option value="0" ${state.sampleLabel === "0" ? "selected" : ""}>No Click (0)</option>
          </select>
          <button class="btn btn-sm" id="btnPrevRows">← Prev</button>
          <button class="btn btn-sm" id="btnNextRows">Next →</button>
        </div>
      </div>
      <div id="sampleTableBox" class="table-wrap"></div>
    </div>
  `);

  renderCtrTimeline(vc.querySelector("#ctrTimelineChart"), timeline);

  const loadNumDetail = async (col) => {
    state.selectedFeature = col;
    vc.querySelector("#numBadge").textContent = col;
    vc.querySelectorAll("[data-num].feature-pill").forEach((b) => b.classList.toggle("active", b.dataset.num === col));
    const detail = await api(`/api/data/feature/${col}`);
    renderFeatureHistogram(vc.querySelector("#numHistChart"), detail);
    vc.querySelector("#numStatsRow").innerHTML = Object.entries(detail.stats)
      .map(
        ([sp, st]) => `
        <div style="background:rgba(9,15,29,0.6);border:1px solid var(--border);border-radius:9px;padding:9px 11px;font-size:11.5px;">
          <div class="mini-metric-label" style="margin-bottom:4px;">${esc(sp)}</div>
          <div class="mono">mean ${fmtNum(st.mean, 3)} • med ${fmtNum(st.median, 3)}</div>
          <div class="mono text-muted">p95 ${fmtNum(st.p95, 3)} • zero ${(st.zero_rate * 100).toFixed(0)}%</div>
        </div>`
      )
      .join("");
  };

  const loadCatDetail = async (col) => {
    state.selectedCat = col;
    vc.querySelector("#catTitle").textContent = col;
    const detail = await api(`/api/data/feature/${col}?top_k=10`);
    vc.querySelector("#catDesc").textContent = `${detail.unique_train.toLocaleString()} unique in train • Top 10 cover ${(detail.coverage_pct * 100).toFixed(1)}%`;
    vc.querySelector("#catTopBox").innerHTML = detail.top_k
      .map(
        (it) => `
        <div style="padding:6px 9px;border-radius:8px;background:rgba(9,15,29,0.6);border:1px solid var(--border);font-size:12px;">
          <div class="row between">
            <span class="mono" style="color:#fff;">${esc(it.value)}</span>
            <span class="mono text-amber">CTR ${it.ctr != null ? `${(it.ctr * 100).toFixed(1)}%` : "—"}</span>
          </div>
          <div class="gate-bar" style="margin-top:5px;">
            <div class="gate-bar-fill" style="width:${Math.min(100, (it.train_pct / Math.max(detail.top_k[0]?.train_pct || 0.01, 0.01)) * 100)}%;background:linear-gradient(90deg,#7c3aed,#a78bfa);"></div>
          </div>
          <div class="row between" style="font-size:10.5px;color:var(--text-muted);margin-top:3px;">
            <span>Train ${(it.train_pct * 100).toFixed(2)}%</span>
            <span>Live ${(it.live_pct * 100).toFixed(2)}%</span>
          </div>
        </div>`
      )
      .join("");
  };

  const loadSample = async () => {
    const q = new URLSearchParams({ split: state.sampleSplit, offset: String(state.sampleOffset), limit: "12" });
    if (state.sampleLabel !== "") q.set("label", state.sampleLabel);
    const data = await api(`/api/data/sample?${q}`);
    const cols = ["row_index", "label", "I1", "I2", "I3", "I4", "I5", "C1", "C2", "C3", "C4", "C5"];
    vc.querySelector("#sampleTableBox").innerHTML = `
      <div style="font-size:11.5px;color:var(--text-muted);margin-bottom:8px;" class="mono">
        Showing rows ${data.offset + 1}–${Math.min(data.total, data.offset + data.rows.length)} of ${data.total.toLocaleString()}
      </div>
      <table class="data-table">
        <thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead>
        <tbody>
          ${data.rows
            .map(
              (r) => `<tr>${cols
                .map((c) =>
                  c === "label"
                    ? `<td><span class="badge ${r[c] === 1 ? "badge-emerald" : "badge-muted"}">${r[c]}</span></td>`
                    : `<td class="mono">${esc(r[c])}</td>`
                )
                .join("")}</tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  };

  renderCardinalityChart(vc.querySelector("#cardChart"), featMeta.categorical, hashBuckets, loadCatDetail);
  vc.querySelectorAll("[data-num]").forEach((el) => el.addEventListener("click", () => loadNumDetail(el.dataset.num)));
  vc.querySelector("#sampleSplitSel").addEventListener("change", (e) => { state.sampleSplit = e.target.value; state.sampleOffset = 0; loadSample(); });
  vc.querySelector("#sampleLabelSel").addEventListener("change", (e) => { state.sampleLabel = e.target.value; state.sampleOffset = 0; loadSample(); });
  vc.querySelector("#btnPrevRows").addEventListener("click", () => { state.sampleOffset = Math.max(0, state.sampleOffset - 12); loadSample(); });
  vc.querySelector("#btnNextRows").addEventListener("click", () => { state.sampleOffset += 12; loadSample(); });

  await Promise.all([loadNumDetail(state.selectedFeature), loadCatDetail(state.selectedCat), loadSample()]);
}

// ── 5. Drift Observatory ─────────────────────────────────────────────────────
async function renderDriftObservatory() {
  const [live, sim] = await Promise.all([
    api("/api/drift/live"),
    api("/api/drift/simulate", {
      method: "POST",
      body: JSON.stringify({
        mode: state.driftIntensity > 0 ? "drift" : "natural",
        intensity: state.driftIntensity,
        window_size: state.driftWindow,
      }),
    }),
  ]);
  state.driftLive = live;
  state.driftSim = sim;

  const pg = live.postgres;
  const reports = live.reports || [];

  const vc = setViewHtml(`
    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title"><span class="dot dot-amber"></span>Interactive PSI & KS-Test Drift Simulator</h2>
          <p class="card-desc">Recomputes real Population Stability Index &amp; Kolmogorov-Smirnov tests on <span class="mono">baseline_train</span> vs <span class="mono">live_stream</span></p>
        </div>
        <span class="badge ${sim.drift_detected ? "badge-rose" : "badge-emerald"}" id="driftVerdict" style="font-size:12px;padding:4px 12px;">
          ${sim.drift_detected ? "⚠ DRIFT DETECTED" : "✓ DISTRIBUTION STABLE"}
        </span>
      </div>
      <div class="grid-3" style="align-items:end;margin-bottom:14px;">
        <div>
          <div class="row between" style="margin-bottom:4px;">
            <label style="font-size:12px;color:var(--text-secondary);">Synthetic Drift Intensity</label>
            <strong class="mono text-amber" id="driftIntLabel">${Math.round(state.driftIntensity * 100)}%</strong>
          </div>
          <input type="range" id="slDriftInt" min="0" max="1" step="0.05" value="${state.driftIntensity}" />
        </div>
        <div>
          <label style="font-size:12px;color:var(--text-secondary);display:block;margin-bottom:4px;">Live Window Size</label>
          <select id="selDriftWin" style="width:100%;">
            <option value="500" ${state.driftWindow === 500 ? "selected" : ""}>500 rows</option>
            <option value="1000" ${state.driftWindow === 1000 ? "selected" : ""}>1,000 rows</option>
            <option value="2500" ${state.driftWindow === 2500 ? "selected" : ""}>2,500 rows</option>
            <option value="5000" ${state.driftWindow === 5000 ? "selected" : ""}>5,000 rows</option>
          </select>
        </div>
        <div class="row" style="justify-content:flex-end;">
          <button class="btn btn-sm btn-emerald" id="btnDriftNat">Natural (0%)</button>
          <button class="btn btn-sm btn-amber" id="btnDriftFull">Inject Full Shift (100%)</button>
        </div>
      </div>
      <div class="grid-4" id="driftKpis"></div>
    </div>

    <div class="grid-2-1">
      <div class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">Numeric Feature PSI Radar</h3>
            <p class="card-desc">Sorted by drift severity • threshold dashed at <span class="mono">${sim.psi_threshold}</span></p>
          </div>
        </div>
        <div id="psiChart"></div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h3 class="card-title">Unseen Categorical Values</h3>
            <p class="card-desc">Share of live values absent in baseline train</p>
          </div>
        </div>
        <div id="catDriftBox" class="col" style="gap:8px;"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">PostgreSQL Live Telemetry</h2>
          <p class="card-desc">${pg.connected ? `Connected • ${pg.prediction_logs_count} predictions • ${pg.drift_reports_count} drift reports` : "PostgreSQL is currently offline (start docker-compose to view live DB logs)"}</p>
        </div>
        <span class="badge ${pg.connected ? "badge-emerald" : "badge-muted"}">${pg.connected ? "CONNECTED" : "OFFLINE"}</span>
      </div>
      ${
        pg.connected && pg.drift_reports?.length
          ? `<div class="table-wrap"><table class="data-table"><thead><tr><th>ID</th><th>Created</th><th>Window</th><th>Max PSI</th><th>Drifted Cols</th><th>Disagreement</th><th>Alert</th></tr></thead><tbody>
              ${pg.drift_reports
                .map(
                  (d) => `<tr>
                    <td class="mono">#${d.id}</td>
                    <td>${fmtDate(d.created_at)}</td>
                    <td class="mono">${d.window_size}</td>
                    <td class="mono">${fmtNum(d.max_psi, 4)}</td>
                    <td class="mono">${d.drifted_features}</td>
                    <td class="mono">${(d.disagreement_rate * 100).toFixed(1)}%</td>
                    <td><span class="badge ${d.drift_detected ? "badge-rose" : "badge-emerald"}">${d.drift_detected ? "DRIFT" : "OK"}</span></td>
                  </tr>`
                )
                .join("")}
            </tbody></table></div>`
          : `<div class="empty-box">${pg.connected ? "No drift reports logged yet. Replay traffic and run a drift check." : "Showing real Parquet-based PSI/KS simulation above while PostgreSQL is offline."}</div>`
      }
    </div>

    ${
      reports.length
        ? `
    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Evidently AI Full HTML Report</h2>
          <p class="card-desc">Embedded artifact from <span class="mono">reports/${esc(reports[0].filename)}</span> (${reports[0].size_mb} MB)</p>
        </div>
        <div class="row">
          <select id="selReport">
            ${reports.map((r) => `<option value="${esc(r.url)}">${esc(r.filename)} (${r.size_mb} MB)</option>`).join("")}
          </select>
          <a class="btn btn-sm" href="${esc(reports[0].url)}" target="_blank" rel="noopener">Open Tab ↗</a>
        </div>
      </div>
      <iframe class="report-frame" id="evidentlyFrame" src="${esc(reports[0].url)}" title="Evidently AI Drift Report"></iframe>
    </div>`
        : ""
    }
  `);

  const paintSim = (s) => {
    vc.querySelector("#driftVerdict").className = `badge ${s.drift_detected ? "badge-rose" : "badge-emerald"}`;
    vc.querySelector("#driftVerdict").textContent = s.drift_detected ? "⚠ DRIFT DETECTED" : "✓ DISTRIBUTION STABLE";
    vc.querySelector("#driftKpis").innerHTML = [
      ["Max PSI", fmtNum(s.max_psi, 4), `Threshold: ${s.psi_threshold}`, s.max_psi >= s.psi_threshold ? "#fb7185" : "#34d399"],
      ["Drifted Numeric", `${s.drifted_numeric_count} / 13`, "PSI ≥ 0.20 or KS alert", s.drifted_numeric_count >= 3 ? "#fb7185" : "#22d3ee"],
      ["Drifted Categorical", `${s.drifted_cat_count} / 8`, "Unseen rate ≥ 25%", s.drifted_cat_count >= 2 ? "#fbbf24" : "#a78bfa"],
      ["Window Sampled", s.window_size.toLocaleString(), `Ref: ${s.ref_sample_size.toLocaleString()} train rows`, "#38bdf8"],
    ]
      .map(
        ([l, v, m, c]) => `
        <div class="kpi-card" style="--kpi-accent:${c}">
          <div class="kpi-label">${l}</div>
          <div class="kpi-value" style="font-size:22px;">${v}</div>
          <div class="kpi-meta">${m}</div>
        </div>`
      )
      .join("");
    renderPsiRadar(vc.querySelector("#psiChart"), s.numeric, s.psi_threshold);
    vc.querySelector("#catDriftBox").innerHTML = s.categorical
      .map(
        (c) => `
        <div style="padding:7px 10px;border-radius:8px;background:rgba(9,15,29,0.62);border:1px solid ${c.drifted ? "rgba(251,113,133,0.4)" : "var(--border)"};">
          <div class="row between" style="font-size:12px;">
            <span class="mono" style="color:#fff;font-weight:700;">${c.feature}</span>
            <span class="mono ${c.drifted ? "text-rose" : "text-emerald"}">${(c.unseen_rate * 100).toFixed(1)}% unseen</span>
          </div>
          <div class="gate-bar" style="margin-top:5px;">
            <div class="gate-bar-fill" style="width:${Math.min(100, c.unseen_rate * 100)}%;background:${c.drifted ? "var(--rose)" : "var(--emerald)"};"></div>
          </div>
        </div>`
      )
      .join("");
  };
  paintSim(sim);

  const rerun = async () => {
    vc.querySelector("#driftIntLabel").textContent = `${Math.round(state.driftIntensity * 100)}%`;
    const next = await api("/api/drift/simulate", {
      method: "POST",
      body: JSON.stringify({
        mode: state.driftIntensity > 0 ? "drift" : "natural",
        intensity: state.driftIntensity,
        window_size: state.driftWindow,
      }),
    });
    state.driftSim = next;
    paintSim(next);
  };

  vc.querySelector("#slDriftInt").addEventListener("input", (e) => {
    vc.querySelector("#driftIntLabel").textContent = `${Math.round(parseFloat(e.target.value) * 100)}%`;
  });
  vc.querySelector("#slDriftInt").addEventListener("change", (e) => {
    state.driftIntensity = parseFloat(e.target.value);
    rerun();
  });
  vc.querySelector("#selDriftWin").addEventListener("change", (e) => {
    state.driftWindow = parseInt(e.target.value, 10);
    rerun();
  });
  vc.querySelector("#btnDriftNat").addEventListener("click", () => {
    state.driftIntensity = 0;
    vc.querySelector("#slDriftInt").value = "0";
    rerun();
  });
  vc.querySelector("#btnDriftFull").addEventListener("click", () => {
    state.driftIntensity = 1;
    vc.querySelector("#slDriftInt").value = "1";
    rerun();
  });
  vc.querySelector("#selReport")?.addEventListener("change", (e) => {
    vc.querySelector("#evidentlyFrame").src = e.target.value;
  });
}

// ── 6. Shadow Inference Arena ────────────────────────────────────────────────
async function renderShadowArena() {
  if (!state.arenaFeatures) {
    const preset = await api("/api/arena/preset?preset=random");
    state.arenaFeatures = preset.features;
    state.arenaLabel = preset.label;
  }
  const histData = await api("/api/arena/history");
  state.arenaHistory = histData.history || [];

  const numKeys = Array.from({ length: 13 }, (_, i) => `I${i + 1}`);
  const catKeys = Array.from({ length: 10 }, (_, i) => `C${i + 1}`); // editable top 10, others kept intact

  const vc = setViewHtml(`
    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title"><span class="dot dot-emerald"></span>Live Shadow Inference Arena</h2>
          <p class="card-desc">Scores real MLflow <span class="text-cyan">@champion</span> (XGBoost) &amp; <span class="text-violet">@challenger</span> (PyTorch Embedding MLP) side-by-side in-process</p>
        </div>
        <div class="row">
          <button class="btn btn-sm" data-preset="random">🎲 Random Row</button>
          <button class="btn btn-sm btn-emerald" data-preset="positive">Click = 1</button>
          <button class="btn btn-sm" data-preset="negative">Click = 0</button>
          <button class="btn btn-sm btn-amber" data-preset="drift">⚠ Drift Row</button>
          <button class="btn btn-sm btn-primary" id="btnBurst">⚡ Stream 10</button>
        </div>
      </div>

      <div class="grid-3" style="align-items:center;">
        <div class="model-slot champ" style="text-align:center;">
          <div id="gaugeChamp"></div>
          <div class="row between" style="font-size:11.5px;">
            <span class="text-muted">Champion Latency</span>
            <span class="mono text-cyan" id="latChamp">—</span>
          </div>
        </div>

        <div class="col" style="align-items:center;text-align:center;padding:8px;">
          <div class="mini-metric-label">Shadow Delta |P(champ) − P(chall)|</div>
          <div class="kpi-value" style="font-size:32px;margin:2px 0;" id="arenaDiff">—</div>
          <div id="arenaAgreeBadge"><span class="badge badge-muted">Run a prediction</span></div>
          <div style="font-size:11.5px;color:var(--text-muted);" id="arenaLabelNote">Ground truth label: <strong class="mono">${state.arenaLabel != null ? state.arenaLabel : "—"}</strong></div>
          <button class="btn btn-primary" id="btnScoreOne" style="width:100%;max-width:220px;margin-top:6px;">▶ Score Feature Vector</button>
        </div>

        <div class="model-slot chall" style="text-align:center;">
          <div id="gaugeChall"></div>
          <div class="row between" style="font-size:11.5px;">
            <span class="text-muted">Challenger Latency</span>
            <span class="mono text-violet" id="latChall">—</span>
          </div>
        </div>
      </div>

      <div id="latencyRaceBox" style="margin-top:16px;"></div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h3 class="card-title">Editable Feature Vector</h3>
          <p class="card-desc">Tweak numeric (<span class="mono">I1–I13</span>) or categorical (<span class="mono">C1–C10</span>) features and re-score live</p>
        </div>
      </div>
      <div class="mini-metric-label" style="margin-bottom:6px;">Numeric Features (I1–I13)</div>
      <div class="arena-inputs" style="margin-bottom:14px;">
        ${numKeys
          .map(
            (k) => `<div class="field-box"><label>${k}</label><input type="number" step="any" data-feat="${k}" value="${esc(state.arenaFeatures[k] ?? 0)}" /></div>`
          )
          .join("")}
      </div>
      <div class="mini-metric-label" style="margin-bottom:6px;">Categorical Features (C1–C10 shown; C11–C26 preserved)</div>
      <div class="arena-inputs">
        ${catKeys
          .map(
            (k) => `<div class="field-box"><label>${k}</label><input type="text" data-feat="${k}" value="${esc(state.arenaFeatures[k] ?? "MISSING")}" /></div>`
          )
          .join("")}
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <div>
          <h3 class="card-title">Recent Shadow Battle Log</h3>
          <p class="card-desc" id="battleStats">—</p>
        </div>
      </div>
      <div class="table-wrap" id="battleTable"></div>
    </div>
  `);

  const paintPrediction = (res) => {
    state.arenaLast = res;
    renderGaugeArc(
      vc.querySelector("#gaugeChamp"),
      res?.champion?.prob ?? null,
      `@CHAMPION v${res?.champion?.version ?? state.overview.mlflow?.aliases?.champion?.version ?? "—"}`,
      "#22d3ee",
      res ? `Pred: ${res.champion.pred === 1 ? "CLICK" : "NO CLICK"}` : "XGBoost Sync"
    );
    renderGaugeArc(
      vc.querySelector("#gaugeChall"),
      res?.challenger?.prob ?? null,
      `@CHALLENGER v${res?.challenger?.version ?? state.overview.mlflow?.aliases?.challenger?.version ?? "—"}`,
      "#a78bfa",
      res ? `Pred: ${res.challenger.pred === 1 ? "CLICK" : "NO CLICK"}` : "PyTorch Shadow"
    );
    vc.querySelector("#latChamp").textContent = res ? `${res.champion.latency_ms.toFixed(2)} ms` : "—";
    vc.querySelector("#latChall").textContent = res?.challenger?.latency_ms != null ? `${res.challenger.latency_ms.toFixed(2)} ms` : "—";
    vc.querySelector("#arenaDiff").textContent = res?.abs_diff != null ? res.abs_diff.toFixed(4) : "—";
    vc.querySelector("#arenaAgreeBadge").innerHTML = !res
      ? `<span class="badge badge-muted">Ready to score</span>`
      : res.disagreed
      ? `<span class="badge badge-amber">⚠ DISAGREED (≥ ${res.disagreement_delta})</span>`
      : `<span class="badge badge-emerald">✓ ALIGNED</span>`;
    vc.querySelector("#arenaLabelNote").innerHTML = `Ground truth label: <strong class="mono">${res?.actual_label != null ? res.actual_label : state.arenaLabel ?? "—"}</strong>`;

    if (res) {
      const maxL = Math.max(res.champion.latency_ms, res.challenger.latency_ms || 0, 1);
      vc.querySelector("#latencyRaceBox").innerHTML = `
        <div class="col" style="gap:8px;padding-top:10px;border-top:1px solid var(--border);">
          <div class="legend">
            <span class="legend-item"><span class="legend-swatch" style="background:rgba(251,191,36,0.8)"></span>Preprocess ms</span>
            <span class="legend-item"><span class="legend-swatch" style="background:#22d3ee"></span>Champion Infer ms</span>
            <span class="legend-item"><span class="legend-swatch" style="background:#a78bfa"></span>Challenger Infer ms</span>
          </div>
          <div>
            <div class="row between" style="font-size:11px;margin-bottom:3px;"><span class="mono">Champion (prep ${res.champion.prep_ms.toFixed(2)} + infer ${res.champion.infer_ms.toFixed(2)})</span><span class="mono text-cyan">${res.champion.latency_ms.toFixed(2)} ms</span></div>
            <div class="latency-bar-track">
              <div class="latency-seg-prep" style="width:${(res.champion.prep_ms / maxL) * 100}%"></div>
              <div class="latency-seg-inf-c" style="width:${(res.champion.infer_ms / maxL) * 100}%"></div>
            </div>
          </div>
          ${
            res.challenger.latency_ms != null
              ? `<div>
                  <div class="row between" style="font-size:11px;margin-bottom:3px;"><span class="mono">Challenger (prep ${res.challenger.prep_ms.toFixed(2)} + infer ${res.challenger.infer_ms.toFixed(2)})</span><span class="mono text-violet">${res.challenger.latency_ms.toFixed(2)} ms</span></div>
                  <div class="latency-bar-track">
                    <div class="latency-seg-prep" style="width:${(res.challenger.prep_ms / maxL) * 100}%"></div>
                    <div class="latency-seg-inf-v" style="width:${(res.challenger.infer_ms / maxL) * 100}%"></div>
                  </div>
                </div>`
              : ""
          }
        </div>
      `;
    }
  };

  const paintHistory = () => {
    const h = state.arenaHistory;
    if (!h.length) {
      vc.querySelector("#battleStats").textContent = "No predictions scored yet in this session.";
      vc.querySelector("#battleTable").innerHTML = `<div class="empty-box">Click “Score Feature Vector” or “Stream 10” to run live shadow inference.</div>`;
      return;
    }
    const disagreePct = (h.filter((r) => r.disagreed).length / h.length) * 100;
    const avgC = h.reduce((a, r) => a + r.champion.latency_ms, 0) / h.length;
    vc.querySelector("#battleStats").textContent = `${h.length} scored • Disagreement rate: ${disagreePct.toFixed(1)}% • Avg Champion latency: ${avgC.toFixed(2)} ms`;
    vc.querySelector("#battleTable").innerHTML = `
      <table class="data-table">
        <thead><tr><th>Req ID</th><th>Source</th><th>Label</th><th>Champion</th><th>Challenger</th><th>|Diff|</th><th>Latency (C/Ch)</th><th>Status</th></tr></thead>
        <tbody>
          ${h
            .slice(0, 20)
            .map(
              (r) => `<tr>
                <td class="mono">${esc(r.request_id)}</td>
                <td><span class="badge badge-muted">${esc(r.source)}</span></td>
                <td class="mono">${r.actual_label ?? "—"}</td>
                <td class="mono text-cyan">${(r.champion.prob * 100).toFixed(2)}%</td>
                <td class="mono text-violet">${r.challenger.prob != null ? `${(r.challenger.prob * 100).toFixed(2)}%` : "—"}</td>
                <td class="mono">${r.abs_diff != null ? r.abs_diff.toFixed(4) : "—"}</td>
                <td class="mono">${r.champion.latency_ms.toFixed(1)} / ${r.challenger.latency_ms != null ? r.challenger.latency_ms.toFixed(1) : "—"} ms</td>
                <td><span class="badge ${r.disagreed ? "badge-amber" : "badge-emerald"}">${r.disagreed ? "DIFF" : "OK"}</span></td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  };

  paintPrediction(state.arenaLast);
  paintHistory();

  const collectFeatures = () => {
    vc.querySelectorAll("[data-feat]").forEach((inp) => {
      const k = inp.dataset.feat;
      state.arenaFeatures[k] = k.startsWith("I") ? parseFloat(inp.value || "0") : inp.value;
    });
  };

  const runScore = async (source = "manual") => {
    collectFeatures();
    const btn = vc.querySelector("#btnScoreOne");
    btn.disabled = true;
    btn.textContent = "Scoring models…";
    try {
      const res = await api("/api/arena/predict", {
        method: "POST",
        body: JSON.stringify({ features: state.arenaFeatures, label: state.arenaLabel, source }),
      });
      state.arenaHistory.unshift(res);
      paintPrediction(res);
      paintHistory();
    } catch (err) {
      toast(`Inference failed: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "▶ Score Feature Vector";
    }
  };

  vc.querySelector("#btnScoreOne").addEventListener("click", () => runScore("manual"));
  vc.querySelectorAll("[data-preset]").forEach((b) => {
    b.addEventListener("click", async () => {
      const p = await api(`/api/arena/preset?preset=${b.dataset.preset}`);
      state.arenaFeatures = p.features;
      state.arenaLabel = p.label;
      vc.querySelectorAll("[data-feat]").forEach((inp) => {
        inp.value = state.arenaFeatures[inp.dataset.feat] ?? "";
      });
      await runScore(`preset:${b.dataset.preset}`);
    });
  });
  vc.querySelector("#btnBurst").addEventListener("click", async () => {
    const b = vc.querySelector("#btnBurst");
    b.disabled = true;
    b.textContent = "Streaming…";
    try {
      const data = await api("/api/arena/burst?count=10&preset=random", { method: "POST" });
      for (const r of data.results) state.arenaHistory.unshift(r);
      paintPrediction(data.results[data.results.length - 1]);
      paintHistory();
      toast(`Streamed ${data.count} real shadow predictions!`, "success");
    } catch (err) {
      toast(`Burst failed: ${err.message}`, "error");
    } finally {
      b.disabled = false;
      b.textContent = "⚡ Stream 10";
    }
  });
}

// ── 7. Ops, Config & Diagnostics ─────────────────────────────────────────────
async function renderOpsConfig() {
  state.system = await api("/api/system");
  const sys = state.system;
  const ov = state.overview;

  const vc = setViewHtml(`
    <div class="grid-3">
      <div class="kpi-card" style="--kpi-accent:#34d399">
        <div class="kpi-label">MLflow SQLite</div>
        <div class="kpi-value" style="font-size:20px;">${ov.services.mlflow.connected ? "ONLINE" : "OFFLINE"}</div>
        <div class="kpi-meta mono">${esc(ov.services.mlflow.uri || "")}</div>
      </div>
      <div class="kpi-card" style="--kpi-accent:${ov.services.postgres.connected ? "#34d399" : "#fbbf24"}">
        <div class="kpi-label">PostgreSQL Telemetry</div>
        <div class="kpi-value" style="font-size:20px;">${ov.services.postgres.connected ? "CONNECTED" : "OFFLINE"}</div>
        <div class="kpi-meta">${ov.services.postgres.connected ? `${ov.services.postgres.prediction_logs_count} logs` : esc(ov.services.postgres.error || "unreachable")}</div>
      </div>
      <div class="kpi-card" style="--kpi-accent:${ov.services.fastapi.online ? "#34d399" : "#64748b"}">
        <div class="kpi-label">FastAPI Serving Router</div>
        <div class="kpi-value" style="font-size:20px;">${ov.services.fastapi.online ? "ONLINE" : "STANDBY"}</div>
        <div class="kpi-meta mono">${esc(ov.services.fastapi.url || "")}</div>
      </div>
    </div>

    <div class="grid-2-1">
      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Pipeline Action Deck</h2>
            <p class="card-desc">Launch whitelisted project commands directly and stream stdout/stderr live</p>
          </div>
        </div>
        <div class="grid-2">
          ${Object.entries(sys.actions)
            .map(
              ([id, spec]) => `
            <div class="model-slot" style="gap:6px;">
              <div class="row between">
                <strong style="color:#fff;font-size:13px;">${esc(spec.title)}</strong>
                <span class="badge badge-muted">${esc(spec.category)}</span>
              </div>
              <div style="font-size:11.5px;color:var(--text-muted);">${esc(spec.description)}</div>
              <button class="btn btn-sm btn-primary" data-action="${esc(id)}" style="align-self:flex-start;margin-top:4px;">▶ Run</button>
            </div>`
            )
            .join("")}
        </div>
      </div>

      <div class="card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Live Command Console</h2>
            <p class="card-desc" id="jobStatusLabel">Ready</p>
          </div>
          <select id="jobSelect" style="max-width:150px;"></select>
        </div>
        <div class="code-box" id="jobOutput" style="min-height:260px;max-height:310px;">Select an action on the left to run and inspect live output…</div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <h2 class="card-title">configs/params.yaml</h2>
          <span class="badge badge-cyan">Live Read</span>
        </div>
        <div class="code-box">${esc(JSON.stringify(sys.params, null, 2))}</div>
      </div>

      <div class="card">
        <div class="card-header">
          <h2 class="card-title">DVC Stage Lock (dvc.lock)</h2>
          <span class="badge badge-violet">Lineage</span>
        </div>
        <div class="code-box">${esc(JSON.stringify(sys.dvc_lock, null, 2))}</div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-header"><h2 class="card-title">Source Modules (src/)</h2></div>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>Module</th><th>Files</th><th>Total Lines</th></tr></thead>
            <tbody>
              ${sys.modules.map((m) => `<tr><td class="mono text-cyan" style="font-weight:700;">src/${esc(m.module)}</td><td class="mono">${m.files.length}</td><td class="mono">${m.total_lines}</td></tr>`).join("")}
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-header"><h2 class="card-title">Test Suite (tests/)</h2><span class="badge badge-emerald">${sys.tests.length} files</span></div>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>Test File</th><th>Lines</th></tr></thead>
            <tbody>
              ${sys.tests.map((t) => `<tr><td class="mono">${esc(t.name)}</td><td class="mono">${t.lines}</td></tr>`).join("")}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  `);

  const paintJobs = async () => {
    const jobs = await api("/api/actions/jobs");
    const sel = vc.querySelector("#jobSelect");
    if (!sel) return;
    if (!jobs.length) {
      sel.innerHTML = `<option value="">No jobs</option>`;
      return;
    }
    if (!state.activeJobId) state.activeJobId = jobs[0].job_id;
    sel.innerHTML = jobs
      .map((j) => `<option value="${j.job_id}" ${j.job_id === state.activeJobId ? "selected" : ""}>#${j.job_id} ${j.action_id} (${j.status})</option>`)
      .join("");
    const active = jobs.find((j) => j.job_id === state.activeJobId) || jobs[0];
    vc.querySelector("#jobStatusLabel").textContent = `${active.title} • ${active.status.toUpperCase()}`;
    vc.querySelector("#jobOutput").textContent = active.output || "(running… waiting for output)";
    if (active.status === "running") {
      clearTimeout(state.jobTimer);
      state.jobTimer = setTimeout(() => {
        if (state.view === "ops") paintJobs();
      }, 1200);
    }
  };

  vc.querySelector("#jobSelect").addEventListener("change", (e) => {
    state.activeJobId = e.target.value;
    paintJobs();
  });

  vc.querySelectorAll("[data-action]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        const job = await api("/api/actions/run", {
          method: "POST",
          body: JSON.stringify({ action_id: btn.dataset.action }),
        });
        state.activeJobId = job.job_id;
        toast(`Started ${job.title}`, "success");
        await paintJobs();
      } catch (err) {
        toast(`Failed: ${err.message}`, "error");
      }
    });
  });

  await paintJobs();
}

// ─── Command Palette (Ctrl+K) ────────────────────────────────────────────────
function getCmdkItems() {
  const items = Object.entries(VIEW_META).map(([k, v]) => ({
    label: v.title,
    hint: "View",
    run: () => navigate(k),
  }));
  for (let i = 1; i <= 13; i++) {
    items.push({ label: `Inspect feature I${i}`, hint: "Numeric", run: () => navigate("data", { feature: `I${i}` }) });
  }
  for (let i = 1; i <= 26; i++) {
    items.push({ label: `Inspect feature C${i}`, hint: "Categorical", run: () => navigate("data", { feature: `C${i}` }) });
  }
  items.push({ label: "Simulate Full Drift (100%)", hint: "Drift", run: () => { state.driftIntensity = 1.0; navigate("drift"); } });
  items.push({ label: "Reset Drift to Natural (0%)", hint: "Drift", run: () => { state.driftIntensity = 0.0; navigate("drift"); } });
  return items;
}

function openCmdk() {
  const modal = document.getElementById("cmdkModal");
  const inp = document.getElementById("cmdkInput");
  modal.classList.add("open");
  inp.value = "";
  renderCmdkList("");
  setTimeout(() => inp.focus(), 40);
}

function closeCmdk() {
  document.getElementById("cmdkModal").classList.remove("open");
}

function renderCmdkList(q) {
  const list = document.getElementById("cmdkResults");
  const needle = q.trim().toLowerCase();
  const matches = getCmdkItems()
    .filter((it) => !needle || it.label.toLowerCase().includes(needle) || it.hint.toLowerCase().includes(needle))
    .slice(0, 14);
  list.innerHTML = matches
    .map(
      (it, idx) => `<button class="cmdk-item" data-idx="${idx}"><span>${esc(it.label)}</span><span class="badge badge-muted">${esc(it.hint)}</span></button>`
    )
    .join("");
  list.querySelectorAll(".cmdk-item").forEach((b) => {
    b.addEventListener("click", () => {
      closeCmdk();
      matches[Number(b.dataset.idx)].run();
    });
  });
}

// ─── Bootstrap ───────────────────────────────────────────────────────────────
function init() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => navigate(btn.dataset.view));
  });
  document.getElementById("menuToggle")?.addEventListener("click", () => {
    document.getElementById("sidebar").classList.toggle("open");
  });
  document.getElementById("refreshBtn")?.addEventListener("click", async () => {
    state.overview = null;
    state.mlflow = null;
    await renderCurrentView();
    toast("Telemetry refreshed", "success");
  });
  document.getElementById("exportBtn")?.addEventListener("click", () => {
    const payload = { exported_at: new Date().toISOString(), overview: state.overview, mlflow: state.mlflow, drift_sim: state.driftSim };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `shadow-ml-snapshot-${Date.now()}.json`;
    a.click();
    toast("Exported JSON snapshot", "success");
  });
  document.getElementById("cmdkBtn")?.addEventListener("click", openCmdk);
  document.getElementById("cmdkModal")?.addEventListener("click", (e) => {
    if (e.target.id === "cmdkModal") closeCmdk();
  });
  document.getElementById("cmdkInput")?.addEventListener("input", (e) => renderCmdkList(e.target.value));

  window.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      openCmdk();
    } else if (e.key === "Escape") {
      closeCmdk();
    }
  });

  window.addEventListener("hashchange", () => {
    const h = window.location.hash.replace("#", "");
    if (VIEW_META[h] && h !== state.view) navigate(h);
  });

  const initial = window.location.hash.replace("#", "");
  state.view = VIEW_META[initial] ? initial : "overview";
  renderCurrentView();
}

init();
