const state = {
  sessionId: null,
  sourceType: null, // "sample" | "upload"
  sampleId: null,
  uploadedFile: null,
  fileName: null,
  datasetInfo: null,
  targetColumn: null,
  targetValidated: false,
  testSize: 0.2,
  trainedData: null,
  edaLoaded: false,
  localHistory: JSON.parse(localStorage.getItem("epap_local_history") || "[]"),
};

const $ = (id) => document.getElementById(id);

function escapeHtml(value) {
  if (value === null || value === undefined) return "";
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function setStatus(text) {
  $("globalStatusBadge").textContent = text;
}

function showToast(message, kind = "success") {
  const el = $("toastBanner");
  el.textContent = message;
  el.className = `toast ${kind}`;
  el.classList.remove("hidden");
  setTimeout(() => el.classList.add("hidden"), 5500);
}

function recordLocalHistory(action, details) {
  state.localHistory.unshift({
    action,
    details,
    created_at: new Date().toISOString(),
  });
  state.localHistory = state.localHistory.slice(0, 30);
  localStorage.setItem("epap_local_history", JSON.stringify(state.localHistory));
}

async function rehydrateSessionIfNeeded() {
  if (!state.sourceType) return false;
  setStatus("Restoring serverless session...");
  let res;
  if (state.sourceType === "sample" && state.sampleId) {
    res = await fetch("/api/sessions/sample", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sample_id: state.sampleId }),
    });
  } else if (state.sourceType === "upload" && state.uploadedFile) {
    const fd = new FormData();
    fd.append("file", state.uploadedFile);
    res = await fetch("/api/sessions/upload", { method: "POST", body: fd });
  } else {
    return false;
  }

  if (!res.ok) return false;
  const data = await res.json();
  state.sessionId = data.session_id;

  if (state.targetValidated && state.targetColumn) {
    await fetch(`/api/sessions/${state.sessionId}/validate-target`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_column: state.targetColumn }),
    });
  }

  if (state.trainedData && state.targetColumn) {
    await fetch(`/api/sessions/${state.sessionId}/train`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target_column: state.targetColumn,
        test_size: state.testSize,
      }),
    });
  }
  return true;
}

async function apiFetch(urlBuilder, options = {}, allowRehydrate = true) {
  const url = typeof urlBuilder === "function" ? urlBuilder(state.sessionId) : urlBuilder;
  const res = await fetch(url, options);
  if (res.status === 404 && allowRehydrate) {
    let body = null;
    try {
      body = await res.clone().json();
    } catch (_) {}
    if (body && body.detail && body.detail.code === "session_not_found") {
      const ok = await rehydrateSessionIfNeeded();
      if (ok) {
        return apiFetch(urlBuilder, options, false);
      }
    }
  }
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const errBody = await res.json();
      msg = errBody.detail?.message || errBody.detail || msg;
    } catch (_) {}
    throw new Error(msg);
  }
  return res;
}

function renderTable(containerId, rows, highlightKey = null, highlightVal = null) {
  const wrap = $(containerId);
  if (!rows || rows.length === 0) {
    wrap.innerHTML = `<div class="muted small" style="padding:12px;">No records available.</div>`;
    return;
  }
  const cols = Object.keys(rows[0]);
  const thead = `<thead><tr>${cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr></thead>`;
  const tbody = `<tbody>${rows
    .map((r) => {
      const isBest = highlightKey && r[highlightKey] === highlightVal;
      return `<tr class="${isBest ? "best-row" : ""}">${cols
        .map((c) => `<td>${escapeHtml(r[c] ?? "")}</td>`)
        .join("")}</tr>`;
    })
    .join("")}</tbody>`;
  wrap.innerHTML = `<table>${thead}${tbody}</table>`;
}

function renderPlotly(divId, figJson, emptyMessage = "Chart not available.") {
  const el = $(divId);
  if (!figJson || !figJson.data) {
    if (el.data) {
      Plotly.purge(el);
    }
    el.innerHTML = `<div class="muted small" style="padding:20px;">${escapeHtml(emptyMessage)}</div>`;
    return;
  }
  if (!el.data) {
    el.innerHTML = "";
  }
  const layout = Object.assign(
    {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(11,16,32,0.5)",
      font: { color: "#eef2ff", size: 12 },
      margin: { t: 44, r: 20, b: 44, l: 55 },
    },
    figJson.layout || {}
  );
  layout.paper_bgcolor = "rgba(0,0,0,0)";
  layout.plot_bgcolor = "rgba(11,16,32,0.5)";
  layout.font = Object.assign({}, layout.font, { color: "#eef2ff" });
  Plotly.react(el, figJson.data, layout, { responsive: true, displayModeBar: false });
}

function updateSidebar() {
  if (!state.datasetInfo) return;
  $("sidebarDatasetEmpty").classList.add("hidden");
  $("sidebarDatasetInfo").classList.remove("hidden");
  $("sbFileName").textContent = state.fileName;
  $("sbRows").textContent = state.datasetInfo.n_rows.toLocaleString();
  $("sbCols").textContent = state.datasetInfo.n_columns;
  $("sbTarget").textContent = state.targetValidated ? state.targetColumn : "Not validated";
  $("sbTask").textContent = state.trainedData ? state.trainedData.task_type : "-";
  if (state.trainedData) {
    $("sbBestModel").textContent = `Best: ${state.trainedData.best_model_name}`;
    $("sbBestModel").classList.remove("hidden");
  } else {
    $("sbBestModel").classList.add("hidden");
  }
}

function applyLoadedDataset(data) {
  state.sessionId = data.session_id;
  state.fileName = data.file_name;
  state.datasetInfo = data.info;
  state.targetColumn = data.suggested_target;
  state.targetValidated = false;
  state.trainedData = null;
  state.edaLoaded = false;

  recordLocalHistory("dataset_upload", `Loaded '${data.file_name}' (${data.info.n_rows} rows, ${data.info.n_columns} cols)`);
  updateSidebar();

  // Tab 1: Upload summary
  $("uploadResultSection").classList.remove("hidden");
  $("kpiRows").textContent = data.info.n_rows.toLocaleString();
  $("kpiCols").textContent = data.info.n_columns;
  $("kpiMemory").textContent = data.info.memory_usage;
  $("kpiSplit").textContent = `${data.info.numeric_columns.length} / ${data.info.categorical_columns.length}`;
  renderTable("previewTableWrap", data.preview_rows);
  renderTable(
    "dtypesTableWrap",
    data.info.columns.map((c) => ({ Column: c, "Data Type": data.info.dtypes[c] }))
  );

  // Unlock validation, EDA, insights, chat, reports
  $("valEmptyGate").classList.add("hidden");
  $("valContent").classList.remove("hidden");
  $("edaEmptyGate").classList.add("hidden");
  $("edaContent").classList.remove("hidden");
  $("insightsEmptyGate").classList.add("hidden");
  $("insightsContent").classList.remove("hidden");
  $("chatEmptyGate").classList.add("hidden");
  $("chatContent").classList.remove("hidden");
  $("reportsEmptyGate").classList.add("hidden");
  $("reportsContent").classList.remove("hidden");

  // Reset downstream views until validated/trained
  $("trainEmptyGate").classList.remove("hidden");
  $("trainContent").classList.add("hidden");
  $("trainResultsPreview").classList.add("hidden");
  $("evalEmptyGate").classList.remove("hidden");
  $("evalContent").classList.add("hidden");
  $("explainEmptyGate").classList.remove("hidden");
  $("explainContent").classList.add("hidden");
  $("targetValidationMsg").classList.add("hidden");
  $("chatMessages").innerHTML = `<div class="chat-bubble assistant">Dataset <strong>${escapeHtml(
    data.file_name
  )}</strong> loaded. Ask me anything about its rows, columns, missing values, averages, or correlations!</div>`;

  // Populate Validation tables & Target select
  const val = data.validation;
  $("kpiDuplicates").textContent = val.duplicates.n_duplicates;
  $("kpiDuplicatesPct").textContent = `${val.duplicates.percent_duplicates}%`;
  renderTable("missingTableWrap", val.missing_values);
  renderTable("outliersTableWrap", val.outliers);
  renderTable("cardinalityTableWrap", val.dtype_summary);

  const targetSel = $("targetColumnSelect");
  targetSel.innerHTML = data.info.columns
    .map(
      (c) =>
        `<option value="${escapeHtml(c)}" ${
          c === data.suggested_target ? "selected" : ""
        }>${escapeHtml(c)}</option>`
    )
    .join("");

  // Populate EDA selectors
  populateSelect("edaDistCol", data.info.numeric_columns);
  populateSelect("edaBoxCol", data.info.numeric_columns);
  populateSelect("edaGroupCol", ["None", ...data.info.categorical_columns]);
  populateSelect("edaCatCol", data.info.categorical_columns);

  setStatus(`Loaded: ${data.file_name}`);
  showToast(`Loaded '${data.file_name}' (${data.info.n_rows} rows). Validate a target column in Tab 2 to train models.`);
}

function populateSelect(id, options, selectedValue = null) {
  const el = $(id);
  if (!options || options.length === 0) {
    el.innerHTML = `<option value="">None</option>`;
    return;
  }
  el.innerHTML = options
    .map(
      (o) =>
        `<option value="${escapeHtml(o)}" ${
          o === selectedValue ? "selected" : ""
        }>${escapeHtml(o)}</option>`
    )
    .join("");
}

async function handleFileUpload(file) {
  if (!file) return;
  try {
    setStatus("Uploading dataset...");
    state.sourceType = "upload";
    state.sampleId = null;
    state.uploadedFile = file;
    const fd = new FormData();
    fd.append("file", file);
    const res = await apiFetch("/api/sessions/upload", { method: "POST", body: fd }, false);
    const data = await res.json();
    applyLoadedDataset(data);
  } catch (err) {
    setStatus("Upload failed");
    showToast(err.message, "error");
  }
}

async function loadSample(sampleId) {
  try {
    setStatus("Loading sample dataset...");
    state.sourceType = "sample";
    state.sampleId = sampleId;
    state.uploadedFile = null;
    const res = await apiFetch(
      "/api/sessions/sample",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample_id: sampleId }),
      },
      false
    );
    const data = await res.json();
    applyLoadedDataset(data);
  } catch (err) {
    setStatus("Sample load failed");
    showToast(err.message, "error");
  }
}

async function validateTarget() {
  if (!state.sessionId) return;
  const col = $("targetColumnSelect").value;
  try {
    setStatus("Validating target...");
    const res = await apiFetch((sid) => `/api/sessions/${sid}/validate-target`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_column: col }),
    });
    const data = await res.json();
    const fb = $("targetValidationMsg");
    fb.textContent = data.message;
    fb.className = `inline-feedback ${data.valid ? "ok" : "err"}`;
    fb.classList.remove("hidden");

    if (data.valid) {
      state.targetColumn = col;
      state.targetValidated = true;
      $("trainEmptyGate").classList.add("hidden");
      $("trainContent").classList.remove("hidden");
      $("trainTargetBadge").textContent = col;
      updateSidebar();
      setStatus(`Target '${col}' validated`);
    } else {
      setStatus("Invalid target column");
    }
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function loadEDA() {
  if (!state.sessionId) return;
  try {
    setStatus("Computing EDA...");
    const params = new URLSearchParams();
    if ($("edaDistCol").value) params.set("dist_col", $("edaDistCol").value);
    if ($("edaBoxCol").value) params.set("box_col", $("edaBoxCol").value);
    const grp = $("edaGroupCol").value;
    if (grp && grp !== "None") params.set("group_by", grp);
    if ($("edaCatCol").value) params.set("cat_col", $("edaCatCol").value);

    const res = await apiFetch((sid) => `/api/sessions/${sid}/eda?${params.toString()}`);
    const data = await res.json();
    state.edaLoaded = true;

    $("edaInsightsList").innerHTML = data.top_insights
      .map((item) => `<li>${escapeHtml(item)}</li>`)
      .join("");
    renderTable("edaSummaryTableWrap", data.summary_statistics);
    renderPlotly("corrHeatmapChart", data.correlation_heatmap, "Need at least 2 numeric columns.");
    renderPlotly("distChart", data.distribution_chart, "No numeric columns found.");
    renderPlotly("boxChart", data.boxplot_chart, "No numeric columns found.");
    renderPlotly("valueCountsChart", data.value_counts_chart, "No categorical columns found.");
    setStatus("EDA ready");
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function trainModels() {
  if (!state.sessionId || !state.targetValidated) return;
  const btn = $("trainBtn");
  const statusEl = $("trainStatusMsg");
  btn.disabled = true;
  statusEl.textContent = "Preprocessing & training 6 ML models (this may take a few seconds)...";
  statusEl.className = "inline-feedback";
  statusEl.classList.remove("hidden");
  setStatus("Training 6 ML models...");

  try {
    const res = await apiFetch((sid) => `/api/sessions/${sid}/train`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target_column: state.targetColumn,
        test_size: state.testSize,
      }),
    });
    const data = await res.json();
    state.trainedData = data;
    recordLocalHistory(
      "model_training",
      `Trained ${data.model_names.length} ${data.task_type} models on '${state.fileName}'; best=${data.best_model_name}`
    );

    updateSidebar();
    statusEl.textContent = `Training complete! Best model: ${data.best_model_name}`;
    statusEl.className = "inline-feedback ok";

    $("trainResultsPreview").classList.remove("hidden");
    $("kpiTaskType").textContent = data.task_type;
    $("kpiBestModel").textContent = data.best_model_name;
    $("kpiSplitRows").textContent = `${data.train_rows} / ${data.test_rows}`;
    renderTable("trainResultsTableWrap", data.results, "Model", data.best_model_name);

    // Populate Evaluation & Predict tab
    $("evalEmptyGate").classList.add("hidden");
    $("evalContent").classList.remove("hidden");
    $("evalBestBadge").textContent = `Best: ${data.best_model_name}`;
    renderTable("evalTableWrap", data.results, "Model", data.best_model_name);

    const primaryMetric = data.task_type === "classification" ? "F1 Score" : "R2 Score";
    const barFig = {
      data: [
        {
          type: "bar",
          x: data.results.map((r) => r.Model),
          y: data.results.map((r) => r[primaryMetric]),
          marker: {
            color: data.results.map((r) =>
              r.Model === data.best_model_name ? "#10b981" : "#6366f1"
            ),
          },
        },
      ],
      layout: { title: `${primaryMetric} by Model` },
    };
    renderPlotly("metricBarChart", barFig);

    if (data.task_type === "classification") {
      $("cmCard").classList.remove("hidden");
      populateSelect("cmModelSelect", data.model_names, data.best_model_name);
      renderPlotly("cmChart", data.confusion_matrix);
    } else {
      $("cmCard").classList.add("hidden");
    }

    populateSelect("predictModelSelect", data.model_names, data.best_model_name);
    buildPredictionForm(data.feature_schema);

    // Populate Explainability tab
    $("explainEmptyGate").classList.add("hidden");
    $("explainContent").classList.remove("hidden");
    populateSelect("explainModelSelect", data.model_names, data.best_model_name);
    $("explainRowIdx").max = Math.max(0, data.test_rows - 1);

    // Update Insights tab
    renderInsights(data.insights);

    setStatus(`Trained: ${data.best_model_name}`);
    showToast(`All 6 models trained. Best model: ${data.best_model_name}`);
  } catch (err) {
    statusEl.textContent = err.message;
    statusEl.className = "inline-feedback err";
    setStatus("Training failed");
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
  }
}

function buildPredictionForm(schema) {
  const form = $("predictForm");
  form.innerHTML = schema
    .map((f) => {
      if (f.type === "numeric") {
        return `<div>
          <label class="field-label">${escapeHtml(f.name)}</label>
          <input type="number" step="any" class="text-input" name="${escapeHtml(f.name)}" value="${escapeHtml(f.default)}" style="width:100%;" />
        </div>`;
      }
      const opts = (f.choices || [])
        .map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`)
        .join("");
      return `<div>
        <label class="field-label">${escapeHtml(f.name)}</label>
        <select class="select-input" name="${escapeHtml(f.name)}" style="width:100%;">${opts}</select>
      </div>`;
    })
    .join("");
  $("predictOutput").classList.add("hidden");
}

async function runSinglePrediction() {
  if (!state.sessionId || !state.trainedData) return;
  const form = $("predictForm");
  const features = {};
  for (const el of form.elements) {
    if (el.name) features[el.name] = el.value;
  }
  try {
    const res = await apiFetch((sid) => `/api/sessions/${sid}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model_name: $("predictModelSelect").value,
        features,
      }),
    });
    const data = await res.json();
    let html = `Prediction (${escapeHtml(data.model_name)}): <strong>${escapeHtml(
      data.prediction
    )}</strong>`;
    if (data.probabilities) {
      const probs = data.probabilities
        .map((p) => `${escapeHtml(p.label)}: ${(p.probability * 100).toFixed(1)}%`)
        .join(" · ");
      html += ` <span class="muted small">(${probs})</span>`;
    }
    const out = $("predictOutput");
    out.innerHTML = html;
    out.classList.remove("hidden");
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function updateConfusionMatrix() {
  if (!state.sessionId || !state.trainedData) return;
  try {
    const res = await apiFetch((sid) => `/api/sessions/${sid}/confusion-matrix`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_name: $("cmModelSelect").value }),
    });
    const data = await res.json();
    renderPlotly("cmChart", data.chart);
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function runExplainability(includeSingleRow = false) {
  if (!state.sessionId || !state.trainedData) return;
  const btn = $("runExplainBtn");
  btn.disabled = true;
  setStatus("Computing feature importance & SHAP...");
  $("explainErrorMsg").classList.add("hidden");

  try {
    const payload = {
      model_name: $("explainModelSelect").value,
      compute_shap: true,
      row_idx: includeSingleRow ? Number($("explainRowIdx").value || 0) : null,
    };
    const res = await apiFetch((sid) => `/api/sessions/${sid}/explain`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    renderPlotly(
      "fiChart",
      data.feature_importance_chart,
      "This model does not expose native feature importance."
    );
    renderTable("fiTableWrap", data.feature_importance);
    renderPlotly(
      "shapChart",
      data.shap_summary_chart,
      data.shap_error || "SHAP summary unavailable."
    );

    if (data.shap_error || data.single_error) {
      $("explainErrorMsg").textContent = data.shap_error || data.single_error;
      $("explainErrorMsg").className = "inline-feedback err";
      $("explainErrorMsg").classList.remove("hidden");
    }

    if (data.single_explanation) {
      renderTable("singleExplainTableWrap", data.single_explanation);
    }
    setStatus("Explainability ready");
  } catch (err) {
    showToast(err.message, "error");
    setStatus("Explainability failed");
  } finally {
    btn.disabled = false;
  }
}

function renderInsights(insightsData) {
  $("insightDatasetList").innerHTML = (insightsData.dataset_insights || [])
    .map((x) => `<li>${escapeHtml(x)}</li>`)
    .join("");
  $("insightModelList").innerHTML = (insightsData.model_insights || [])
    .map((x) => `<li>${escapeHtml(x)}</li>`)
    .join("");
  const risks = insightsData.risk_opportunity_insights || [];
  if (risks.length) {
    $("insightRiskList").innerHTML = risks.map((x) => `<li>${escapeHtml(x)}</li>`).join("");
  } else if (state.trainedData) {
    $("insightRiskList").innerHTML = `<li class="muted">No significant class imbalance (&gt;80%) or missing-data (&gt;10%) risks detected for this target.</li>`;
  } else {
    $("insightRiskList").innerHTML = `<li class="muted">Select a target column and train models to generate risk &amp; opportunity insights.</li>`;
  }
}

async function loadInsights() {
  if (!state.sessionId) return;
  try {
    const res = await apiFetch((sid) => `/api/sessions/${sid}/insights`);
    const data = await res.json();
    renderInsights(data);
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function sendChatQuestion(question) {
  if (!state.sessionId || !question.trim()) return;
  const chatBox = $("chatMessages");
  chatBox.insertAdjacentHTML(
    "beforeend",
    `<div class="chat-bubble user">${escapeHtml(question)}</div>`
  );
  chatBox.scrollTop = chatBox.scrollHeight;

  try {
    const res = await apiFetch((sid) => `/api/sessions/${sid}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await res.json();
    const formatted = escapeHtml(data.answer).replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
    chatBox.insertAdjacentHTML(
      "beforeend",
      `<div class="chat-bubble assistant">${formatted}</div>`
    );
    chatBox.scrollTop = chatBox.scrollHeight;
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function triggerDownload(endpointBuilder, defaultFilename) {
  if (!state.sessionId) return;
  try {
    setStatus(`Preparing ${defaultFilename}...`);
    const res = await apiFetch(endpointBuilder);
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = defaultFilename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    setStatus("Download complete");
  } catch (err) {
    setStatus("Download failed");
    showToast(err.message, "error");
  }
}

async function loadHistory(selectedDatasetId = null) {
  try {
    const qs = selectedDatasetId ? `?dataset_id=${selectedDatasetId}` : "";
    const res = await fetch(`/api/history${qs}`);
    const data = await res.json();

    renderTable("historyDatasetsWrap", data.datasets);
    renderTable("historyModelsWrap", data.model_results);

    const dsSelect = $("historyDatasetSelect");
    if (data.datasets && data.datasets.length > 0) {
      dsSelect.innerHTML = data.datasets
        .map(
          (d) =>
            `<option value="${d.id}" ${
              d.id === data.selected_dataset_id ? "selected" : ""
            }>${escapeHtml(d.file_name)} (id=${d.id})</option>`
        )
        .join("");
    } else {
      dsSelect.innerHTML = `<option value="">No datasets yet</option>`;
    }

    const mergedLog =
      data.history && data.history.length > 0 ? data.history : state.localHistory;
    renderTable("historyLogWrap", mergedLog);
  } catch (err) {
    showToast(err.message, "error");
  }
}

// ---------------------------------------------------------------------------
// Wire UI events
// ---------------------------------------------------------------------------
document.addEventListener("DOMContentLoaded", () => {
  // Tab switching
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetTab = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${targetTab}`).classList.add("active");

      if (targetTab === "eda" && state.sessionId && !state.edaLoaded) {
        loadEDA();
      } else if (targetTab === "insights" && state.sessionId) {
        loadInsights();
      } else if (targetTab === "history") {
        loadHistory();
      }
    });
  });

  // Upload zone
  const zone = $("uploadZone");
  const fileInput = $("fileInput");
  zone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => handleFileUpload(e.target.files[0]));
  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("dragover");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) {
      handleFileUpload(e.dataTransfer.files[0]);
    }
  });

  // Sample dataset buttons
  document.querySelectorAll("[data-sample]").forEach((btn) => {
    btn.addEventListener("click", () => loadSample(btn.dataset.sample));
  });

  // Validation & Training
  $("validateTargetBtn").addEventListener("click", validateTarget);
  $("testSizeSlider").addEventListener("input", (e) => {
    state.testSize = parseFloat(e.target.value);
    $("testSizeValue").textContent = `${Math.round(state.testSize * 100)}%`;
  });
  $("trainBtn").addEventListener("click", trainModels);

  // EDA selectors
  ["edaDistCol", "edaBoxCol", "edaGroupCol", "edaCatCol"].forEach((id) => {
    $(id).addEventListener("change", loadEDA);
  });

  // Evaluation & Prediction
  $("cmModelSelect").addEventListener("change", updateConfusionMatrix);
  $("predictBtn").addEventListener("click", runSinglePrediction);

  // Explainability
  $("runExplainBtn").addEventListener("click", () => runExplainability(false));
  $("explainSingleBtn").addEventListener("click", () => runExplainability(true));

  // Chat
  $("chatForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = $("chatInput");
    const q = input.value;
    input.value = "";
    sendChatQuestion(q);
  });
  document.querySelectorAll(".chip[data-q]").forEach((chip) => {
    chip.addEventListener("click", () => sendChatQuestion(chip.dataset.q));
  });

  // Reports
  $("dlCleanedBtn").addEventListener("click", () =>
    triggerDownload((sid) => `/api/sessions/${sid}/reports/cleaned-csv`, "cleaned_dataset.csv")
  );
  $("dlResultsBtn").addEventListener("click", () =>
    triggerDownload((sid) => `/api/sessions/${sid}/reports/model-results-csv`, "model_results.csv")
  );
  $("dlPdfBtn").addEventListener("click", () =>
    triggerDownload((sid) => `/api/sessions/${sid}/reports/pdf`, "analytics_report.pdf")
  );

  // History
  $("refreshHistoryBtn").addEventListener("click", () => loadHistory());
  $("historyDatasetSelect").addEventListener("change", (e) => {
    if (e.target.value) loadHistory(e.target.value);
  });
});
