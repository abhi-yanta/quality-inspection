const API = "";

async function fetchJSON(url, options) {
  const res = await fetch(API + url, options);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Request failed");
  }
  return res.json();
}

function formatTime(iso) {
  return new Date(iso + "Z").toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function showVerdict(result) {
  const verdict = document.getElementById("verdict");
  const preview = document.getElementById("preview-area");
  const defectList = document.getElementById("defect-list");

  preview.classList.remove("hidden");
  verdict.className = "verdict " + (result.passed ? "pass" : "reject");
  verdict.textContent = result.passed
    ? `PASS — Score ${(result.quality_score * 100).toFixed(0)}%`
    : `REJECT — Score ${(result.quality_score * 100).toFixed(0)}%`;

  defectList.innerHTML = "";
  if (result.defects.length === 0) {
    defectList.innerHTML = '<div class="defect-item"><span>No defects detected</span></div>';
  } else {
    result.defects.forEach((d) => {
      const el = document.createElement("div");
      el.className = "defect-item";
      el.innerHTML = `<span>${d.label}</span><span>${(d.confidence * 100).toFixed(0)}% · ${d.source}</span>`;
      defectList.appendChild(el);
    });
  }

  if (result.image_path) {
    const filename = result.image_path.split(/[/\\]/).pop();
    document.getElementById("preview-img").src = `/api/captures/${filename}`;
  }
}

async function inspectFile(file) {
  const dropZone = document.getElementById("drop-zone");
  dropZone.classList.add("loading");

  const form = new FormData();
  form.append("file", file);

  try {
    const result = await fetchJSON("/api/inspect", { method: "POST", body: form });
    showVerdict(result);
    await refreshDashboard();
  } catch (e) {
    alert("Inspection failed: " + e.message);
  } finally {
    dropZone.classList.remove("loading");
  }
}

async function inspectCamera() {
  const dropZone = document.getElementById("drop-zone");
  dropZone.classList.add("loading");
  try {
    const result = await fetchJSON("/api/inspect/camera", { method: "POST" });
    showVerdict(result);
    await refreshDashboard();
  } catch (e) {
    alert("Camera capture failed: " + e.message);
  } finally {
    dropZone.classList.remove("loading");
  }
}

function renderStats(data) {
  const s = data.summary;
  document.getElementById("stat-total").textContent = s.total_inspections;
  document.getElementById("stat-passed").textContent = s.passed;
  document.getElementById("stat-rejected").textContent = s.rejected;
  document.getElementById("stat-rate").textContent = s.pass_rate + "%";
  document.getElementById("stat-score").textContent = (s.avg_quality_score * 100).toFixed(1) + "%";
  document.getElementById("stat-latency").textContent = s.avg_latency_ms;

  const chart = document.getElementById("defect-chart");
  chart.innerHTML = "";
  const breakdown = data.defect_breakdown;
  const max = Math.max(...Object.values(breakdown), 1);

  if (Object.keys(breakdown).length === 0) {
    chart.innerHTML = '<p style="color:var(--muted);font-size:0.85rem">No defects recorded</p>';
    return;
  }

  for (const [label, count] of Object.entries(breakdown)) {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <span class="bar-label">${label}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${(count / max) * 100}%"></div></div>
      <span class="bar-count">${count}</span>`;
    chart.appendChild(row);
  }
}

function renderHistory(rows) {
  const tbody = document.getElementById("history-body");
  tbody.innerHTML = "";
  rows.forEach((r) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${formatTime(r.timestamp)}</td>
      <td><span class="badge ${r.passed ? "pass" : "reject"}">${r.passed ? "PASS" : "REJECT"}</span></td>
      <td>${(r.quality_score * 100).toFixed(0)}%</td>
      <td>${r.primary_defect || "—"}</td>
      <td>${r.processing_ms?.toFixed(0) || "—"} ms</td>`;
    tbody.appendChild(tr);
  });
}

function renderAlerts(alerts) {
  const list = document.getElementById("alerts-list");
  list.innerHTML = "";
  if (alerts.length === 0) {
    list.innerHTML = '<li class="empty">No active alerts</li>';
    return;
  }
  alerts.forEach((a) => {
    const li = document.createElement("li");
    li.textContent = a.message;
    list.appendChild(li);
  });
}

async function refreshDashboard() {
  const [health, stats, history, alerts] = await Promise.all([
    fetchJSON("/api/health"),
    fetchJSON("/api/stats"),
    fetchJSON("/api/inspections?limit=20"),
    fetchJSON("/api/alerts"),
  ]);

  document.getElementById("plant-info").textContent =
    `${health.plant} · ${health.line} · ${health.mode} mode`;
  document.getElementById("stat-mode").textContent = health.onnx_available
    ? health.mode + " (ONNX ready)"
    : health.mode + " (classical)";

  renderStats(stats);
  renderHistory(history);
  renderAlerts(alerts);
}

function initUpload() {
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");

  dropZone.addEventListener("click", (e) => {
    if (e.target.id !== "camera-btn") fileInput.click();
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files[0]) inspectFile(fileInput.files[0]);
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files[0]) inspectFile(e.dataTransfer.files[0]);
  });

  document.getElementById("camera-btn").addEventListener("click", (e) => {
    e.stopPropagation();
    inspectCamera();
  });
}

initUpload();
refreshDashboard();
setInterval(refreshDashboard, 15000);
