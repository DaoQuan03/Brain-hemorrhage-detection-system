const LABEL_NAMES_VI = {
  any: "Bất kỳ xuất huyết (any)",
  epidural: "Ngoài màng cứng (epidural)",
  intraparenchymal: "Trong nhu mô (intraparenchymal)",
  intraventricular: "Trong não thất (intraventricular)",
  subarachnoid: "Dưới nhện (subarachnoid)",
  subdural: "Dưới màng cứng (subdural)",
};

let LABEL_THRESHOLDS = {
  any: 0.5,
  epidural: 0.5,
  intraparenchymal: 0.5,
  intraventricular: 0.5,
  subarachnoid: 0.5,
  subdural: 0.5,
};

const LABEL_ORDER = [
  "any",
  "epidural",
  "intraparenchymal",
  "intraventricular",
  "subarachnoid",
  "subdural",
];

let selectedFiles = [];
let lastResponse = null;
let currentSliceIndex = 0;
let gridFilterMode = "all"; // "all" | "suspicious"

const el = (id) => document.getElementById(id);

async function fetchHealth() {
  const statusPill = el("statusPill");
  const devicePill = el("devicePill");
  const modelPill = el("modelPill");

  try {
    const [hRes, mRes] = await Promise.all([fetch("/health"), fetch("/api/v1/models")]);
    const data = await hRes.json();
    if (mRes.ok) {
      const mData = await mRes.json();
      if (mData.recommended_thresholds && Object.keys(mData.recommended_thresholds).length) {
        LABEL_THRESHOLDS = { ...LABEL_THRESHOLDS, ...mData.recommended_thresholds };
      }
    }

    if (data.status === "ok" && data.model_loaded) {
      statusPill.textContent = "Sẵn sàng (OK)";
      statusPill.className = "pill pill-ok";
    } else {
      statusPill.textContent = "Chưa nạp model (Degraded)";
      statusPill.className = "pill pill-warn";
    }

    const gpuLabel = data.gpu_name ? `${data.device} (${data.gpu_name})` : data.device;
    devicePill.textContent = `Thiết bị: ${gpuLabel}`;
    modelPill.textContent = `Model: ${data.model_arch} (${data.model_version})`;
  } catch (err) {
    statusPill.textContent = "Mất kết nối máy chủ";
    statusPill.className = "pill pill-warn";
  }
}

function updateFileListUI() {
  const summary = el("fileSummary");
  const list = el("fileList");
  const countText = el("fileCountText");
  const runBtn = el("runBtn");

  if (!selectedFiles.length) {
    summary.classList.add("hidden");
    runBtn.disabled = true;
    return;
  }

  summary.classList.remove("hidden");
  runBtn.disabled = false;
  countText.textContent = `${selectedFiles.length} file DICOM đã chọn`;

  list.innerHTML = "";
  const maxShow = 60;
  selectedFiles.slice(0, maxShow).forEach((f, idx) => {
    const li = document.createElement("li");
    const kb = (f.size / 1024).toFixed(1);
    li.textContent = `${idx + 1}. ${f.name} (${kb} KB)`;
    list.appendChild(li);
  });
  if (selectedFiles.length > maxShow) {
    const li = document.createElement("li");
    li.textContent = `... và ${selectedFiles.length - maxShow} file khác`;
    list.appendChild(li);
  }
}

function addFiles(fileList, replace = false) {
  const incoming = Array.from(fileList || []).filter((f) => {
    const lower = f.name.toLowerCase();
    return lower.endsWith(".dcm") || !lower.includes(".");
  });
  if (!incoming.length) {
    showError("Không tìm thấy file .dcm nào trong lựa chọn vừa rồi.");
    return;
  }

  if (replace) {
    selectedFiles = incoming;
  } else {
    const existingKeys = new Set(selectedFiles.map((f) => `${f.name}_${f.size}`));
    incoming.forEach((f) => {
      const key = `${f.name}_${f.size}`;
      if (!existingKeys.has(key)) {
        selectedFiles.push(f);
        existingKeys.add(key);
      }
    });
  }
  updateFileListUI();
  hideError();
}

function showError(msg) {
  const box = el("errorBox");
  box.textContent = msg;
  box.classList.remove("hidden");
}

function hideError() {
  el("errorBox").classList.add("hidden");
}

function renderProbCards(container, probs) {
  container.innerHTML = "";
  const keys = LABEL_ORDER.filter((k) => k in probs);
  Object.keys(probs).forEach((k) => {
    if (!keys.includes(k)) keys.push(k);
  });

  keys.forEach((key) => {
    const val = Number(probs[key] || 0);
    const thr = LABEL_THRESHOLDS[key] ?? 0.5;
    const pct = (val * 100).toFixed(2);
    const level = val >= thr ? "high" : val >= thr * 0.5 ? "medium" : "low";
    const statusTag = val >= thr ? " • Nghi ngờ" : "";

    const item = document.createElement("div");
    item.className = `prob-item ${level === "high" ? "high" : ""}`;
    item.innerHTML = `
      <div class="prob-header">
        <span class="prob-label">${LABEL_NAMES_VI[key] || key}${statusTag}</span>
        <span class="prob-value">${pct}%</span>
      </div>
      <div class="prob-bar-bg">
        <div class="prob-bar-fill ${level}" style="width: ${Math.min(100, val * 100)}%"></div>
      </div>
    `;
    container.appendChild(item);
  });
}

function renderSummaryCard(data) {
  const card = el("summaryCard");
  const badge = el("summaryBadge");
  const stats = el("summaryStats");
  const note = el("summaryNote");

  const summary = data.case_summary || {};
  const nSusp = summary.n_suspicious_slices ?? 0;
  const nTotal = summary.n_total_slices ?? (data.slices || []).length;
  const caseTriggered = summary.triggered_labels || [];
  const isAlert = nSusp > 0 || caseTriggered.length > 0;

  card.className = `summary-card ${isAlert ? "alert-high" : "alert-ok"}`;
  badge.className = `summary-badge ${isAlert ? "high" : "ok"}`;
  badge.textContent = isAlert
    ? `⚠ CẦN BÁC SĨ KIỂM TRA (${nSusp}/${nTotal} lát nghi ngờ)`
    : `✓ CHƯA PHÁT HIỆN LÁT VƯỢT NGƯỠNG (0/${nTotal} lát)`;

  const zText = summary.z_range_mm
    ? `Vùng trục Z nghi ngờ: ${summary.z_range_mm[0]} → ${summary.z_range_mm[1]} mm`
    : `Tổng ${nTotal} lát cắt dọc trục Z`;
  stats.textContent = zText;
  note.textContent = summary.note_vi || "";
}

function renderZChart() {
  const wrap = el("zChartWrap");
  if (!lastResponse || !lastResponse.slices) {
    wrap.innerHTML = "";
    return;
  }

  wrap.innerHTML = "";
  const thrAny = LABEL_THRESHOLDS.any ?? 0.5;
  lastResponse.slices.forEach((sl, idx) => {
    const val = Number(sl.probs?.any || 0);
    const level = sl.is_suspicious || val >= thrAny ? "high" : val >= thrAny * 0.5 ? "medium" : "low";
    const hPct = Math.max(6, Math.round(val * 100));

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `z-bar-btn ${idx === currentSliceIndex ? "active" : ""}`;
    btn.title = `Lát #${idx + 1} (${sl.scan_image_id}) | Z=${sl.z_position} mm | any=${(val * 100).toFixed(1)}%`;
    btn.innerHTML = `
      <div class="z-bar-fill ${level}" style="height: ${hPct}%"></div>
      <span class="z-bar-lbl">${idx + 1}</span>
    `;
    btn.addEventListener("click", () => {
      switchTab("single");
      renderSlice(idx);
    });
    wrap.appendChild(btn);
  });
}

function renderSuspiciousList() {
  const wrap = el("suspiciousList");
  const countLabel = el("suspCountLabel");
  const nextSuspBtn = el("nextSuspBtn");

  const susp = lastResponse?.suspicious_slices || [];
  countLabel.textContent = String(susp.length);

  if (!susp.length) {
    nextSuspBtn.classList.add("hidden");
    wrap.innerHTML =
      '<div class="susp-empty">Không có lát cắt đơn lẻ nào vượt ngưỡng nguy cơ xuất huyết.</div>';
    return;
  }

  nextSuspBtn.classList.remove("hidden");
  wrap.innerHTML = "";
  susp.forEach((item) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `susp-card-btn ${item.slice_idx === currentSliceIndex ? "active" : ""}`;
    const subTxt = item.top_subtype ? ` • ${item.top_subtype}` : "";
    btn.innerHTML = `
      <strong>Lát #${item.slice_idx + 1}</strong> (any: ${(item.any_prob * 100).toFixed(1)}%${subTxt})<br/>
      <small>${item.scan_image_id} | Z=${item.z_position} mm</small>
    `;
    btn.addEventListener("click", () => {
      switchTab("single");
      renderSlice(item.slice_idx);
    });
    wrap.appendChild(btn);
  });
}

function renderCaseGrid() {
  const grid = el("caseGrid");
  const totalCount = el("gridTotalCount");
  const slices = lastResponse?.slices || [];
  totalCount.textContent = String(slices.length);

  const filtered =
    gridFilterMode === "suspicious" ? slices.filter((s) => s.is_suspicious) : slices;

  grid.innerHTML = "";
  if (!filtered.length) {
    grid.innerHTML =
      '<div class="susp-empty">Không có lát cắt nào khớp bộ lọc hiện tại.</div>';
    return;
  }

  const showCam = el("camToggle").checked;
  filtered.forEach((sl) => {
    const anyVal = Number(sl.probs?.any || 0);
    const imgSrc =
      showCam && sl.heatmap_base64 ? sl.heatmap_base64 : sl.preview_base64 || "";

    const tile = document.createElement("button");
    tile.type = "button";
    tile.className = `grid-tile ${sl.is_suspicious ? "suspect" : ""}`;
    tile.title = `Lát #${sl.slice_idx + 1} • ${sl.scan_image_id} • Z=${sl.z_position} mm`;
    tile.innerHTML = `
      ${
        imgSrc
          ? `<img src="${imgSrc}" alt="Lát #${sl.slice_idx + 1}" loading="lazy" />`
          : `<div class="ct-placeholder" style="height:120px">Không có ảnh</div>`
      }
      <div class="grid-tile-meta">
        <span>#${sl.slice_idx + 1} (Z=${sl.z_position})</span>
        <span class="grid-tile-pct ${sl.is_suspicious ? "high" : "ok"}">${(anyVal * 100).toFixed(0)}%${
      sl.is_suspicious ? " ⚠" : ""
    }</span>
      </div>
    `;
    tile.addEventListener("click", () => {
      switchTab("single");
      renderSlice(sl.slice_idx);
    });
    grid.appendChild(tile);
  });
}

function renderSlice(index) {
  if (!lastResponse || !lastResponse.slices || !lastResponse.slices.length) return;
  const slices = lastResponse.slices;
  const clamped = Math.max(0, Math.min(index, slices.length - 1));
  currentSliceIndex = clamped;
  const sl = slices[clamped];

  const slider = el("sliceSlider");
  slider.value = String(clamped);
  slider.disabled = slices.length <= 1;

  el("prevSliceBtn").disabled = clamped <= 0;
  el("nextSliceBtn").disabled = clamped >= slices.length - 1;
  el("sliderHint").textContent =
    slices.length <= 1
      ? "Chỉ có 1 lát cắt nên thanh trượt đang khóa."
      : `Có ${slices.length} lát cắt — kéo thanh trượt, bấm ◀/▶, lăn chuột trên ảnh CT hoặc phím ← →.`;

  el("sliceInfoBadge").textContent = `Lát cắt ${clamped + 1} / ${slices.length}${
    sl.is_suspicious ? "  ⚠ NGHI NGỜ XUẤT HUYẾT" : ""
  }`;
  el("sliceMetaList").innerHTML = `
    <span class="slice-meta-chip">scan_image_id: <strong>${sl.scan_image_id}</strong></span>
    <span class="slice-meta-chip">slice_idx: <strong>${sl.slice_idx}</strong></span>
    <span class="slice-meta-chip">z_position: <strong>${sl.z_position} mm</strong></span>
    ${
      sl.top_subtype
        ? `<span class="slice-meta-chip" style="border-color:rgba(239,68,68,0.6);color:#fecaca;">Nổi bật: <strong>${sl.top_subtype}</strong></span>`
        : ""
    }
  `;

  const img = el("slicePreviewImg");
  const placeholder = el("slicePreviewPlaceholder");
  const camCaption = el("camCaption");
  const useCam = el("camToggle").checked && Boolean(sl.heatmap_base64);

  const src = useCam ? sl.heatmap_base64 : sl.preview_base64;
  if (src) {
    img.src = src;
    img.classList.remove("hidden");
    placeholder.classList.add("hidden");
  } else {
    img.classList.add("hidden");
    placeholder.classList.remove("hidden");
  }

  if (useCam) {
    camCaption.classList.remove("hidden");
  } else {
    camCaption.classList.add("hidden");
  }

  renderProbCards(el("sliceProbsGrid"), sl.probs);
  renderZChart();
  renderSuspiciousList();
}

function switchTab(mode) {
  const isSingle = mode === "single";
  el("tabSingleBtn").classList.toggle("active", isSingle);
  el("tabGridBtn").classList.toggle("active", !isSingle);
  el("singleViewPane").classList.toggle("hidden", !isSingle);
  el("gridViewPane").classList.toggle("hidden", isSingle);
  if (!isSingle) {
    renderCaseGrid();
  }
}

function jumpToNextSuspicious() {
  const indices = lastResponse?.case_summary?.suspicious_slice_indices || [];
  if (!indices.length) return;
  const next = indices.find((idx) => idx > currentSliceIndex);
  const target = next !== undefined ? next : indices[0];
  switchTab("single");
  renderSlice(target);
}

function renderResults(data) {
  lastResponse = data;
  el("emptyState").classList.add("hidden");
  el("resultsContent").classList.remove("hidden");

  const metaBadge = el("inferenceMeta");
  metaBadge.textContent = `${data.n_slices} lát cắt • ${data.inference_ms} ms`;
  metaBadge.classList.remove("hidden");

  const warningsBox = el("warningsBox");
  if (data.warnings && data.warnings.length) {
    warningsBox.innerHTML = `<strong>Cảnh báo hệ thống:</strong><ul>${data.warnings
      .map((w) => `<li>${w}</li>`)
      .join("")}</ul>`;
    warningsBox.classList.remove("hidden");
  } else {
    warningsBox.classList.add("hidden");
  }

  renderSummaryCard(data);
  renderProbCards(el("caseScoresGrid"), data.case_scores || {});

  const slider = el("sliceSlider");
  slider.min = "0";
  slider.max = String(Math.max(0, (data.slices || []).length - 1));
  slider.step = "1";

  // Nhảy thẳng tới lát cắt nghi ngờ cao nhất của toàn ca
  const topIdx =
    typeof data.case_summary?.top_slice_idx === "number"
      ? data.case_summary.top_slice_idx
      : 0;
  renderSlice(topIdx);
  renderCaseGrid();

  // Ẩn base64 dài khi xem JSON hợp đồng thô
  const cleanJson = {
    ...data,
    slices: (data.slices || []).map(
      ({ preview_base64, heatmap_base64, ...rest }) => rest
    ),
  };
  el("rawJsonPre").textContent = JSON.stringify(cleanJson, null, 2);
}

async function runInference() {
  if (!selectedFiles.length) return;
  hideError();

  const caseId = el("caseIdInput").value.trim() || `c_${Date.now()}`;
  const apiKey = el("apiKeyInput").value.trim();

  const formData = new FormData();
  formData.append("case_id", caseId);
  const scanIds = selectedFiles.map((f, idx) => {
    const stem = f.name.replace(/\.[^/.]+$/, "");
    return stem || `s_${idx + 1}`;
  });
  formData.append("scan_image_ids", JSON.stringify(scanIds));
  selectedFiles.forEach((file) => {
    formData.append("files", file, file.name);
  });

  const headers = {};
  if (apiKey) headers["X-API-Key"] = apiKey;

  el("loadingBox").classList.remove("hidden");
  el("runBtn").disabled = true;

  try {
    const res = await fetch("/api/v1/predict?include_preview=true&include_heatmap=true", {
      method: "POST",
      headers,
      body: formData,
    });
    const data = await res.json();

    if (!res.ok || data.status === "error") {
      const errCode = data?.error?.code || `HTTP_${res.status}`;
      const errMsg = data?.error?.message || "Yêu cầu thất bại";
      const errSlice = data?.error?.scan_image_id ? ` (slice: ${data.error.scan_image_id})` : "";
      showError(`[${errCode}] ${errMsg}${errSlice}`);
      return;
    }

    renderResults(data);
  } catch (err) {
    showError(`Lỗi kết nối tới AI Server: ${err.message}`);
  } finally {
    el("loadingBox").classList.add("hidden");
    el("runBtn").disabled = selectedFiles.length === 0;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  fetchHealth();

  const savedKey = sessionStorage.getItem("pbl6_ai_api_key");
  if (savedKey) el("apiKeyInput").value = savedKey;
  el("apiKeyInput").addEventListener("input", (e) => {
    sessionStorage.setItem("pbl6_ai_api_key", e.target.value.trim());
  });

  const dropzone = el("dropzone");
  const fileInput = el("fileInput");
  const folderInput = el("folderInput");

  el("selectFilesBtn").addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  el("selectFolderBtn").addEventListener("click", (e) => {
    e.stopPropagation();
    folderInput.click();
  });
  dropzone.addEventListener("click", () => fileInput.click());

  fileInput.addEventListener("change", (e) => {
    addFiles(e.target.files, false);
    fileInput.value = "";
  });
  folderInput.addEventListener("change", (e) => {
    // Khi chọn cả thư mục 1 ca mới -> thay thế danh sách cũ luôn cho gọn
    addFiles(e.target.files, true);
    folderInput.value = "";
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    addFiles(e.dataTransfer.files, false);
  });

  el("clearFilesBtn").addEventListener("click", () => {
    selectedFiles = [];
    updateFileListUI();
  });

  el("runBtn").addEventListener("click", runInference);

  el("sliceSlider").addEventListener("input", (e) => renderSlice(Number(e.target.value)));
  el("prevSliceBtn").addEventListener("click", () => renderSlice(currentSliceIndex - 1));
  el("nextSliceBtn").addEventListener("click", () => renderSlice(currentSliceIndex + 1));
  el("nextSuspBtn").addEventListener("click", jumpToNextSuspicious);

  el("camToggle").addEventListener("change", () => {
    renderSlice(currentSliceIndex);
    renderCaseGrid();
  });

  el("tabSingleBtn").addEventListener("click", () => switchTab("single"));
  el("tabGridBtn").addEventListener("click", () => switchTab("grid"));

  el("filterAllBtn").addEventListener("click", () => {
    gridFilterMode = "all";
    el("filterAllBtn").classList.add("active-filter");
    el("filterSuspBtn").classList.remove("active-filter");
    renderCaseGrid();
  });
  el("filterSuspBtn").addEventListener("click", () => {
    gridFilterMode = "suspicious";
    el("filterSuspBtn").classList.add("active-filter");
    el("filterAllBtn").classList.remove("active-filter");
    renderCaseGrid();
  });

  el("ctViewerBox").addEventListener(
    "wheel",
    (e) => {
      if (!lastResponse || !lastResponse.slices || lastResponse.slices.length <= 1) return;
      e.preventDefault();
      renderSlice(currentSliceIndex + (e.deltaY > 0 ? 1 : -1));
    },
    { passive: false }
  );

  document.addEventListener("keydown", (e) => {
    if (!lastResponse || !lastResponse.slices || lastResponse.slices.length <= 1) return;
    if (["INPUT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    if (e.key === "ArrowLeft") renderSlice(currentSliceIndex - 1);
    if (e.key === "ArrowRight") renderSlice(currentSliceIndex + 1);
  });

  // Nhật ký kết nối Backend <-> AI Server
  let logTimer = null;
  async function loadServerLogs() {
    const statusText = el("logStatusText");
    const tbody = el("logTableBody");
    const apiKey = el("apiKeyInput").value.trim();
    const headers = apiKey ? { "X-API-Key": apiKey } : {};

    try {
      const res = await fetch("/api/v1/logs?limit=30", { headers });
      const data = await res.json();
      if (!res.ok) {
        statusText.textContent = `Lỗi tải log (${res.status}): ${data?.error?.message || "Kiểm tra X-API-Key"}`;
        return;
      }
      const rows = data.logs || [];
      statusText.textContent = `Hiển thị ${rows.length} request gần nhất`;
      if (!rows.length) {
        tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:#94a3b8;">Chưa có request nào.</td></tr>';
        return;
      }
      tbody.innerHTML = rows
        .map((r) => {
          const cls = r.outcome === "OK" ? "log-ok" : "log-err";
          const icon = r.outcome === "OK" ? "✓ OK" : "✕ LỖI";
          return `
            <tr>
              <td>${r.time_utc}</td>
              <td class="${cls}">${icon}</td>
              <td>${r.status_code}</td>
              <td><code>${r.method} ${r.path}</code></td>
              <td>${r.case_id || "-"}</td>
              <td>${r.duration_ms} ms</td>
              <td>${r.detail || "-"}</td>
            </tr>
          `;
        })
        .join("");
    } catch (err) {
      statusText.textContent = `Lỗi kết nối: ${err.message}`;
    }
  }

  el("refreshLogsBtn").addEventListener("click", loadServerLogs);
  el("logDrawer").addEventListener("toggle", (e) => {
    if (e.target.open) loadServerLogs();
  });
  el("autoRefreshLogs").addEventListener("change", (e) => {
    if (logTimer) {
      clearInterval(logTimer);
      logTimer = null;
    }
    if (e.target.checked) {
      loadServerLogs();
      logTimer = setInterval(loadServerLogs, 3000);
    }
  });
});
