"use strict";

const THRESHOLD_GY = 4.0;
const SCALE_MAX_GY = 8.0;

const state = {
  cohort: [],
  presets: [],
  benchmarks: [],
  models: [],
  modelId: "g3_gp",
  view: "axial",
  yaw: -0.58,
  pitch: 0.42,
  current: null,
  candidateDose: null,
  candidateSource: "none",
  activeImage: null,
  rxTimer: null,
};

const el = (id) => document.getElementById(id);
const fmt = (v, digits = 2) => (v == null || !Number.isFinite(v) ? "--" : Number(v).toFixed(digits));
const signedFmt = (v) => (v >= 0 ? `+${v.toFixed(2)}` : v.toFixed(2));

function showError(msg) {
  const bar = el("errorBar");
  if (!msg) {
    bar.hidden = true;
    bar.textContent = "";
    return;
  }
  bar.textContent = msg;
  bar.hidden = false;
}

function setupCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height));
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function evaluateLocal(doseGy, upperBoundGy) {
  const above4 = doseGy > THRESHOLD_GY;
  const aboveBound = doseGy > upperBoundGy;
  let summary;
  if (above4 && aboveBound) {
    summary = "Exceeds both the 4.00 Gy reference and the anatomy upper bound. Review contours, target coverage, and cochlea sparing in GammaPlan.";
  } else if (aboveBound) {
    summary = "At or below 4.00 Gy, yet above the historical upper bound for this anatomy. Prompts a second look at contours, coverage, and plan trade-offs.";
  } else if (above4) {
    summary = "Exceeds 4.00 Gy while within the historical range for this close anatomy. Continue clinical review of hearing priority and target coverage.";
  } else {
    summary = "At or below both references. Continue standard physicist and physician review in GammaPlan.";
  }
  return { above4, aboveBound, summary };
}

function updateVerdictUI() {
  const data = state.current;
  if (!data) return;
  const pred = data.prediction.expected_mean_gy;
  const ub = data.prediction.upper_bound_gy;
  const pct = (v) => `${Math.max(0, Math.min(100, (v / SCALE_MAX_GY) * 100))}%`;

  el("markerExpected").style.left = pct(pred);
  el("markerBound").style.left = pct(ub);

  const srcTextMap = {
    recorded_plan: "Recorded plan",
    rtdose: "Extracted from RTDOSE",
    manual: "Manual candidate input",
    none: "Pre-plan (no RTDOSE)",
  };
  el("candidateSourceLabel").textContent = srcTextMap[state.candidateSource] || state.candidateSource;

  const fixedCard = el("fixedRuleCard");
  const cochCard = el("cochlearRuleCard");
  const fill = el("doseFill");

  if (state.candidateDose == null || !Number.isFinite(state.candidateDose)) {
    el("candidateNumber").value = "";
    el("candidateSlider").value = "0";
    fill.style.width = "0%";
    fixedCard.dataset.tone = "neutral";
    cochCard.dataset.tone = "neutral";
    el("fixedRuleLabel").textContent = "Awaiting plan dose";
    el("fixedRuleDelta").textContent = "Threshold: 4.00 Gy";
    el("cochlearRuleLabel").textContent = "Awaiting plan dose";
    el("cochlearRuleDelta").textContent = `Bound: ${fmt(ub)} Gy`;
    el("verdictSummary").textContent = "Enter a candidate cochlear mean from GammaPlan to run post-plan QA.";
    drawCohort();
    return;
  }

  const d = Number(state.candidateDose);
  const clampedPct = Math.max(0, Math.min(100, (d / SCALE_MAX_GY) * 100));
  fill.style.width = `${clampedPct}%`;
  const ev = evaluateLocal(d, ub);

  if (ev.above4) fill.style.background = "#b91c1c";
  else if (ev.aboveBound) fill.style.background = "#b45309";
  else fill.style.background = "#1d4ed8";

  fixedCard.dataset.tone = ev.above4 ? "crimson" : "neutral";
  el("fixedRuleLabel").textContent = ev.above4 ? "EXCEEDS 4.00 Gy" : "NOT TRIGGERED";
  el("fixedRuleDelta").textContent = `${signedFmt(d - THRESHOLD_GY)} Gy vs 4.00 Gy`;

  cochCard.dataset.tone = ev.aboveBound ? (ev.above4 ? "crimson" : "amber") : "neutral";
  el("cochlearRuleLabel").textContent = ev.aboveBound ? "FLAG FOR SECOND LOOK" : "WITHIN ANATOMY BOUND";
  el("cochlearRuleDelta").textContent = `${signedFmt(d - ub)} Gy vs ${fmt(ub)} Gy bound`;

  el("verdictSummary").textContent = ev.summary;
  drawCohort();
}

function drawPolygon(ctx, pts, proj) {
  if (!pts.length) return;
  ctx.beginPath();
  pts.forEach((p, idx) => {
    const [x, y] = proj(p);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.closePath();
}

function drawAnatomy() {
  const canvas = el("anatomyCanvas");
  const prev = state.current?.preview;
  const empty = el("emptyPreview");
  if (!prev || !prev.available) {
    empty.hidden = false;
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    el("anatomyOverlayTop").textContent = "NO PREVIEW";
    el("anatomyOverlayBottom").textContent = "";
    return;
  }
  empty.hidden = true;
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.fillStyle = "#0f1722";
  ctx.fillRect(0, 0, w, h);

  if (state.view === "axial") {
    el("anatomyOverlayTop").textContent = `AXIAL T1 · SLICE ${prev.slice_index + 1}/${prev.slice_count}`;
    el("anatomyOverlayBottom").textContent = `Crop ${fmt(prev.crop_width_mm, 1)} mm square`;
    el("gapLegend").hidden = true;
    el("sliceInfo").textContent = `Zoomed tumor-cochlea field (${fmt(prev.crop_width_mm, 1)} mm)`;
    if (!state.activeImage || !state.activeImage.complete || !state.activeImage.naturalWidth) return;

    const side = Math.min(w - 12, h - 12);
    const ox = (w - side) / 2;
    const oy = (h - side) / 2;
    ctx.drawImage(state.activeImage, ox, oy, side, side);

    const drawSet = (loops, stroke, fill) => {
      ctx.strokeStyle = stroke;
      ctx.fillStyle = fill;
      ctx.lineWidth = 2;
      (loops || []).forEach((pts) => {
        drawPolygon(ctx, pts, ([a, b]) => [ox + (a / 100) * side, oy + (b / 100) * side]);
        ctx.fill();
        ctx.stroke();
      });
    };
    drawSet(prev.outlines?.tumor, "#60a5fa", "rgba(29, 78, 216, 0.25)");
    drawSet(prev.outlines?.cochlea, "#fbbf24", "rgba(245, 158, 11, 0.30)");

    // 10 mm scale bar
    const barPx = (10 / prev.crop_width_mm) * side;
    if (barPx > 12 && barPx < side * 0.6) {
      const bx = ox + 12;
      const by = oy + side - 14;
      ctx.strokeStyle = "#f1f5f9";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(bx, by);
      ctx.lineTo(bx + barPx, by);
      ctx.stroke();
      ctx.font = "600 11px ui-monospace, monospace";
      ctx.fillStyle = "#f1f5f9";
      ctx.fillText("10 mm", bx, by - 5);
    }
    return;
  }

  // 3D contour stack view
  el("anatomyOverlayTop").textContent = "3D CONTOUR STACK (CENTERED ON COCHLEA)";
  el("anatomyOverlayBottom").textContent = "Drag or use arrow keys to rotate";
  el("gapLegend").hidden = false;
  el("sliceInfo").textContent = `Shortest gap: ${fmt(state.current.min_dist_mm)} mm`;

  const allPts = [
    ...(prev.paths_mm?.tumor || []).flat(),
    ...(prev.paths_mm?.cochlea || []).flat(),
  ];
  let maxR = 10;
  allPts.forEach((p) => {
    const r = Math.hypot(p[0], p[1], p[2]);
    if (r > maxR) maxR = r;
  });
  const scale = Math.min(w, h) / (maxR * 2.55);
  const cy = Math.cos(state.yaw);
  const sy = Math.sin(state.yaw);
  const cp = Math.cos(state.pitch);
  const sp = Math.sin(state.pitch);
  const proj = ([x, y, z]) => {
    const rx = x * cy - y * sy;
    const ry = x * sy + y * cy;
    return [w / 2 + rx * scale, h / 2 - (z * cp + ry * sp) * scale];
  };

  const drawLoops = (loops, stroke, fill) => {
    ctx.strokeStyle = stroke;
    ctx.fillStyle = fill;
    ctx.lineWidth = 1.3;
    (loops || []).forEach((pts) => {
      drawPolygon(ctx, pts, proj);
      ctx.fill();
      ctx.stroke();
    });
  };
  drawLoops(prev.paths_mm?.tumor, "rgba(96, 165, 250, 0.9)", "rgba(29, 78, 216, 0.12)");
  drawLoops(prev.paths_mm?.cochlea, "rgba(251, 191, 36, 0.95)", "rgba(245, 158, 11, 0.2)");

  if (prev.gap_segment_mm && prev.gap_segment_mm.length === 2) {
    const [a, b] = prev.gap_segment_mm.map(proj);
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], b[1]);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = "#f8fafc";
    ctx.beginPath();
    ctx.arc(a[0], a[1], 3, 0, Math.PI * 2);
    ctx.arc(b[0], b[1], 3, 0, Math.PI * 2);
    ctx.fill();
  }

  const barPx = 5 * scale;
  ctx.fillStyle = "#cdd9e6";
  ctx.fillRect(14, h - 16, barPx, 2);
  ctx.font = "600 11px ui-monospace, monospace";
  ctx.fillText("5 mm", 14, h - 22);
}

function drawCohort() {
  const canvas = el("cohortCanvas");
  if (!state.cohort.length) return;
  const { ctx, w, h } = setupCanvas(canvas);
  const left = 36;
  const right = w - 16;
  const top = 12;
  const bottom = h - 26;

  const xs = state.cohort.map((r) => r.min_dist_mm);
  const xMin = Math.min(0, Math.floor(Math.min(...xs)));
  const xMax = Math.max(9, Math.ceil(Math.max(...xs)));
  const sx = (x) => left + ((x - xMin) / (xMax - xMin)) * (right - left);
  const sy = (y) => bottom - ((Math.min(SCALE_MAX_GY, Math.max(0, y)) / SCALE_MAX_GY) * (bottom - top));

  ctx.font = "11px ui-monospace, monospace";
  ctx.textAlign = "right";
  [0, 2, 4, 6, 8].forEach((y) => {
    ctx.strokeStyle = y === 4 ? "#b45309" : "#e6ecf3";
    ctx.setLineDash(y === 4 ? [5, 4] : []);
    ctx.beginPath();
    ctx.moveTo(left, sy(y));
    ctx.lineTo(right, sy(y));
    ctx.stroke();
    ctx.fillStyle = y === 4 ? "#b45309" : "#4b5a6d";
    ctx.fillText(String(y), left - 8, sy(y) + 4);
  });
  ctx.setLineDash([]);
  ctx.textAlign = "center";
  ctx.fillStyle = "#4b5a6d";
  for (let x = 0; x <= xMax; x += 2) ctx.fillText(String(x), sx(x), bottom + 16);
  ctx.textAlign = "left";
  ctx.fillText("Gy", 2, top + 4);
  ctx.textAlign = "right";
  ctx.fillText("mm gap", right, bottom + 16);

  // Cohort points
  ctx.fillStyle = "rgba(100, 116, 139, 0.45)";
  state.cohort.forEach((r) => {
    ctx.beginPath();
    ctx.arc(sx(r.min_dist_mm), sy(r.planned_dmean_gy), 2.8, 0, Math.PI * 2);
    ctx.fill();
  });

  if (!state.current) return;
  const twinIds = new Set((state.current.twins || []).map((t) => t.patient_id));
  (state.current.twins || []).forEach((t) => {
    ctx.fillStyle = "#0f766e";
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(sx(t.min_dist_mm), sy(t.planned_dmean_gy), 4.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  });

  // Active case vertical bracket: expected mean -> 80% upper bound
  const gx = sx(state.current.min_dist_mm);
  const yExp = sy(state.current.prediction.expected_mean_gy);
  const yUb = sy(state.current.prediction.upper_bound_gy);
  ctx.strokeStyle = "#1d4ed8";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.moveTo(gx, yExp);
  ctx.lineTo(gx, yUb);
  ctx.moveTo(gx - 6, yUb);
  ctx.lineTo(gx + 6, yUb);
  ctx.stroke();
  ctx.fillStyle = "#ffffff";
  ctx.beginPath();
  ctx.arc(gx, yExp, 4, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // Only plot candidate dose ring when a candidate dose exists
  if (state.candidateDose != null && Number.isFinite(state.candidateDose)) {
    const cy = sy(state.candidateDose);
    const over4 = state.candidateDose > THRESHOLD_GY;
    const overUb = state.candidateDose > state.current.prediction.upper_bound_gy;
    ctx.fillStyle = over4 ? "#b91c1c" : overUb ? "#b45309" : "#1d4ed8";
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(gx, cy, 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
}

function renderBenchmarks() {
  const maxMae = Math.max(...state.benchmarks.map((b) => b.mae_gy), 0.85);
  const box = el("benchList");
  box.innerHTML = "";
  state.benchmarks.forEach((b) => {
    const row = document.createElement("div");
    const isActive = b.id === state.modelId;
    row.className = `bench-row${isActive ? " is-live" : ""}`;
    row.innerHTML = `
      <span class="label">${b.label}${isActive ? " · active" : ""}</span>
      <div class="bench-bar-track"><div class="bench-bar-fill" style="width:${(b.mae_gy / maxMae) * 100}%"></div></div>
      <span class="val">${b.mae_gy.toFixed(4)}</span>
    `;
    box.appendChild(row);
  });
}

function renderFeatures(feats) {
  const tbody = el("featuresBody");
  tbody.innerHTML = "";
  Object.entries(feats || {}).forEach(([k, v]) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${k}</td><td>${Number(v).toFixed(4)}</td>`;
    tbody.appendChild(tr);
  });
}

function renderTwins(twins) {
  const bar = el("twinsBar");
  bar.innerHTML = `<span>3 nearest anatomical twins:</span>`;
  (twins || []).forEach((t) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "twin-btn";
    btn.textContent = `${t.patient_id} · ${t.min_dist_mm.toFixed(2)} mm · ${t.planned_dmean_gy.toFixed(2)} Gy`;
    btn.addEventListener("click", () => loadCohortCase(t.patient_id));
    bar.appendChild(btn);
  });
}

function applyPredictionResponse(data, preserveCandidate = false) {
  state.current = data;
  const activeModel = state.models.find((m) => m.id === data.model_id);
  const shortModel = activeModel ? activeModel.short_name : data.model_id;
  el("liveBadge").textContent = `Live · ${shortModel} · ${data.prediction.inference_ms.toFixed(2)} ms`;
  el("caseMeta").textContent = `${data.patient_id} · ${data.laterality} side${data.mr_slice_count ? ` · ${data.mr_slice_count} MR slices` : ""}`;
  el("sourcePill").textContent = data.source === "dicom_upload"
    ? (data.has_rtdose ? "Uploaded DICOM + RTDOSE" : "Uploaded DICOM (pre-plan)")
    : "Cohort case";
  el("provenanceLine").textContent = `${data.prediction.provenance.label} · ${data.prediction.inference_ms.toFixed(2)} ms${data.extract_ms ? ` · DICOM extract ${data.extract_ms} ms` : ""}`;

  el("rxInput").value = Number(data.rx_gy).toFixed(1).replace(/\.0$/, "");
  document.querySelectorAll(".chip[data-rx]").forEach((btn) => {
    btn.setAttribute("aria-pressed", String(Math.abs(Number(btn.dataset.rx) - data.rx_gy) < 1e-4));
  });
  el("minGapVal").textContent = fmt(data.min_dist_mm);
  el("tvVolVal").textContent = fmt(data.tv_vol_cc);

  el("predMeanVal").textContent = fmt(data.prediction.expected_mean_gy);
  el("upperBoundVal").textContent = fmt(data.prediction.upper_bound_gy);
  el("pGt4Val").textContent = `${(data.prediction.p_gt_4gy * 100).toFixed(1)}%`;

  const banner = el("prePlanBanner");
  if (data.prediction.pre_plan_above_4gy) {
    banner.dataset.tone = "amber";
    banner.textContent = "Upper bound above 4.00 Gy: tight anatomy. Discuss cochlear sparing priorities before planning.";
  } else {
    banner.dataset.tone = "neutral";
    banner.textContent = "Upper bound at or below 4.00 Gy: proceed with standard planning and review workflow.";
  }

  if (!preserveCandidate) {
    if (data.plan_evaluation) {
      state.candidateDose = data.plan_evaluation.candidate_dose_gy;
      state.candidateSource = data.candidate_source;
      el("candidateNumber").value = state.candidateDose.toFixed(2);
      el("candidateSlider").value = String(Math.min(SCALE_MAX_GY, state.candidateDose));
    } else {
      state.candidateDose = null;
      state.candidateSource = "none";
    }
  }

  el("resetCandidateBtn").disabled = data.recorded_dmean_gy == null && state.candidateDose == null;

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.setAttribute("aria-pressed", String(btn.dataset.patientId === data.patient_id && data.source === "cohort"));
  });
  if (data.source === "cohort") {
    el("caseSelect").value = data.patient_id;
  }

  renderFeatures(data.features);
  renderTwins(data.twins);
  renderBenchmarks();

  if (data.preview && data.preview.available && data.preview.image_data_url) {
    const img = new Image();
    img.onload = () => {
      state.activeImage = img;
      if (state.view === "axial") drawAnatomy();
    };
    img.src = data.preview.image_data_url;
  } else {
    state.activeImage = null;
    drawAnatomy();
  }
  if (state.view === "3d") drawAnatomy();
  updateVerdictUI();
}

async function loadCohortCase(patientId, rxOverride = null, preserveCandidate = false) {
  showError("");
  try {
    const body = {
      patient_id: patientId,
      model_id: state.modelId,
    };
    if (rxOverride != null) body.rx_gy = Number(rxOverride);
    if (preserveCandidate && state.candidateDose != null) {
      body.candidate_dose_gy = Number(state.candidateDose);
    }
    const resp = await fetch("/api/predict-case", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
    applyPredictionResponse(data, preserveCandidate);
  } catch (err) {
    showError(err.message || String(err));
  }
}

async function submitDicomUpload(ev) {
  ev.preventDefault();
  showError("");
  const fileInput = el("dicomFile");
  if (!fileInput.files || !fileInput.files.length) {
    showError("Choose a DICOM .zip file first.");
    return;
  }
  const status = el("uploadStatus");
  status.hidden = false;
  status.classList.remove("is-error");
  status.textContent = "Extracting v2 geometry from DICOM ZIP and running live inference...";
  el("uploadSubmit").disabled = true;
  try {
    const fd = new FormData();
    fd.append("file", fileInput.files[0]);
    fd.append("rx_gy", el("uploadRx").value);
    fd.append("model_id", state.modelId);
    const candRaw = el("uploadCandidate").value.trim();
    if (candRaw !== "") fd.append("candidate_dose_gy", candRaw);
    const resp = await fetch("/api/predict-dicom", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
    status.textContent = `Extracted ${data.mr_slice_count} MR slices in ${data.extract_ms} ms; inference took ${data.prediction.inference_ms.toFixed(2)} ms.`;
    applyPredictionResponse(data, false);
  } catch (err) {
    status.classList.add("is-error");
    status.textContent = err.message || String(err);
  } finally {
    el("uploadSubmit").disabled = false;
  }
}

function wireEvents() {
  el("modelSelect").addEventListener("change", () => {
    state.modelId = el("modelSelect").value;
    if (state.current?.source === "cohort") {
      const rxOvr = Math.abs(state.current.rx_gy - state.current.recorded_rx_gy) > 1e-4 ? state.current.rx_gy : null;
      loadCohortCase(state.current.patient_id, rxOvr, true);
    } else if (state.current?.source === "dicom_upload") {
      showError("Re-submit the DICOM ZIP to rerun live extraction with the newly selected model.");
    }
  });

  el("caseSelect").addEventListener("change", () => {
    loadCohortCase(el("caseSelect").value);
  });

  el("toggleUploadBtn").addEventListener("click", () => {
    const drawer = el("uploadDrawer");
    const open = drawer.hidden;
    drawer.hidden = !open;
    el("toggleUploadBtn").setAttribute("aria-expanded", String(open));
  });

  el("dicomFile").addEventListener("change", () => {
    const f = el("dicomFile").files?.[0];
    el("fileLabel").textContent = f ? `${f.name} (${(f.size / 1e6).toFixed(1)} MB)` : "Drop de-identified DICOM .zip here or click to browse";
  });

  const dz = el("dropzone");
  ["dragenter", "dragover"].forEach((t) => dz.addEventListener(t, (e) => {
    e.preventDefault();
    dz.classList.add("is-drag");
  }));
  ["dragleave", "drop"].forEach((t) => dz.addEventListener(t, (e) => {
    e.preventDefault();
    dz.classList.remove("is-drag");
  }));
  dz.addEventListener("drop", (e) => {
    const f = e.dataTransfer?.files?.[0];
    if (f) {
      const dt = new DataTransfer();
      dt.items.add(f);
      el("dicomFile").files = dt.files;
      el("fileLabel").textContent = `${f.name} (${(f.size / 1e6).toFixed(1)} MB)`;
    }
  });

  el("uploadForm").addEventListener("submit", submitDicomUpload);

  // Rx sensitivity controls
  const triggerRx = (val) => {
    const num = Number(val);
    if (!Number.isFinite(num) || num < 4 || num > 30) return;
    if (state.current?.source === "cohort") {
      const rxOvr = Math.abs(num - state.current.recorded_rx_gy) < 1e-4 ? null : num;
      loadCohortCase(state.current.patient_id, rxOvr, true);
    } else if (state.current?.source === "dicom_upload") {
      el("uploadRx").value = String(num);
      showError("To evaluate a different Rx on an uploaded DICOM, update Rx in the upload drawer and re-run extraction.");
    }
  };
  document.querySelectorAll(".chip[data-rx]").forEach((btn) => {
    btn.addEventListener("click", () => triggerRx(btn.dataset.rx));
  });
  el("rxInput").addEventListener("change", () => triggerRx(el("rxInput").value));

  // Candidate dose input & slider
  el("candidateSlider").addEventListener("input", () => {
    const v = Number(el("candidateSlider").value);
    state.candidateDose = v;
    state.candidateSource = "manual";
    el("candidateNumber").value = v.toFixed(2);
    updateVerdictUI();
  });
  el("candidateNumber").addEventListener("input", () => {
    const raw = el("candidateNumber").value.trim();
    if (raw === "") {
      state.candidateDose = null;
      state.candidateSource = "none";
      updateVerdictUI();
      return;
    }
    const v = Number(raw);
    if (!Number.isFinite(v)) return;
    state.candidateDose = Math.max(0, Math.min(30, v));
    state.candidateSource = "manual";
    el("candidateSlider").value = String(Math.min(SCALE_MAX_GY, state.candidateDose));
    updateVerdictUI();
  });
  el("resetCandidateBtn").addEventListener("click", () => {
    if (!state.current) return;
    if (state.current.recorded_dmean_gy != null) {
      state.candidateDose = state.current.recorded_dmean_gy;
      state.candidateSource = state.current.source === "dicom_upload" ? "rtdose" : "recorded_plan";
      el("candidateNumber").value = state.candidateDose.toFixed(2);
      el("candidateSlider").value = String(Math.min(SCALE_MAX_GY, state.candidateDose));
    } else {
      state.candidateDose = null;
      state.candidateSource = "none";
    }
    updateVerdictUI();
  });

  // View switch + 3D rotation
  const setView = (v) => {
    state.view = v;
    el("viewAxial").setAttribute("aria-pressed", String(v === "axial"));
    el("view3d").setAttribute("aria-pressed", String(v === "3d"));
    el("viewport").classList.toggle("is-3d", v === "3d");
    el("anatomyCanvas").tabIndex = v === "3d" ? 0 : -1;
    drawAnatomy();
  };
  el("viewAxial").addEventListener("click", () => setView("axial"));
  el("view3d").addEventListener("click", () => setView("3d"));

  const canvas = el("anatomyCanvas");
  let drag = null;
  canvas.addEventListener("pointerdown", (e) => {
    if (state.view !== "3d" || e.button !== 0) return;
    drag = { x: e.clientX, y: e.clientY };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!drag) return;
    state.yaw += (e.clientX - drag.x) * 0.012;
    state.pitch += (e.clientY - drag.y) * 0.012;
    drag = { x: e.clientX, y: e.clientY };
    drawAnatomy();
  });
  ["pointerup", "pointercancel", "lostpointercapture"].forEach((t) => {
    canvas.addEventListener(t, () => { drag = null; });
  });
  canvas.addEventListener("keydown", (e) => {
    if (state.view !== "3d") return;
    const step = { ArrowLeft: [-0.14, 0], ArrowRight: [0.14, 0], ArrowUp: [0, -0.14], ArrowDown: [0, 0.14] }[e.key];
    if (!step) return;
    e.preventDefault();
    state.yaw += step[0];
    state.pitch += step[1];
    drawAnatomy();
  });

  new ResizeObserver(() => {
    drawAnatomy();
    drawCohort();
  }).observe(document.querySelector("main"));
}

async function init() {
  wireEvents();
  try {
    const resp = await fetch("/api/cohort");
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
    state.cohort = data.cohort;
    state.presets = data.presets;
    state.benchmarks = data.benchmarks;
    state.models = data.models;

    const pGroup = el("presetGroup");
    pGroup.innerHTML = "";
    data.presets.forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-btn";
      btn.dataset.patientId = p.patient_id;
      btn.setAttribute("aria-pressed", String(p.patient_id === data.default_patient_id));
      btn.innerHTML = `<b>${p.patient_id}</b><span>${p.tag}</span>`;
      btn.addEventListener("click", () => loadCohortCase(p.patient_id));
      pGroup.appendChild(btn);
    });

    const sel = el("caseSelect");
    sel.innerHTML = "";
    data.cohort.forEach((r) => {
      const opt = document.createElement("option");
      opt.value = r.patient_id;
      opt.textContent = `${r.patient_id} (${r.min_dist_mm.toFixed(2)} mm · ${r.planned_dmean_gy.toFixed(2)} Gy)`;
      sel.appendChild(opt);
    });

    renderBenchmarks();
    await loadCohortCase(data.default_patient_id);
  } catch (err) {
    showError(`Failed to initialize CochleAR: ${err.message || err}`);
  }
}

init();
