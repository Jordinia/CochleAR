"use strict";

const THRESHOLD_GY = 4.0;
const SCALE_MAX_GY = 8.0;

const state = {
  cohort: [],
  models: [],
  modelId: "g3_gp",
  view: "axial",
  yaw: -0.58,
  pitch: 0.42,
  current: null,
  candidateDose: null,
  candidateSource: "none",
  activeImage: null,
  activeDoseImage: null,
  unetAvailable: false,
  upload: null,
};

const el = (id) => document.getElementById(id);
const fmt = (v, digits = 2) => (v == null || !Number.isFinite(v) ? "--" : Number(v).toFixed(digits));
const tokens = getComputedStyle(document.documentElement);
const color = (key) => tokens.getPropertyValue("--" + key).trim();
const plotFont = "14px " + tokens.getPropertyValue("--font-body");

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

function showDifference(id, dose, reference) {
  const target = el(id);
  target.classList.toggle("above", dose != null && dose > reference && id !== "meanDelta");
  if (dose == null) {
    target.textContent = "–";
    return;
  }
  const diff = dose - reference;
  const magnitude = Math.abs(diff) < 0.005 ? "<0.01" : fmt(Math.abs(diff));
  target.textContent = diff === 0 ? "Equal" : magnitude + " Gy " + (diff > 0 ? "above" : "below");
}

function positionDoseLabels(mean, bound, dose, limit) {
  const area = document.querySelector(".dose-labels");
  const scaleWidth = area.clientWidth;
  const labels = [
    ["expectedDoseLabel", mean],
    ["upperDoseLabel", bound],
    ["candidateDoseLabel", dose],
  ].map(([id, value]) => [el(id), value]);

  for (const [label, value] of labels) {
    label.hidden = value == null;
    if (!label.hidden) label.textContent = fmt(value) + " Gy";
  }
  const visible = labels.filter(([, value]) => value != null).sort((a, b) => a[1] - b[1]);
  const labelWidth = visible[0][0].offsetWidth;
  const spacing = labelWidth + 4;
  let nextLeft = 0;
  // Leave room to the right for later labels so crowded doses stay in order.
  visible.forEach(([label, value], index) => {
    const anchor = scaleWidth * value / limit;
    const rightLimit = scaleWidth - labelWidth - spacing * (visible.length - index - 1);
    const left = Math.min(rightLimit, Math.max(nextLeft, anchor - labelWidth / 2));
    const offset = anchor - (left + labelWidth / 2);
    const drop = area.clientHeight - label.offsetHeight - 10;
    label.style.left = left + "px";
    label.style.setProperty("--leader-length", Math.hypot(offset, drop) + "px");
    label.style.setProperty("--leader-rotation", Math.atan2(-offset, drop) + "rad");
    nextLeft = left + spacing;
  });
}

function originalDose(data) {
  return data.rx_gy === data.recorded_rx_gy ? data.recorded_dmean_gy : null;
}

function showPlanCheck(dose, mean, bound, invalid) {
  const reference = el("referenceStatus");
  const title = el("flagTitle");
  const note = el("verdictSummary");
  const above = dose != null && dose > bound;
  const aboveReference = dose != null && dose > THRESHOLD_GY;
  el("planCheck").classList.toggle("flagged", above);
  reference.hidden = dose == null;
  reference.classList.toggle("above", aboveReference);
  reference.textContent = dose == null ? "" : aboveReference ? "Above 4 Gy"
    : dose === THRESHOLD_GY ? "At 4 Gy" : "Below 4 Gy";
  note.classList.toggle("is-error", invalid);
  if (dose == null) {
    title.textContent = "Awaiting a plan dose";
    note.textContent = invalid ? "Enter 0 to 30 Gy with up to two decimal places."
      : "Enter a result for the selected prescription to compare it with both references.";
  } else if (above) {
    title.textContent = "Higher than expected for this anatomy";
    note.textContent = "Review whether another plan could lower cochlear dose while preserving tumor coverage.";
  } else if (dose < mean) {
    title.textContent = "Lower than expected for this anatomy";
    note.textContent = "The dose is below the predicted mean. Check tumor coverage during the standard plan review.";
  } else {
    title.textContent = "Within the expected range for this anatomy";
    note.textContent = "The dose falls between the predicted mean and the historical upper bound. Continue the standard plan review.";
  }
  if (dose != null && dose !== bound && fmt(dose) === fmt(bound)) {
    note.textContent += " Upper bound ≈ " + fmt(bound, 4) + " Gy.";
  }
}

function updateVerdictUI() {
  const data = state.current;
  if (!data) return;
  const dose = state.candidateDose;
  const { expected_mean_gy: mean, upper_bound_gy: bound } = data.prediction;
  const recorded = data.recorded_dmean_gy;
  const invalid = !el("candidateNumber").validity.valid;
  const edited = state.candidateSource === "manual";
  el("resetCandidateBtn").disabled = !invalid && dose === originalDose(data) && !edited;
  el("candidateSourceLabel").textContent = edited || dose == null
    ? "Simulated TMR10 mean cochlear dose" : "Planned mean cochlear dose";
  el("candidateDoseLabel").dataset.label = edited ? "TMR10" : "Plan";
  el("sliderHelp").textContent = dose == null
    ? "Click the scale or type a dose to simulate a GammaPlan (TMR10) result."
    : "Drag the dot or type a dose to simulate the mean cochlear dose from GammaPlan (TMR10).";
  const original = el("originalDose");
  if (data.source === "cohort") {
    original.textContent = "Original dose: " + fmt(recorded) + " Gy (Rx " + data.recorded_rx_gy + " Gy)";
  } else {
    original.textContent = recorded == null ? "No RTDOSE in this upload"
      : "RTDOSE " + fmt(recorded) + " Gy (entered Rx " + data.recorded_rx_gy + " Gy)";
  }

  const slider = el("candidateSlider");
  const maximum = Math.max(dose ?? 0, mean, bound);
  // Keep the scale stable as the thumb moves back across a tick.
  const minimumSpan = document.activeElement === slider ? Number(slider.max) : SCALE_MAX_GY;
  const limit = Math.max(minimumSpan, 4 * Math.ceil(maximum / 4));
  const pct = (value) => (100 * value / limit) + "%";
  slider.max = Math.min(30, limit);
  slider.style.width = "calc((100% - 20px) * " + (slider.max / limit) + " + 20px)";
  slider.value = dose ?? 0;
  slider.classList.toggle("empty", dose == null);
  slider.setAttribute("aria-valuetext", dose == null ? "No dose entered" : fmt(dose) + " Gy");
  el("doseMargin").style.left = pct(mean);
  el("doseMargin").style.width = pct(bound - mean);
  el("markerExpected").style.left = pct(mean);
  el("markerBound").style.left = pct(bound);
  positionDoseLabels(mean, bound, dose, limit);
  const ticks = el("ticks");
  if (Number(ticks.dataset.limit) !== limit) {
    ticks.dataset.limit = limit;
    ticks.replaceChildren();
    const count = limit > 8 ? 4 : 8;
    for (let i = 0; i <= count; i++) {
      const tick = document.createElement("span");
      tick.textContent = String(i * limit / count);
      ticks.appendChild(tick);
    }
  }
  showDifference("meanDelta", dose, mean);
  showDifference("cochlearRuleDelta", dose, bound);
  showDifference("fixedRuleDelta", dose, THRESHOLD_GY);
  showPlanCheck(dose, mean, bound, invalid);
  el("planKey").hidden = dose == null;
  el("planLabel").textContent = edited ? "Simulated TMR10 dose" : "Plan dose";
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

function drawPolyline(ctx, pts, proj) {
  if (pts.length < 2) return;
  ctx.beginPath();
  pts.forEach((p, idx) => {
    const [x, y] = proj(p);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

function drawAnatomy() {
  const canvas = el("anatomyCanvas");
  const prev = state.current?.preview;
  const overlay = state.current?.dose_overlay;
  const isDoseView = state.view === "dose";
  const hasOverlay = Boolean(overlay?.available);
  const empty = el("emptyPreview");
  const contours = state.view === "3d" ? prev?.paths_mm : prev?.outlines;
  el("tumorKey").hidden = !contours?.tumor?.length;
  el("cochleaKey").hidden = !contours?.cochlea?.length;
  if (!prev || !prev.available) {
    canvas.setAttribute("aria-label", "MR preview unavailable");
    empty.hidden = false;
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    el("sliceInfo").textContent = "";
    el("gapLegend").hidden = true;
    el("doseLegend").hidden = true;
    el("anatomyOverlayBottom").textContent = "";
    return;
  }
  empty.hidden = true;
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.fillStyle = color("viewer");
  ctx.fillRect(0, 0, w, h);

  if (state.view === "axial" || isDoseView) {
    const visible = ["tumor", "cochlea"].filter((key) => contours?.[key]?.length);
    canvas.setAttribute(
      "aria-label",
      "Axial T1 MR image with " + visible.join(" and ") + " contours" +
      (isDoseView && hasOverlay ? " and U-Net dose prediction" : ""),
    );
    el("sliceInfo").textContent = "Slice " + (prev.slice_index + 1) + " / " + prev.slice_count;
    if (isDoseView) {
      el("anatomyOverlayBottom").textContent = hasOverlay
        ? "U-Net · " + (overlay.device || "GPU") + " " + fmt(overlay.inference_ms) + " ms"
        : "Running U-Net…";
    } else {
      el("anatomyOverlayBottom").textContent = fmt(prev.crop_width_mm, 1) + " mm field";
    }
    el("gapLegend").hidden = true;
    el("doseLegend").hidden = !isDoseView;
    const image = state.activeImage;
    if (!image?.naturalWidth) return;
    const fit = Math.min(w / image.naturalWidth, h / image.naturalHeight);
    const width = image.naturalWidth * fit;
    const height = image.naturalHeight * fit;
    const ox = (w - width) / 2;
    const oy = (h - height) / 2;
    ctx.drawImage(image, ox, oy, width, height);

    const toPx = ([a, b]) => [ox + (a / 100) * width, oy + (b / 100) * height];
    if (isDoseView && hasOverlay) {
      if (state.activeDoseImage?.naturalWidth) {
        ctx.drawImage(state.activeDoseImage, ox, oy, width, height);
      }
      ctx.save();
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = "rgba(254, 240, 138, 0.95)";
      ctx.setLineDash([5, 3]);
      (overlay.isodoses?.["4gy"] || []).forEach((pts) => drawPolyline(ctx, pts, toPx));
      ctx.setLineDash([]);
      ctx.strokeStyle = "rgba(248, 113, 113, 0.95)";
      ctx.lineWidth = 1.5;
      (overlay.isodoses?.rx || []).forEach((pts) => drawPolyline(ctx, pts, toPx));
      ctx.restore();
    }

    const drawSet = (loops, stroke, fill) => {
      ctx.strokeStyle = stroke;
      ctx.fillStyle = fill;
      ctx.lineWidth = 2;
      (loops || []).forEach((pts) => {
        drawPolygon(ctx, pts, toPx);
        ctx.fill();
        ctx.stroke();
      });
    };
    drawSet(prev.outlines?.tumor, color("tumor"), color("tumor-fill"));
    drawSet(prev.outlines?.cochlea, color("cochlea"), color("cochlea-fill"));

    // 10 mm scale bar
    const barPx = (10 / prev.crop_width_mm) * width;
    if (barPx > 12 && barPx < width * 0.6) {
      const bx = ox + 12;
      const by = oy + height - 14;
      ctx.fillStyle = color("overlay");
      ctx.fillRect(bx - 5, by - 23, Math.max(barPx, 42) + 10, 30);
      ctx.strokeStyle = color("paper");
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(bx, by);
      ctx.lineTo(bx + barPx, by);
      ctx.stroke();
      ctx.font = plotFont;
      ctx.fillStyle = color("paper");
      ctx.fillText("10 mm", bx, by - 5);
    }
    return;
  }

  // 3D contour stack view
  canvas.setAttribute("aria-label", "3D tumor and cochlea contours. Use arrow keys to rotate.");
  el("sliceInfo").textContent = "";
  el("anatomyOverlayBottom").textContent = "Drag or use arrow keys";
  el("gapLegend").hidden = !prev.gap_segment_mm;
  el("doseLegend").hidden = true;

  const allPts = [
    ...(prev.paths_mm?.tumor || []).flat(),
    ...(prev.paths_mm?.cochlea || []).flat(),
  ];
  const center = [0, 1, 2].map((axis) => {
    const values = allPts.map((p) => p[axis]);
    return (Math.max(...values) + Math.min(...values)) / 2;
  });
  const radius = Math.max(1, ...allPts.map(([x, y, z]) => Math.hypot(x - center[0], y - center[1], z - center[2])));
  const scale = Math.min(w, h) / (radius * 2.25);
  const cy = Math.cos(state.yaw);
  const sy = Math.sin(state.yaw);
  const cp = Math.cos(state.pitch);
  const sp = Math.sin(state.pitch);
  const proj = ([x, y, z]) => {
    x -= center[0];
    y -= center[1];
    z -= center[2];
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
  drawLoops(prev.paths_mm?.tumor, color("tumor"), color("tumor-fill"));
  drawLoops(prev.paths_mm?.cochlea, color("cochlea"), color("cochlea-fill"));

  if (prev.gap_segment_mm && prev.gap_segment_mm.length === 2) {
    const [a, b] = prev.gap_segment_mm.map(proj);
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = color("paper");
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], b[1]);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = color("paper");
    ctx.beginPath();
    ctx.arc(a[0], a[1], 3, 0, Math.PI * 2);
    ctx.arc(b[0], b[1], 3, 0, Math.PI * 2);
    ctx.fill();
  }

  const barPx = 5 * scale;
  ctx.fillStyle = color("light");
  ctx.fillRect(14, h - 16, barPx, 2);
  ctx.font = plotFont;
  ctx.fillText("5 mm", 14, h - 22);
}

function drawCohort() {
  const canvas = el("cohortCanvas");
  if (!state.cohort.length) return;
  const { ctx, w, h } = setupCanvas(canvas);
  const left = 48;
  const right = w - 38;
  const top = 12;
  const bottom = h - 26;

  const xs = state.cohort.map((r) => r.min_dist_mm);
  if (state.current) xs.push(state.current.min_dist_mm);
  const xMin = Math.min(0, Math.floor(Math.min(...xs)));
  const xMax = Math.max(9, Math.ceil(Math.max(...xs)));
  const sx = (x) => left + ((x - xMin) / (xMax - xMin)) * (right - left);
  const yMax = Number(el("ticks").dataset.limit) || SCALE_MAX_GY;
  const sy = (y) => bottom - (y / yMax) * (bottom - top);

  ctx.font = plotFont;
  ctx.textAlign = "right";
  const step = yMax > 24 ? 8 : yMax > 12 ? 4 : 2;
  for (let y = 0; y <= yMax; y += step) {
    ctx.strokeStyle = y === 4 ? color("ink") : color("rule");
    ctx.setLineDash(y === 4 ? [5, 4] : []);
    ctx.beginPath();
    ctx.moveTo(left, sy(y));
    ctx.lineTo(right, sy(y));
    ctx.stroke();
    ctx.fillStyle = y === 4 ? color("ink") : color("muted");
    ctx.fillText(String(y), left - 8, sy(y) + 4);
  }
  ctx.setLineDash([]);
  ctx.textAlign = "center";
  ctx.fillStyle = color("muted");
  const xStep = Math.max(2, Math.ceil((xMax - xMin) / 6));
  for (let x = 0; x <= xMax; x += xStep) ctx.fillText(String(x), sx(x), bottom + 16);
  ctx.textAlign = "left";
  ctx.fillText("Gy", 2, top + 4);
  ctx.textAlign = "right";
  ctx.fillText("mm", w - 2, bottom + 16);

  // Cohort points
  ctx.fillStyle = color("dot");
  state.cohort.forEach((r) => {
    ctx.beginPath();
    ctx.arc(sx(r.min_dist_mm), sy(r.planned_dmean_gy), 2.8, 0, Math.PI * 2);
    ctx.fill();
  });

  if (!state.current) return;
  (state.current.twins || []).forEach((t) => {
    ctx.fillStyle = color("near");
    ctx.strokeStyle = color("paper");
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
  ctx.strokeStyle = color("accent");
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.moveTo(gx, yExp);
  ctx.lineTo(gx, yUb);
  ctx.moveTo(gx - 6, yUb);
  ctx.lineTo(gx + 6, yUb);
  ctx.stroke();
  ctx.fillStyle = color("paper");
  ctx.beginPath();
  ctx.arc(gx, yExp, 4, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // Only plot candidate dose ring when a candidate dose exists
  if (state.candidateDose != null && Number.isFinite(state.candidateDose)) {
    const cy = sy(state.candidateDose);
    ctx.fillStyle = color("accent");
    ctx.strokeStyle = color("paper");
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(gx, cy, 6.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
}

function renderTwins(twins) {
  const bar = el("twinsBar");
  bar.replaceChildren();
  for (const match of twins) {
    const row = bar.insertRow();
    const btn = document.createElement("button");
    btn.textContent = match.patient_id;
    btn.addEventListener("click", () => loadCohortCase(match.patient_id));
    row.insertCell().appendChild(btn);
    row.insertCell().textContent = fmt(match.min_dist_mm) + " mm";
    row.insertCell().textContent = match.rx_gy + " Gy";
    row.insertCell().textContent = fmt(match.planned_dmean_gy) + " Gy";
  }
}

function applyPredictionResponse(data, preserveCandidate = false) {
  const previous = state.current;
  state.current = data;
  const uploaded = data.source === "dicom_upload";
  // For uploads the prescription comes from the form, not the RTDOSE file.
  if (uploaded) data.recorded_rx_gy = preserveCandidate ? previous.recorded_rx_gy : data.rx_gy;
  const model = state.models.find((m) => m.id === data.model_id);
  const dev = data.prediction.provenance?.device || "CPU";
  el("provenanceLine").textContent = model.short_name + " · " + dev + " " + fmt(data.prediction.inference_ms) + " ms";
  el("caseMeta").textContent = data.patient_id + " · " + data.laterality + " side";
  el("caseSelect").value = uploaded ? "" : data.patient_id;
  el("modelSelect").value = data.model_id;
  if (!uploaded) state.upload = null;
  el("rxInput").value = Number(data.rx_gy).toFixed(1).replace(/\.0$/, "");
  document.querySelectorAll("[data-rx]").forEach((btn) => {
    btn.setAttribute("aria-pressed", String(Math.abs(Number(btn.dataset.rx) - data.rx_gy) < 1e-4));
  });
  el("minGapVal").textContent = fmt(data.min_dist_mm);
  el("tvVolVal").textContent = fmt(data.tv_vol_cc);

  el("predMeanVal").textContent = fmt(data.prediction.expected_mean_gy);
  el("upperBoundVal").textContent = fmt(data.prediction.upper_bound_gy);
  const warning = el("prePlanWarning");
  warning.classList.toggle("above", data.prediction.pre_plan_above_4gy);
  warning.textContent = data.prediction.pre_plan_above_4gy
    ? "Warning · Upper bound exceeds the 4 Gy planning reference."
    : "No warning · Upper bound is at or below the 4 Gy planning reference.";
  const banner = el("prePlanBanner");
  const outsideStudy = ![12, 13].includes(data.rx_gy);
  const changedRx = !uploaded && data.rx_gy !== data.recorded_rx_gy;
  banner.hidden = !uploaded && !outsideStudy && !changedRx;
  banner.textContent = "";
  if (uploaded) {
    const inCohort = state.cohort.some((row) => row.patient_id === data.patient_id);
    banner.textContent = inCohort
      ? "This ID matches a study case. Four of the five models trained on that case."
      : "The estimate averages five models. Coverage on new uploads is unverified.";
  }
  if (changedRx) banner.textContent = "This estimate uses " + data.rx_gy + " Gy. The original plan used " + data.recorded_rx_gy + " Gy.";
  if (outsideStudy) banner.textContent = (banner.textContent + " The study used only 12 and 13 Gy.").trim();

  if (!preserveCandidate || previous.rx_gy !== data.rx_gy) {
    state.candidateDose = data.candidate_source === "manual"
      ? data.plan_evaluation.candidate_dose_gy : originalDose(data);
    state.candidateSource = state.candidateDose == null ? "none" : data.candidate_source;
    el("candidateNumber").value = state.candidateDose?.toFixed(2) ?? "";
  }
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.setAttribute("aria-pressed", String(!uploaded && btn.dataset.patientId === data.patient_id));
  });
  renderTwins(data.twins);

  state.activeImage = null;
  if (data.preview?.image_data_url) {
    const img = new Image();
    img.onload = () => {
      if (state.current !== data) return;
      state.activeImage = img;
      if (state.view !== "3d") drawAnatomy();
    };
    img.src = data.preview.image_data_url;
  }
  state.activeDoseImage = null;
  if (data.dose_overlay?.available && data.dose_overlay.image_data_url) {
    const dImg = new Image();
    dImg.onload = () => {
      if (state.current !== data) return;
      state.activeDoseImage = dImg;
      if (state.view === "dose") drawAnatomy();
    };
    dImg.src = data.dose_overlay.image_data_url;
  }
  drawAnatomy();
}

async function loadPrediction(upload, body, preserveCandidate) {
  showError("");
  const status = el("uploadStatus");
  status.hidden = !upload;
  status.classList.remove("is-error");
  status.textContent = "Reading scans and contours…";
  const busy = document.querySelectorAll("main :is(input,select,button):enabled, #toggleUploadBtn");
  busy.forEach((control) => { control.disabled = true; });
  const previous = state.current;
  el("provenanceLine").textContent = "Loading case…";
  try {
    const resp = await fetch(upload ? "/api/predict-dicom" : "/api/predict-case", {
      method: "POST",
      headers: upload ? {} : { "Content-Type": "application/json" },
      body: upload ? body : JSON.stringify(body),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Could not load case.");
    if (upload) state.upload = body.get("file");
    status.hidden = true;
    el("uploadDrawer").hidden = true;
    el("toggleUploadBtn").setAttribute("aria-expanded", "false");
    applyPredictionResponse(data, preserveCandidate);
  } catch (err) {
    if (upload && !el("uploadDrawer").hidden) {
      status.classList.add("is-error");
      status.textContent = err.message;
    } else {
      showError(err.message);
    }
    if (previous) {
      state.modelId = previous.model_id;
      applyPredictionResponse(previous, true);
    } else {
      el("provenanceLine").textContent = "Case unavailable";
    }
  } finally {
    busy.forEach((control) => { control.disabled = false; });
    updateVerdictUI();
  }
}

function loadCohortCase(patientId, rx = null, preserveCandidate = false) {
  return loadPrediction(
    false,
    {
      patient_id: patientId,
      model_id: state.modelId,
      rx_gy: rx,
      include_dose_map: state.view === "dose" && state.unetAvailable,
    },
    preserveCandidate,
  );
}

function rerun(rx) {
  if (!state.current) return;
  if (state.upload) {
    const body = new FormData();
    body.set("file", state.upload);
    body.set("rx_gy", rx);
    body.set("model_id", state.modelId);
    body.set("include_dose_map", String(state.view === "dose" && state.unetAvailable));
    return loadPrediction(true, body, true);
  }
  return loadCohortCase(state.current.patient_id, rx, true);
}

function submitDicomUpload(event) {
  event.preventDefault();
  const body = new FormData(event.currentTarget);
  body.set("model_id", state.modelId);
  body.set("include_dose_map", String(state.view === "dose" && state.unetAvailable));
  return loadPrediction(true, body, false);
}

function wireEvents() {
  el("modelSelect").addEventListener("change", () => {
    state.modelId = el("modelSelect").value;
    if (state.current) rerun(state.current.rx_gy);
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
    el("fileLabel").textContent = f ? `${f.name} (${(f.size / 1e6).toFixed(1)} MB)` : "Choose or drop a de-identified ZIP";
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
    if (!state.current) return;
    if (!val || !el("rxInput").reportValidity()) {
      el("rxInput").value = state.current.rx_gy;
      return;
    }
    if (num !== state.current.rx_gy) rerun(num);
  };
  document.querySelectorAll("[data-rx]").forEach((btn) => {
    btn.addEventListener("click", () => triggerRx(btn.dataset.rx));
  });
  el("rxInput").addEventListener("change", () => triggerRx(el("rxInput").value));

  const number = el("candidateNumber");
  el("candidateSlider").addEventListener("input", (event) => {
    number.value = event.target.valueAsNumber.toFixed(2);
    number.dispatchEvent(new Event("input"));
  });
  number.addEventListener("input", () => {
    state.candidateDose = number.value && number.validity.valid ? number.valueAsNumber : null;
    state.candidateSource = state.candidateDose == null ? "none" : "manual";
    updateVerdictUI();
  });
  el("resetCandidateBtn").addEventListener("click", () => {
    state.candidateDose = originalDose(state.current);
    state.candidateSource = state.candidateDose == null ? "none"
      : state.current.source === "dicom_upload" ? "rtdose" : "recorded_plan";
    number.value = state.candidateDose?.toFixed(2) ?? "";
    updateVerdictUI();
  });

  // View switch + 3D rotation
  const setView = (v) => {
    state.view = v;
    el("viewAxial").setAttribute("aria-pressed", String(v === "axial"));
    el("view3d").setAttribute("aria-pressed", String(v === "3d"));
    el("viewDose").setAttribute("aria-pressed", String(v === "dose"));
    el("viewport").classList.toggle("is-3d", v === "3d");
    el("anatomyCanvas").tabIndex = v === "3d" ? 0 : -1;
    if (v === "dose" && state.current && !state.current.dose_overlay?.available) {
      drawAnatomy();
      rerun(state.current.rx_gy);
      return;
    }
    drawAnatomy();
  };
  el("viewAxial").addEventListener("click", () => setView("axial"));
  el("view3d").addEventListener("click", () => setView("3d"));
  el("viewDose").addEventListener("click", () => setView("dose"));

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
    updateVerdictUI();
  }).observe(document.querySelector("main"));
}

async function init() {
  try {
    const resp = await fetch("/api/cohort", { cache: "no-store" });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
    state.cohort = data.cohort;
    state.models = data.models;
    state.unetAvailable = Boolean(data.models.find((m) => m.id === "unet_dense")?.available);
    el("viewDose").hidden = !state.unetAvailable;

    const modelSel = el("modelSelect");
    const modelLabels = {
      gcag: "GCAG cross-attention graph",
      pointnet: "PointNet",
      g3_gp: "G3 Gaussian process",
      g2b_enet: "G2b Elastic Net",
    };
    modelSel.replaceChildren();
    data.models.forEach((m) => {
      if (m.id === "unet_dense") return;
      if (m.available) {
        const opt = new Option(modelLabels[m.id] || m.short_name, m.id);
        modelSel.appendChild(opt);
      } else if (m.id === "gcag") {
        const opt = new Option("GCAG (awaiting weights)", m.id);
        opt.disabled = true;
        modelSel.appendChild(opt);
      }
    });
    state.modelId = data.default_model_id || "g3_gp";
    modelSel.value = state.modelId;

    const pGroup = el("presetGroup");
    pGroup.innerHTML = "";
    data.presets.forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-btn";
      btn.dataset.patientId = p.patient_id;
      btn.setAttribute("aria-pressed", String(p.patient_id === data.default_patient_id));
      btn.textContent = p.patient_id.slice(-3);
      btn.setAttribute("aria-label", "Load " + p.patient_id);
      btn.addEventListener("click", () => loadCohortCase(p.patient_id));
      pGroup.appendChild(btn);
    });

    const sel = el("caseSelect");
    const uploaded = new Option("DICOM upload", "");
    uploaded.disabled = true;
    uploaded.hidden = true;
    sel.replaceChildren(uploaded);
    data.cohort.forEach((r) => {
      const opt = document.createElement("option");
      opt.value = r.patient_id;
      opt.textContent = r.patient_id;
      sel.appendChild(opt);
    });

    await document.fonts.ready;
    wireEvents();
    await loadCohortCase(data.default_patient_id);
  } catch (err) {
    showError(`Failed to initialize CochleAR: ${err.message || err}`);
  }
}

init();
