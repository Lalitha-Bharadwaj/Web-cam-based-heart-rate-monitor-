const toggleBtn = document.getElementById("toggleBtn");
const restartBtn = document.getElementById("restartBtn");
const resetBtn = document.getElementById("resetBtn");
const cameraSelect = document.getElementById("cameraSelect");

const videoFeed = document.getElementById("videoFeed");
const videoPlaceholder = document.getElementById("videoPlaceholder");
const videoPlaceholderText = document.getElementById("videoPlaceholderText");
const cameraStatusBadge = document.getElementById("cameraStatusBadge");
const statusMessage = document.getElementById("statusMessage");

const faceStatus = document.getElementById("faceStatus");
const roiStatus = document.getElementById("roiStatus");
const qualityStatus = document.getElementById("qualityStatus");
const confidenceValue = document.getElementById("confidenceValue");

const bpmValue = document.getElementById("bpmValue");
const bpmUnit = document.getElementById("bpmUnit");
const nextUpdateText = document.getElementById("nextUpdateText");
const pulseHeart = document.getElementById("pulseHeart");
const warmupText = document.getElementById("warmupText");
const warmupBar = document.getElementById("warmupBar");

const bpmCanvas = document.getElementById("bpmChart");
const signalCanvas = document.getElementById("signalChart");

let pollTimer = null;
let streamActive = false;
let requestSeq = 0;
let appliedSeq = 0;

async function postApi(path) {
  const res = await fetch(path, { method: "POST" });
  return res.json();
}

async function loadCameras() {
  try {
    const res = await fetch("/api/cameras");
    const data = await res.json();
    if (Array.isArray(data.cameras) && data.cameras.length > 0) {
      cameraSelect.innerHTML = "";
      data.cameras.forEach((idx) => {
        const opt = document.createElement("option");
        opt.value = String(idx);
        opt.textContent = `Camera ${idx}`;
        cameraSelect.appendChild(opt);
      });
    }
  } catch (err) {
    console.warn("Could not list cameras:", err);
  }
}

function showVideoFeed(active, placeholderText = "Camera is OFF") {
  videoPlaceholderText.textContent = placeholderText;
  if (active && !streamActive) {
    videoFeed.src = `/api/video_feed?t=${Date.now()}`;
    videoFeed.classList.remove("hidden");
    videoPlaceholder.classList.add("hidden");
    streamActive = true;
  } else if (!active) {
    if (streamActive) {
      videoFeed.removeAttribute("src");
      streamActive = false;
    }
    videoFeed.classList.add("hidden");
    videoPlaceholder.classList.remove("hidden");
  }
}

function clearCanvas(canvas) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    const y = (h / 4) * i;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }
}

function drawLineChart(canvas, seriesList, yMinFixed = null, yMaxFixed = null, showPoints = false) {
  clearCanvas(canvas);
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;

  const allVals = seriesList.flatMap((s) => s.data || []);
  if (allVals.length === 0) return;

  let minVal = yMinFixed !== null ? yMinFixed : Math.min(...allVals);
  let maxVal = yMaxFixed !== null ? yMaxFixed : Math.max(...allVals);
  if (Math.abs(maxVal - minVal) < 1e-6) {
    minVal -= 1;
    maxVal += 1;
  }

  if (yMinFixed !== null && yMaxFixed !== null) {
    ctx.fillStyle = "#64748b";
    ctx.font = "11px sans-serif";
    ctx.fillText(String(Math.round(maxVal)), 6, 14);
    ctx.fillText(String(Math.round((minVal + maxVal) / 2)), 6, h / 2 + 4);
    ctx.fillText(String(Math.round(minVal)), 6, h - 6);
  }

  const padLeft = yMinFixed !== null ? 32 : 8;
  const plotW = w - padLeft - 12;

  seriesList.forEach(({ data, color }) => {
    if (!data || data.length === 0) return;
    if (data.length === 1) {
      const norm = (data[0] - minVal) / (maxVal - minVal);
      const y = Math.max(10, Math.min(h - 10, h - 10 - norm * (h - 20)));
      const x = padLeft + plotW / 2;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(w - 12, y);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x, y, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.font = "600 12px sans-serif";
      ctx.fillText(`${Math.round(data[0])} BPM`, x + 8, Math.max(16, y - 6));
      return;
    }

    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    const coords = data.map((val, idx) => {
      const x = (idx / (data.length - 1)) * plotW + padLeft;
      const norm = (val - minVal) / (maxVal - minVal);
      const y = Math.max(10, Math.min(h - 10, h - 10 - norm * (h - 20)));
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
      return [x, y, val];
    });
    ctx.stroke();

    if (showPoints) {
      ctx.fillStyle = color;
      coords.forEach(([x, y]) => {
        ctx.beginPath();
        ctx.arc(x, y, 3, 0, Math.PI * 2);
        ctx.fill();
      });
      const last = coords[coords.length - 1];
      ctx.font = "600 12px sans-serif";
      ctx.fillText(`${Math.round(last[2])} BPM`, Math.min(w - 58, last[0] - 20), Math.max(16, last[1] - 8));
    }
  });
}

function setBpmTextState(label) {
  bpmValue.textContent = label;
  bpmValue.classList.add("bpm-text-state");
  bpmUnit.classList.add("hidden");
  pulseHeart.classList.remove("beating");
  pulseHeart.style.animationDuration = "";
}

function renderStatus(data) {
  const state = data.display_state || "camera_off";

  if (state === "starting") {
    toggleBtn.disabled = true;
    toggleBtn.textContent = "Starting...";
    toggleBtn.className = "btn btn-primary btn-toggle-full";
  } else if (data.running) {
    toggleBtn.disabled = false;
    toggleBtn.textContent = "Turn Camera OFF";
    toggleBtn.className = "btn btn-danger btn-toggle-full";
  } else {
    toggleBtn.disabled = false;
    toggleBtn.textContent = "Turn Camera ON";
    toggleBtn.className = "btn btn-primary btn-toggle-full";
  }

  const hideVideoStates = new Set(["camera_off", "camera_error", "no_signal", "starting"]);
  if (hideVideoStates.has(state) || !data.running) {
    const msgMap = {
      camera_off: "Camera is OFF",
      starting: "Starting camera...",
      camera_error: "Camera unavailable / disconnected",
      no_signal: "No video signal from camera",
    };
    showVideoFeed(false, msgMap[state] || "Camera is OFF");
  } else {
    showVideoFeed(true);
  }

  cameraStatusBadge.textContent =
    data.camera_status.charAt(0).toUpperCase() + data.camera_status.slice(1);
  cameraStatusBadge.className = "status-pill";
  if (data.camera_status === "active") cameraStatusBadge.classList.add("active");
  if (data.camera_status === "error" || state === "no_signal") {
    cameraStatusBadge.classList.add("error");
  }

  statusMessage.textContent = data.status_message || "";

  faceStatus.textContent = data.face_detected ? "Detected" : "Not Detected";
  roiStatus.textContent = data.roi_tracking ? "Tracking" : "Inactive";
  qualityStatus.textContent =
    data.signal_quality.charAt(0).toUpperCase() + data.signal_quality.slice(1);
  confidenceValue.textContent = `${Math.round((data.confidence || 0) * 100)}%`;

  const warmupPct = Math.round((data.warmup_progress || 0) * 100);
  warmupText.textContent = `Warm-up: ${warmupPct}%`;
  warmupBar.style.width = `${warmupPct}%`;

  if (state === "live" && data.bpm !== null && data.bpm !== undefined) {
    const rounded = Math.round(data.bpm);
    bpmValue.textContent = String(rounded);
    bpmValue.classList.remove("bpm-text-state");
    bpmUnit.classList.remove("hidden");
    pulseHeart.classList.add("beating");
    pulseHeart.style.animationDuration = `${(60 / Math.max(30, rounded)).toFixed(2)}s`;
  } else {
    const labelMap = {
      camera_off: "CAMERA OFF",
      starting: "Starting...",
      camera_error: "NO SIGNAL",
      no_signal: "NO SIGNAL",
      no_face: "NO FACE DETECTED",
      measuring: "Measuring...",
      poor_signal: "Poor signal",
    };
    setBpmTextState(labelMap[state] || "CAMERA OFF");
  }

  if (
    state === "measuring" &&
    data.next_update_in !== null &&
    data.next_update_in !== undefined &&
    data.next_update_in > 0
  ) {
    const sec = Math.max(1, Math.ceil(data.next_update_in));
    nextUpdateText.textContent = `Warm-up: ${sec} s`;
  } else if (state === "live") {
    nextUpdateText.textContent = "Live (0 s delay)";
  } else {
    nextUpdateText.textContent = "";
  }

  const activeState = state === "live" || state === "measuring";
  if (activeState && data.bpm_history && data.bpm_history.length >= 1) {
    drawLineChart(bpmCanvas, [{ data: data.bpm_history, color: "#f43f5e" }], 40, 180, true);
  } else {
    clearCanvas(bpmCanvas);
  }

  if (
    activeState &&
    ((data.raw_signal && data.raw_signal.length >= 2) ||
      (data.processed_signal && data.processed_signal.length >= 2))
  ) {
    drawLineChart(signalCanvas, [
      { data: data.raw_signal || [], color: "#38bdf8" },
      { data: data.processed_signal || [], color: "#10b981" },
    ]);
  } else {
    clearCanvas(signalCanvas);
  }
}

async function pollStatus() {
  const mySeq = ++requestSeq;
  try {
    const res = await fetch("/api/status", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (mySeq < appliedSeq) return;
    appliedSeq = mySeq;
    renderStatus(data);
  } catch (err) {
    if (mySeq < appliedSeq) return;
    appliedSeq = mySeq;
    showVideoFeed(false, "No connection to backend server");
    statusMessage.textContent = "Lost connection to backend server.";
    setBpmTextState("NO SIGNAL");
    nextUpdateText.textContent = "";
    clearCanvas(bpmCanvas);
    clearCanvas(signalCanvas);
  }
}

toggleBtn.addEventListener("click", async () => {
  const camIdx = cameraSelect.value;
  await postApi(`/api/toggle?camera_index=${encodeURIComponent(camIdx)}`);
  pollStatus();
});

restartBtn.addEventListener("click", async () => {
  const camIdx = cameraSelect.value;
  await postApi(`/api/restart?camera_index=${encodeURIComponent(camIdx)}`);
  pollStatus();
});

resetBtn.addEventListener("click", async () => {
  await postApi("/api/reset");
  pollStatus();
});

loadCameras();
pollStatus();
pollTimer = setInterval(pollStatus, 250);
