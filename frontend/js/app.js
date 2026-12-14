const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const restartBtn = document.getElementById("restartBtn");
const resetBtn = document.getElementById("resetBtn");
const cameraSelect = document.getElementById("cameraSelect");

const videoFeed = document.getElementById("videoFeed");
const videoPlaceholder = document.getElementById("videoPlaceholder");
const cameraStatusBadge = document.getElementById("cameraStatusBadge");
const statusMessage = document.getElementById("statusMessage");

const faceStatus = document.getElementById("faceStatus");
const roiStatus = document.getElementById("roiStatus");
const qualityStatus = document.getElementById("qualityStatus");
const confidenceValue = document.getElementById("confidenceValue");

const bpmValue = document.getElementById("bpmValue");
const pulseHeart = document.getElementById("pulseHeart");
const warmupText = document.getElementById("warmupText");
const warmupBar = document.getElementById("warmupBar");

const bpmCanvas = document.getElementById("bpmChart");
const signalCanvas = document.getElementById("signalChart");

let pollTimer = null;
let isPolling = false;
let streamActive = false;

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

function showVideoFeed(active) {
  if (active && !streamActive) {
    videoFeed.src = `/api/video_feed?t=${Date.now()}`;
    videoFeed.classList.remove("hidden");
    videoPlaceholder.classList.add("hidden");
    streamActive = true;
  } else if (!active && streamActive) {
    videoFeed.removeAttribute("src");
    videoFeed.classList.add("hidden");
    videoPlaceholder.classList.remove("hidden");
    streamActive = false;
  }
}

function drawLineChart(canvas, seriesList, yMinFixed = null, yMaxFixed = null) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  // Grid lines
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    const y = (h / 4) * i;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  const allVals = seriesList.flatMap((s) => s.data);
  if (allVals.length < 2) return;

  let minVal = yMinFixed !== null ? yMinFixed : Math.min(...allVals);
  let maxVal = yMaxFixed !== null ? yMaxFixed : Math.max(...allVals);
  if (Math.abs(maxVal - minVal) < 1e-6) {
    minVal -= 1;
    maxVal += 1;
  }

  seriesList.forEach(({ data, color }) => {
    if (!data || data.length < 2) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    data.forEach((val, idx) => {
      const x = (idx / (data.length - 1)) * (w - 16) + 8;
      const norm = (val - minVal) / (maxVal - minVal);
      const y = h - 10 - norm * (h - 20);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
}

async function pollStatus() {
  if (isPolling) return;
  isPolling = true;
  try {
    const res = await fetch("/api/status");
    const data = await res.json();

    startBtn.disabled = data.running;
    stopBtn.disabled = !data.running;

    if (!data.running) {
      showVideoFeed(false);
    }

    cameraStatusBadge.textContent =
      data.camera_status.charAt(0).toUpperCase() + data.camera_status.slice(1);
    cameraStatusBadge.className = "status-pill";
    if (data.camera_status === "active") cameraStatusBadge.classList.add("active");
    if (data.camera_status === "error") cameraStatusBadge.classList.add("error");

    statusMessage.textContent = data.status_message || "";

    faceStatus.textContent = data.face_detected ? "Detected" : "Not Detected";
    roiStatus.textContent = data.roi_tracking ? "Tracking" : "Inactive";
    qualityStatus.textContent =
      data.signal_quality.charAt(0).toUpperCase() + data.signal_quality.slice(1);
    confidenceValue.textContent = `${Math.round((data.confidence || 0) * 100)}%`;

    const warmupPct = Math.round((data.warmup_progress || 0) * 100);
    warmupText.textContent = `Warm-up: ${warmupPct}%`;
    warmupBar.style.width = `${warmupPct}%`;

    const isInactive =
      !data.running ||
      data.camera_status === "stopped" ||
      data.camera_status === "initializing" ||
      data.camera_status === "error";

    if (isInactive) {
      bpmValue.textContent = "0";
      pulseHeart.classList.remove("beating");
    } else if (data.signal_valid && data.bpm !== null && data.bpm !== undefined && data.bpm > 0) {
      bpmValue.textContent = Math.round(data.bpm);
      pulseHeart.classList.add("beating");
      pulseHeart.style.animationDuration = `${(60 / data.bpm).toFixed(2)}s`;
    } else {
      bpmValue.textContent = "--";
      pulseHeart.classList.remove("beating");
    }

    drawLineChart(bpmCanvas, [{ data: data.bpm_history || [], color: "#f43f5e" }], 40, 180);
    drawLineChart(signalCanvas, [
      { data: data.raw_signal || [], color: "#38bdf8" },
      { data: data.processed_signal || [], color: "#10b981" },
    ]);
  } catch (err) {
    statusMessage.textContent = "Lost connection to backend server.";
    bpmValue.textContent = "0";
    pulseHeart.classList.remove("beating");
  } finally {
    isPolling = false;
  }
}

startBtn.addEventListener("click", async () => {
  const camIdx = cameraSelect.value;
  await postApi(`/api/start?camera_index=${encodeURIComponent(camIdx)}`);
  showVideoFeed(true);
  pollStatus();
});

stopBtn.addEventListener("click", async () => {
  await postApi("/api/stop");
  showVideoFeed(false);
  pollStatus();
});

restartBtn.addEventListener("click", async () => {
  const camIdx = cameraSelect.value;
  await postApi(`/api/restart?camera_index=${encodeURIComponent(camIdx)}`);
  showVideoFeed(true);
  pollStatus();
});

resetBtn.addEventListener("click", async () => {
  await postApi("/api/reset");
  pollStatus();
});

loadCameras();
pollStatus();
pollTimer = setInterval(pollStatus, 500);
