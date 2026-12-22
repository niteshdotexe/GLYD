const STORAGE_KEY = "glyd_touchless_os_state_v2";
const defaultState = {
  pro: false,
  secondsLeft: 88 * 60,
  airCursor: false,
  blinkScroll: false,
  earThreshold: 0.21,
  mossy: 0,
  macros: [{ trigger: "PEACE", name: "Toast Alert" }]
};
let state = loadState();

function loadState() {
  try {
    return { ...defaultState, ...JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}") };
  } catch {
    return { ...defaultState };
  }
}

function saveState() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
}

const logEl = document.getElementById("event-log");
function logEvent(msg) {
  const time = new Date().toLocaleTimeString().slice(0, 8);
  logEl.textContent = `[${time}] ${msg}\n` + logEl.textContent.slice(0, 900);
}

// 1€ Adaptive Low-Pass Filter
class OneEuroFilter {
  constructor(minCutoff = 1.2, beta = 0.02, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.xPrev = null;
    this.dxPrev = 0;
    this.tPrev = null;
  }

  alpha(cutoff, dt) {
    const tau = 1.0 / (2 * Math.PI * cutoff);
    return 1.0 / (1.0 + tau / dt);
  }

  filter(x, t) {
    if (this.tPrev === null) {
      this.xPrev = x;
      this.tPrev = t;
      return x;
    }
    const dt = Math.max(1e-3, (t - this.tPrev) / 1000);
    this.tPrev = t;
    const dx = (x - this.xPrev) / dt;
    const aD = this.alpha(this.dCutoff, dt);
    const dxHat = aD * dx + (1 - aD) * this.dxPrev;
    this.dxPrev = dxHat;
    const cutoff = this.minCutoff + this.beta * Math.abs(dxHat);
    const a = this.alpha(cutoff, dt);
    const xHat = a * x + (1 - a) * this.xPrev;
    this.xPrev = xHat;
    return xHat;
  }
}

const filterX = new OneEuroFilter();
const filterY = new OneEuroFilter();

// Navigation
document.querySelectorAll("#nav button").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#nav button").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    document.querySelectorAll(".tab").forEach((t) => t.classList.add("hidden"));
    document.getElementById("tab-" + btn.dataset.tab).classList.remove("hidden");
  });
});

// Session Timer & Pro
const timerPill = document.getElementById("timer-pill");
const proStatus = document.getElementById("pro-status");

function renderTimer() {
  if (state.pro) {
    timerPill.textContent = "PRO ∞";
    proStatus.textContent = "Unlimited session unlocked";
  } else {
    const m = String(Math.floor(state.secondsLeft / 60)).padStart(2, "0");
    const s = String(state.secondsLeft % 60).padStart(2, "0");
    timerPill.textContent = `${m}:${s}`;
    proStatus.textContent = "Free session limit active";
  }
}

setInterval(() => {
  if (!state.pro && state.secondsLeft > 0) {
    state.secondsLeft -= 1;
    saveState();
  }
  renderTimer();
}, 1000);

document.getElementById("btn-pro").addEventListener("click", () => {
  state.pro = !state.pro;
  saveState();
  renderTimer();
  logEvent(state.pro ? "GLYD Pro unlocked" : "Session timer restored");
});

// MediaPipe Tasks Vision + SIM Runtime
let simMode = false;
let stream = null;
let rafId = null;
let lastFrameTime = performance.now();
let handLandmarker = null;
let faceLandmarker = null;
let lastVideoTime = -1;
let blinkClosedFrames = 0;
let lastBlinkAt = 0;
let wasPinching = false;

const modePill = document.getElementById("mode-pill");
const gesturePill = document.getElementById("gesture-pill");
const fpsPill = document.getElementById("fps-pill");
const airCursor = document.getElementById("air-cursor");
const videoEl = document.getElementById("cam-video");
const pipCanvas = document.getElementById("pip-canvas");
const pipCtx = pipCanvas.getContext("2d");

async function initMediaPipe() {
  if (handLandmarker && faceLandmarker) return true;
  try {
    modePill.textContent = "MODE: LOADING AI";
    const vision = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm");
    const fileset = await vision.FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );
    handLandmarker = await vision.HandLandmarker.createFromOptions(fileset, {
      baseOptions: {
        modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate: "GPU"
      },
      runningMode: "VIDEO",
      numHands: 1
    });
    faceLandmarker = await vision.FaceLandmarker.createFromOptions(fileset, {
      baseOptions: {
        modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        delegate: "GPU"
      },
      runningMode: "VIDEO",
      numFaces: 1
    });
    logEvent("MediaPipe Hand + Face models loaded locally");
    return true;
  } catch {
    logEvent("MediaPipe CDN unavailable, using camera/SIM fallback");
    return false;
  }
}

function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function computeEAR(lm, idx) {
  const v1 = dist(lm[idx[1]], lm[idx[5]]);
  const v2 = dist(lm[idx[2]], lm[idx[4]]);
  const h = Math.max(1e-5, dist(lm[idx[0]], lm[idx[3]]));
  return (v1 + v2) / (2.0 * h);
}

function classifyHand(lm) {
  const palm = Math.max(1e-5, dist(lm[0], lm[9]));
  const pinchRatio = dist(lm[4], lm[8]) / palm;
  if (pinchRatio < 0.28) return "PINCH";

  const indexUp = lm[8].y < lm[6].y;
  const middleUp = lm[12].y < lm[10].y;
  const ringUp = lm[16].y < lm[14].y;
  const pinkyUp = lm[20].y < lm[18].y;
  const thumbUp = lm[4].y < lm[3].y && lm[4].y < lm[5].y;

  if (!indexUp && !middleUp && !ringUp && !pinkyUp && thumbUp) return "THUMBS_UP";
  if (!indexUp && !middleUp && !ringUp && !pinkyUp) return "FIST";
  if (indexUp && middleUp && !ringUp && !pinkyUp) return "PEACE";
  if (indexUp && middleUp && ringUp && pinkyUp) return "OPEN_PALM";
  return "POINTING";
}

async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: 640, height: 360 }, audio: false });
    videoEl.srcObject = stream;
    await videoEl.play();
    await initMediaPipe();
    simMode = false;
    modePill.textContent = handLandmarker ? "MODE: AI CAM" : "MODE: CAM";
    logEvent("Camera tracking active");
    loopPip();
  } catch {
    logEvent("Camera blocked/missing -> switching to SIM mode");
    enableSim();
  }
}

function enableSim() {
  simMode = true;
  modePill.textContent = "MODE: SIM";
  logEvent("Simulation mode active");
  loopPip();
}

function stopRuntime() {
  if (rafId) cancelAnimationFrame(rafId);
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  modePill.textContent = "MODE: IDLE";
  fpsPill.textContent = "0 FPS";
  logEvent("Runtime stopped");
}

function updateCursorPosition(clientX, clientY, isPinching) {
  pointerX = clientX;
  pointerY = clientY;
  if (!state.airCursor) return;
  airCursor.style.left = clientX + "px";
  airCursor.style.top = clientY + "px";
  airCursor.classList.toggle("pinch", isPinching);
  if (isPinching && !wasPinching) {
    const el = document.elementFromPoint(clientX, clientY);
    if (el && el !== airCursor && typeof el.click === "function") {
      el.click();
    }
  }
  if (isPinching && lastY) {
    window.scrollBy(0, (lastY - clientY) * 1.2);
  }
  lastY = clientY;
  wasPinching = isPinching;
}

function loopPip() {
  if (rafId) cancelAnimationFrame(rafId);
  const tick = (now) => {
    const dt = Math.max(1, now - lastFrameTime);
    lastFrameTime = now;
    fpsPill.textContent = `${Math.round(1000 / dt)} FPS`;
    pipCtx.clearRect(0, 0, pipCanvas.width, pipCanvas.height);

    if (!simMode && videoEl.readyState >= 2) {
      pipCtx.save();
      pipCtx.scale(-1, 1);
      pipCtx.drawImage(videoEl, -pipCanvas.width, 0, pipCanvas.width, pipCanvas.height);
      pipCtx.restore();

      if (videoEl.currentTime !== lastVideoTime) {
        lastVideoTime = videoEl.currentTime;
        if (handLandmarker) {
          const hRes = handLandmarker.detectForVideo(videoEl, now);
          if (hRes.landmarks && hRes.landmarks[0]) {
            const lm = hRes.landmarks[0];
            pipCtx.fillStyle = "#22c55e";
            for (const p of lm) {
              pipCtx.beginPath();
              pipCtx.arc((1 - p.x) * pipCanvas.width, p.y * pipCanvas.height, 2.5, 0, Math.PI * 2);
              pipCtx.fill();
            }
            const sx = filterX.filter((1 - lm[8].x) * window.innerWidth, now);
            const sy = filterY.filter(lm[8].y * window.innerHeight, now);
            const g = classifyHand(lm);
            updateCursorPosition(sx, sy, g === "PINCH");
            if (g !== "POINTING") emitGesture(g);
          }
        }
        if (faceLandmarker) {
          const fRes = faceLandmarker.detectForVideo(videoEl, now);
          if (fRes.faceLandmarks && fRes.faceLandmarks[0]) {
            const flm = fRes.faceLandmarks[0];
            const leftEAR = computeEAR(flm, [33, 160, 158, 133, 153, 144]);
            const rightEAR = computeEAR(flm, [362, 385, 387, 263, 373, 380]);
            const ear = (leftEAR + rightEAR) * 0.5;
            if (ear < state.earThreshold) {
              blinkClosedFrames += 1;
            } else {
              if (blinkClosedFrames >= 2 && now - lastBlinkAt > 550) {
                lastBlinkAt = now;
                triggerBlinkScroll();
              }
              blinkClosedFrames = 0;
            }
          }
        }
      }
    } else {
      pipCtx.fillStyle = "#0b0f17";
      pipCtx.fillRect(0, 0, pipCanvas.width, pipCanvas.height);
      pipCtx.fillStyle = "#8b95a7";
      pipCtx.font = "12px monospace";
      pipCtx.fillText("GLYD SIM HUD", 14, 62);
    }
    rafId = requestAnimationFrame(tick);
  };
  rafId = requestAnimationFrame(tick);
}

document.getElementById("btn-start").addEventListener("click", startCamera);
document.getElementById("btn-sim").addEventListener("click", enableSim);
document.getElementById("btn-stop").addEventListener("click", stopRuntime);

// Air Cursor & Blink Scroll
const cursorBtn = document.getElementById("btn-cursor-toggle");
const blinkBtn = document.getElementById("btn-blink-toggle");

cursorBtn.addEventListener("click", () => {
  state.airCursor = !state.airCursor;
  cursorBtn.textContent = `Air Cursor: ${state.airCursor ? "ON" : "OFF"}`;
  airCursor.classList.toggle("hidden", !state.airCursor);
  saveState();
});

blinkBtn.addEventListener("click", () => {
  state.blinkScroll = !state.blinkScroll;
  blinkBtn.textContent = `Blink Scroll: ${state.blinkScroll ? "ON" : "OFF"}`;
  saveState();
});

function triggerBlinkScroll() {
  emitGesture("BLINK");
  const feed = document.getElementById("blink-feed");
  if (state.blinkScroll || !document.getElementById("tab-lab").classList.contains("hidden")) {
    feed.scrollBy({ top: 200, behavior: "smooth" });
  }
}

let pinching = false;
let lastY = 0;
let pointerX = 360;
let pointerY = 180;

window.addEventListener("mousemove", (e) => {
  pointerX = e.clientX;
  pointerY = e.clientY;
  if (!state.airCursor) return;
  airCursor.style.left = e.clientX + "px";
  airCursor.style.top = e.clientY + "px";
  if (pinching) window.scrollBy(0, (lastY - e.clientY) * 1.2);
  lastY = e.clientY;
});

window.addEventListener("mousedown", () => {
  if (!state.airCursor) return;
  pinching = true;
  airCursor.classList.add("pinch");
});

window.addEventListener("mouseup", () => {
  pinching = false;
  airCursor.classList.remove("pinch");
});

// Magic Pad
const padCanvas = document.getElementById("pad-canvas");
const padCtx = padCanvas.getContext("2d");
padCtx.lineCap = "round";
padCtx.lineJoin = "round";
padCtx.lineWidth = 4;
padCtx.strokeStyle = "#ffffff";
let strokes = [];
let currentStroke = null;
let drawingPad = false;

function padPos(e) {
  const r = padCanvas.getBoundingClientRect();
  return { x: ((e.clientX - r.left) / r.width) * padCanvas.width, y: ((e.clientY - r.top) / r.height) * padCanvas.height, t: Date.now() };
}

padCanvas.addEventListener("mousedown", (e) => {
  drawingPad = true;
  currentStroke = [padPos(e)];
  strokes.push(currentStroke);
});

padCanvas.addEventListener("mousemove", (e) => {
  if (!drawingPad || !currentStroke) return;
  currentStroke.push(padPos(e));
  redrawPad();
});

window.addEventListener("mouseup", () => {
  drawingPad = false;
  currentStroke = null;
});

function redrawPad(trimMs = 0) {
  padCtx.clearRect(0, 0, padCanvas.width, padCanvas.height);
  const cutoff = Date.now() - trimMs;
  for (const stroke of strokes) {
    const pts = trimMs ? stroke.filter((p) => p.t < cutoff) : stroke;
    if (pts.length < 2) continue;
    padCtx.beginPath();
    padCtx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) padCtx.lineTo(pts[i].x, pts[i].y);
    padCtx.stroke();
  }
}

function exportMagicPad() {
  redrawPad(400);
  const link = document.createElement("a");
  link.download = "glyd-magic-pad.png";
  link.href = padCanvas.toDataURL("image/png");
  link.click();
  document.getElementById("pad-status").textContent = "Exported glyd-magic-pad.png";
  logEvent("Exported glyd-magic-pad.png");
}

document.getElementById("btn-pad-clear").addEventListener("click", () => {
  strokes = [];
  redrawPad();
});
document.getElementById("btn-pad-export").addEventListener("click", exportMagicPad);

// Mossy
const mossyOverlay = document.getElementById("mossy-overlay");
const mossyStatus = document.getElementById("mossy-status");

function setMossy(val) {
  state.mossy = Math.max(0, Math.min(100, val));
  mossyOverlay.style.opacity = state.mossy / 100;
  mossyStatus.textContent = `${state.mossy}%`;
  saveState();
}

document.getElementById("btn-mossy-grow").addEventListener("click", () => setMossy(state.mossy + 25));
document.getElementById("btn-mossy-clear").addEventListener("click", () => setMossy(0));

// Gesture Event Bus
let palmHoldTimer = null;
let thumbsHoldTimer = null;
let lastLoggedGesture = "";
let lastLoggedAt = 0;

function emitGesture(name) {
  const now = performance.now();
  gesturePill.textContent = `GESTURE: ${name}`;
  document.querySelectorAll("#checklist li").forEach((li) => {
    if (li.dataset.g === name) li.style.color = "#22c55e";
  });
  if (name !== lastLoggedGesture || now - lastLoggedAt > 900) {
    logEvent(`Gesture -> ${name}`);
    lastLoggedGesture = name;
    lastLoggedAt = now;
  }
  if (name === "OPEN_PALM" && state.mossy > 0) {
    clearTimeout(palmHoldTimer);
    palmHoldTimer = setTimeout(() => {
      setMossy(0);
      logEvent("Mossy cleared via Open Palm");
    }, 2000);
  }
  if (name === "THUMBS_UP") {
    clearTimeout(thumbsHoldTimer);
    thumbsHoldTimer = setTimeout(exportMagicPad, 1000);
  }
  if (activeGame === "dino") {
    if (name === "PINCH" && dino.y === 0) dino.vy = 11;
    if (name === "FIST") dino.duck = true;
    if (name === "OPEN_PALM") dino.duck = false;
  }
  if (activeGame === "darts" && name === "PINCH") {
    popBalloonAtCanvasPointer();
  }
  if (activeGame === "duel") {
    const map = { FIST: "ROCK", OPEN_PALM: "PAPER", PEACE: "SCISSORS" };
    if (map[name]) playDuel(map[name]);
  }
  state.macros.filter((m) => m.trigger === name).forEach((m) => logEvent(`Macro ran: ${m.name}`));
}

// Unified 5-Game Arcade
const gCanvas = document.getElementById("game-canvas");
const gCtx = gCanvas.getContext("2d");
const gameHint = document.getElementById("game-hint");
let activeGame = "dino";
let score = 0;
const dino = { x: 80, y: 0, vy: 0, duck: false, obsX: 680 };
let balloons = Array.from({ length: 5 }, (_, i) => ({ x: 120 + i * 120, y: 120 + (i % 2) * 90, r: 24 }));
let fruits = [
  { x: 240, y: 360, vx: 1.5, vy: -11, r: 22 },
  { x: 480, y: 360, vx: -1.4, vy: -12, r: 22 }
];
let slashTrail = [];
let glider = { y: 180, ringX: 700, ringY: 160 };
let duelResult = "Pick Fist (Rock), Open Palm (Paper), or Peace (Scissors)";

const hints = {
  dino: "Dino: Pinch / Click to jump, Fist (F) to duck, Open Palm (O) to stand.",
  darts: "Balloon Darts: Aim with pointer/finger and Pinch / Click to pop targets.",
  chop: "Chop: Sweep cursor/finger across rising targets to slice.",
  glide: "Glide: Move cursor/finger vertically to steer through rings.",
  duel: "Duel vs GLYD AI: Show Fist (F), Open Palm (O), or Peace (V)."
};

function canvasPointer() {
  const r = gCanvas.getBoundingClientRect();
  return {
    x: ((pointerX - r.left) / Math.max(1, r.width)) * gCanvas.width,
    y: ((pointerY - r.top) / Math.max(1, r.height)) * gCanvas.height
  };
}

function popBalloonAtCanvasPointer() {
  const p = canvasPointer();
  for (const b of balloons) {
    if (Math.hypot(p.x - b.x, p.y - b.y) <= b.r + 14) {
      score += 1;
      b.x = 80 + Math.random() * 560;
      b.y = 60 + Math.random() * 240;
      document.getElementById("game-score").textContent = `Score: ${score}`;
    }
  }
}

function playDuel(player) {
  const moves = ["ROCK", "PAPER", "SCISSORS"];
  const ai = moves[Math.floor(Math.random() * moves.length)];
  const beats = { ROCK: "SCISSORS", PAPER: "ROCK", SCISSORS: "PAPER" };
  if (player === ai) duelResult = `GLYD AI: ${ai} — Tie`;
  else if (beats[player] === ai) {
    score += 1;
    duelResult = `GLYD AI: ${ai} — You Win (${player})`;
  } else {
    duelResult = `GLYD AI: ${ai} — GLYD AI Wins`;
  }
  document.getElementById("game-score").textContent = `Score: ${score}`;
}

document.querySelectorAll(".game-btn").forEach((b) => {
  b.addEventListener("click", () => {
    document.querySelectorAll(".game-btn").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    activeGame = b.dataset.game;
    gameHint.textContent = hints[activeGame] || "";
  });
});

gCanvas.addEventListener("mousedown", () => emitGesture("PINCH"));

setInterval(() => {
  gCtx.clearRect(0, 0, gCanvas.width, gCanvas.height);
  const ptr = canvasPointer();

  if (activeGame === "duel") {
    gCtx.fillStyle = "#f3f5f8";
    gCtx.font = "20px sans-serif";
    gCtx.fillText(duelResult, 40, 180);
    return;
  }
  if (activeGame === "darts") {
    for (const b of balloons) {
      gCtx.beginPath();
      gCtx.arc(b.x, b.y, b.r, 0, Math.PI * 2);
      gCtx.fillStyle = "#ef4444";
      gCtx.fill();
    }
    gCtx.strokeStyle = "#ffffff";
    gCtx.beginPath();
    gCtx.arc(ptr.x, ptr.y, 12, 0, Math.PI * 2);
    gCtx.stroke();
    return;
  }
  if (activeGame === "chop") {
    slashTrail.push({ x: ptr.x, y: ptr.y });
    if (slashTrail.length > 10) slashTrail.shift();
    for (const f of fruits) {
      f.x += f.vx;
      f.y += f.vy;
      f.vy += 0.35;
      if (f.y > 390) {
        f.y = 360;
        f.x = 120 + Math.random() * 480;
        f.vy = -11.5;
      }
      if (Math.hypot(ptr.x - f.x, ptr.y - f.y) < f.r + 12) {
        score += 1;
        document.getElementById("game-score").textContent = `Score: ${score}`;
        f.y = 360;
        f.x = 120 + Math.random() * 480;
        f.vy = -11.5;
      }
      gCtx.beginPath();
      gCtx.arc(f.x, f.y, f.r, 0, Math.PI * 2);
      gCtx.fillStyle = "#22c55e";
      gCtx.fill();
    }
    if (slashTrail.length > 1) {
      gCtx.strokeStyle = "#ffffff";
      gCtx.lineWidth = 3;
      gCtx.beginPath();
      gCtx.moveTo(slashTrail[0].x, slashTrail[0].y);
      for (const s of slashTrail) gCtx.lineTo(s.x, s.y);
      gCtx.stroke();
    }
    return;
  }
  if (activeGame === "glide") {
    glider.y += (ptr.y - glider.y) * 0.15;
    glider.ringX -= 6;
    if (glider.ringX < -20) {
      if (Math.abs(glider.y - glider.ringY) < 42) {
        score += 1;
        document.getElementById("game-score").textContent = `Score: ${score}`;
      }
      glider.ringX = 720;
      glider.ringY = 60 + Math.random() * 240;
    }
    gCtx.strokeStyle = "#f59e0b";
    gCtx.lineWidth = 4;
    gCtx.beginPath();
    gCtx.ellipse(glider.ringX, glider.ringY, 14, 42, 0, 0, Math.PI * 2);
    gCtx.stroke();
    gCtx.fillStyle = "#ffffff";
    gCtx.fillRect(90, glider.y - 10, 28, 20);
    return;
  }
  // Default: Dino
  dino.y += dino.vy;
  if (dino.y > 0) dino.vy -= 0.65;
  else {
    dino.y = 0;
    dino.vy = 0;
  }
  dino.obsX -= 6;
  if (dino.obsX < -20) {
    dino.obsX = 720;
    score += 1;
    document.getElementById("game-score").textContent = `Score: ${score}`;
  }
  gCtx.fillStyle = "#232a38";
  gCtx.fillRect(0, 300, 720, 2);
  gCtx.fillStyle = "#ffffff";
  const h = dino.duck ? 24 : 44;
  gCtx.fillRect(dino.x, 300 - dino.y - h, 34, h);
  gCtx.fillStyle = "#ef4444";
  gCtx.fillRect(dino.obsX, 264, 24, 36);
}, 30);

// Macros & Settings
const macroList = document.getElementById("macro-list");

function renderMacros() {
  macroList.innerHTML = state.macros.map((m) => `<li><strong>${m.trigger}</strong> → ${m.name}</li>`).join("");
}

document.getElementById("btn-macro-add").addEventListener("click", () => {
  const name = document.getElementById("macro-name").value.trim() || "Custom Macro";
  const trigger = document.getElementById("macro-trigger").value;
  state.macros.push({ trigger, name });
  saveState();
  renderMacros();
});

const earInput = document.getElementById("ear-thresh");
earInput.value = state.earThreshold;
earInput.addEventListener("change", () => {
  state.earThreshold = parseFloat(earInput.value) || 0.21;
  saveState();
});

document.getElementById("btn-reset-state").addEventListener("click", () => {
  localStorage.removeItem(STORAGE_KEY);
  state = { ...defaultState };
  earInput.value = state.earThreshold;
  renderTimer();
  renderMacros();
  setMossy(0);
  logEvent("Local state reset");
});

// Keyboard shortcuts
window.addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT"].includes(document.activeElement.tagName)) return;
  const k = e.key.toLowerCase();
  if (k === " ") {
    e.preventDefault();
    triggerBlinkScroll();
  } else if (k === "f") emitGesture("FIST");
  else if (k === "o") emitGesture("OPEN_PALM");
  else if (k === "v") emitGesture("PEACE");
  else if (k === "t") emitGesture("THUMBS_UP");
});

renderTimer();
renderMacros();
setMossy(state.mossy);
cursorBtn.textContent = `Air Cursor: ${state.airCursor ? "ON" : "OFF"}`;
blinkBtn.textContent = `Blink Scroll: ${state.blinkScroll ? "ON" : "OFF"}`;
airCursor.classList.toggle("hidden", !state.airCursor);
