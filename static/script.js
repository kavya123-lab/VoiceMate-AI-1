"use strict";

/* =====================================================================
   VoiceMate AI - browser code
   1. Settings and state   2. Small helpers      3. Server calls
   4. Chat messages        5. Audio player       6. Recording and WAV
   7. Waveform             8. Ask a question     9. History, stats and voice sessions
   10. Page controls and start-up
   ===================================================================== */

/* ---------- 1. Settings and state ---------- */
const TARGET_RATE = 16000;          // Prisma accepts 8-44.1 kHz; 16 kHz is plenty for speech
const MIN_SECONDS = 0.5;            // shorter recordings are rejected before upload
//const SILENCE_PEAK = 0.01;  
const SILENCE_PEAK = 0.015;                // quieter than this = nothing was heard
const REQUEST_TIMEOUT_MS = 90000;

const state = {
  lang: "auto",
  voiceOutput: true,
  conversationId: null,             // null = a new conversation is created on the first question
  activeView: "home",
  busy: false,
  recording: false,
  inCall: false,
  callPhase: "idle",
  maxSeconds: 30,
  langNames: { en: "English", hi: "Hindi", gu: "Gujarati" },
  handoff: null,
  aiPaused: false,
  endedCall: false,
};

let pendingRecordingId = null;      // the saved recording that belongs to the question being asked
const seenMessageIds = new Set();
let handoffPollTimer = null;
let lastSyncedMsgId = 0;
let lastCustomerSigId = 0;
let customerPc = null;
let customerPcHandoffId = null;
let customerExtraMicStream = null;

const $ = (id) => document.getElementById(id);
const chatEl = $("chat-messages");
const welcomeEl = $("welcome");
const textInput = $("text-input");
const sendBtn = $("send-btn");
const micBtn = $("mic-btn");
const micIcon = $("mic-icon");
const micHint = $("mic-hint");
const recTimer = $("rec-timer");
const player = $("player");
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/* ---------- 2. Small helpers ---------- */
function loadPref(key, fallback) {
  try {
    const value = localStorage.getItem(key);
    return value === null ? fallback : value;
  } catch { return fallback; }
}
function savePref(key, value) {
  try { localStorage.setItem(key, value); } catch { /* storage may be blocked: ignore */ }
}

function el(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;   // textContent (never innerHTML) keeps user text safe
  return node;
}

const SVG_NS = "http://www.w3.org/2000/svg";
function makeIcon(name, size = 16, fill = false) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", fill ? "icon icon-fill" : "icon");
  svg.setAttribute("width", size);
  svg.setAttribute("height", size);
  const use = document.createElementNS(SVG_NS, "use");
  use.setAttribute("href", `#i-${name}`);
  svg.appendChild(use);
  return svg;
}
function setIcon(svg, name) { svg.querySelector("use").setAttribute("href", `#i-${name}`); }

function formatTime(seconds) {
  if (!Number.isFinite(seconds)) seconds = 0;
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

/* Status pill (top right of the voice card) */
let statusResetTimer = null;
function setStatus(kind, text) {
  clearTimeout(statusResetTimer);
  $("status-pill").dataset.state = kind;
  $("status-text").textContent = text;
}
function isPlaying() { return Boolean(player.src) && !player.paused && !player.ended; }
function restStatus() {
  if (state.aiPaused) {
    setStatus("speaking", "Manager live");
    return;
  }
  if (state.inCall) {
    if (state.callPhase === "speaking") setStatus("speaking", "Agent speaking");
    else if (state.callPhase === "processing") setStatus("processing", "Thinking");
    else if (state.callPhase === "capturing") setStatus("recording", "Listening");
    else if (state.callPhase === "listening") setStatus("ready", "Call active");
    return;
  }
  if (state.recording || state.busy) return;
  if (isPlaying()) setStatus("speaking", "Speaking");
  else setStatus("ready", "Ready");
}

/* Error and info messages */
let toastTimer = null;
function showToast(message, kind = "error") {
  const toast = $("toast");
  toast.textContent = message;
  toast.classList.toggle("is-info", kind === "info");
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { toast.hidden = true; }, 7000);
}
function showError(message) {
  showToast(message, "error");
  setStatus("error", "Needs attention");
  statusResetTimer = setTimeout(restStatus, 3500);
}

function setBusy(flag) {
  state.busy = flag;
  sendBtn.disabled = flag;
  micBtn.disabled = flag || state.inCall;
  micBtn.classList.toggle("is-busy", flag);
}

/* ---------- 3. Server calls ---------- */
class ApiProblem extends Error {
  constructor(message, code) { super(message); this.code = code; }
}

async function api(path, options = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  let response;
  try {
    response = await fetch(path, { ...options, signal: controller.signal });
  } catch (error) {
    if (error.name === "AbortError") {
      throw new ApiProblem("That took too long. Please try again.", "timeout");
    }
    throw new ApiProblem("Can’t reach the server. Check your connection and try again.", "network");
  } finally {
    clearTimeout(timer);
  }

  let data = null;
  try { data = await response.json(); } catch { /* not JSON */ }

  if (!response.ok || !data || data.success === false) {
    const info = (data && data.error) || {};
    throw new ApiProblem(info.message || "Something went wrong. Please try again.", info.code || "error");
  }
  return data;
}

function base64ToBlob(base64, mime) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new Blob([bytes], { type: mime });
}

/* ---------- 4. Chat messages ---------- */
function scrollChat() { chatEl.scrollTop = chatEl.scrollHeight; }

function makeListenButton(messageId, conversationId, text) {
  const btn = el("button", "listen-btn");
  btn.type = "button";
  btn.dataset.messageId = String(messageId);
  btn.append(makeIcon("speaker", 14), el("span", "", "Listen"));
  btn.addEventListener("click", () => onListen(btn, messageId, conversationId, text));
  return btn;
}

function makeHandoffAudioButton(handoffId, audioId, text) {
  const btn = el("button", "listen-btn");
  btn.type = "button";
  btn.dataset.messageId = `h-${audioId}`;
  btn.append(makeIcon("speaker", 14), el("span", "", "Listen"));
  btn.addEventListener("click", async () => {
    const key = `h-${audioId}`;
    if (currentMessageId === key && player.src) {
      if (player.paused) player.play().catch(() => { }); else player.pause();
      return;
    }
    try {
      if (!audioCache.has(key)) {
        const res = await fetch(`/api/handoffs/${handoffId}/audio/${audioId}`);
        if (!res.ok) throw new Error("Audio clip unavailable.");
        audioCache.set(key, await res.blob());
      }
      await playBlob(audioCache.get(key), key, `Manager: ${text.slice(0, 50)}`);
    } catch (err) {
      showToast(err.message);
    }
  });
  return btn;
}

function addMessage({
  role,
  text,
  id = null,
  conversationId = null,
  inputType = "text",
  rag = null,
  senderType = null,
  senderName = "",
  audioId = null,
  handoffId = null,
}) {
  if (id !== null && id !== undefined) {
    if (seenMessageIds.has(id)) return null;
    seenMessageIds.add(id);
    if (typeof id === "number" && id > lastSyncedMsgId) lastSyncedMsgId = id;
  }

  const row = el("div", `msg ${role === "user" ? "msg-user" : "msg-ai"}`);

  const avatar = el("span", "avatar");
  avatar.appendChild(makeIcon(role === "user" || senderType === "manager" ? "user" : "wave", 20));

  const bubble = el("div", "bubble");
  bubble.appendChild(el("p", "", text));

  if (role === "user" && inputType === "voice") {
    const meta = el("div", "bubble-meta");
    const tag = el("span", "bubble-tag");
    tag.append(makeIcon("mic", 12), "Heard by Prisma");
    meta.appendChild(tag);
    bubble.appendChild(meta);
  }
  if (role === "assistant" && id !== null) {
    const meta = el("div", "bubble-meta");
    if (senderType === "manager") {
      const mTag = el("span", "bubble-tag bubble-tag-manager");
      mTag.textContent = senderName ? `Manager: ${senderName}` : "Manager";
      meta.appendChild(mTag);
      if (audioId && handoffId) {
        meta.appendChild(makeHandoffAudioButton(handoffId, audioId, text));
      } else {
        meta.appendChild(makeListenButton(id, conversationId, text));
      }
    } else {
      meta.appendChild(makeListenButton(id, conversationId, text));
      if (rag && rag.used && Array.isArray(rag.sources) && rag.sources.length) {
        const src = rag.sources[0];
        const tag = el("span", "bubble-tag bubble-tag-rag");
        tag.textContent = `KB: ${src.filename || "Doc"} (p.${src.page || 1})`;
        meta.appendChild(tag);
      }
    }
    bubble.appendChild(meta);
  }

  row.append(avatar, bubble);
  chatEl.appendChild(row);
  scrollChat();
  return row;
}

function addTyping() {
  const row = el("div", "msg msg-ai");
  const avatar = el("span", "avatar");
  avatar.appendChild(makeIcon("wave", 20));
  const bubble = el("div", "bubble");
  const dots = el("span", "typing");
  dots.setAttribute("aria-label", "VoiceMate AI is thinking");
  dots.append(el("span"), el("span"), el("span"));
  bubble.appendChild(dots);
  row.append(avatar, bubble);
  chatEl.appendChild(row);
  scrollChat();
  return row;
}

function addNote(messageRow, text) {
  const bubble = messageRow.querySelector(".bubble");
  if (bubble) bubble.appendChild(el("p", "bubble-note", text));
}

function showNewConversationView() {
  chatEl.replaceChildren(welcomeEl);
  scrollChat();
}

/* ---------- 5. Audio player ---------- */
// Keys: an answer's message id (a number), or "rec-<id>" for a saved voice recording
const audioCache = new Map();       // key -> audio, so nothing is downloaded or generated twice
let currentUrl = null;
let currentMessageId = null;

function refreshListenButtons() {
  // "Listen" buttons under each answer
  document.querySelectorAll(".listen-btn").forEach((btn) => {
    if (btn.classList.contains("is-loading")) return;
    const playing = isPlaying() && String(currentMessageId) === btn.dataset.messageId;
    btn.classList.toggle("is-playing", playing);
    btn.lastChild.textContent = playing ? "Pause" : "Listen";
    setIcon(btn.firstChild, playing ? "pause" : "speaker");
  });

  // Play buttons in "Saved recordings"
  document.querySelectorAll(".session-row").forEach((row) => {
    const playing = isPlaying() && currentMessageId === `conv-${row.dataset.id}`;
    row.classList.toggle("is-playing", playing);
    setIcon(row.querySelector(".round-btn svg"), playing ? "pause" : "play");
  });
}

let sharedTtsCtx = null;
let sharedTtsSource = null;

function ensureSharedTtsCtx() {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx) return null;
  if (!sharedTtsCtx || sharedTtsCtx.state === "closed") {
    sharedTtsCtx = new AudioCtx();
  }
  if (sharedTtsCtx.state === "suspended") {
    sharedTtsCtx.resume().catch(() => { });
  }
  return sharedTtsCtx;
}

function stopSharedTtsSource() {
  if (sharedTtsSource) {
    sharedTtsSource.onended = null;
    try { sharedTtsSource.stop(); } catch { /* ignore */ }
    try { sharedTtsSource.disconnect(); } catch { /* ignore */ }
    sharedTtsSource = null;
  }
}

async function playBlob(blob, messageId, label) {
  stopSharedTtsSource();
  if (currentUrl) URL.revokeObjectURL(currentUrl);
  currentUrl = URL.createObjectURL(blob);
  currentMessageId = messageId;
  player.src = currentUrl;
  $("player-title").textContent = label;
  $("player-toggle").disabled = false;
  $("player-seek").disabled = false;
  try {
    await player.play();
  } catch (error) {
    if (error.name === "NotAllowedError") {
      // Fallback to gesture-unlocked Web Audio playback
      const ctx = ensureSharedTtsCtx();
      if (ctx) {
        try {
          if (ctx.state === "suspended") await ctx.resume();
          const buf = await ctx.decodeAudioData(await blob.arrayBuffer());
          const src = ctx.createBufferSource();
          src.buffer = buf;
          src.connect(ctx.destination);
          sharedTtsSource = src;
          setStatus("speaking", "Speaking");
          setWaveMode("pulse");
          src.onended = () => {
            if (sharedTtsSource === src) sharedTtsSource = null;
            restStatus();
            if (!state.recording && !state.inCall) setWaveMode("idle");
          };
          src.start(0);
          refreshListenButtons();
          return;
        } catch { /* fall through to toast */ }
      }
      showToast("Your browser blocked automatic playback. Tap the play button to listen.", "info");
    } else if (error.name !== "AbortError") {
      showToast("The audio couldn’t be played.");
    }
  }
  refreshListenButtons();
}

async function playAudioBlock(audio, messageId, label) {
  const blob = base64ToBlob(audio.base64, audio.mime);
  audioCache.set(messageId, blob);
  await playBlob(blob, messageId, label);
}

async function onListen(btn, messageId, conversationId, text) {
  if (currentMessageId === messageId && player.src) {       // same answer: play or pause
    if (player.paused) player.play().catch(() => { }); else player.pause();
    return;
  }
  const label = `Answer: ${text.length > 60 ? text.slice(0, 60) + "…" : text}`;
  if (audioCache.has(messageId)) {
    await playBlob(audioCache.get(messageId), messageId, label);
    return;
  }
  btn.classList.add("is-loading");
  btn.lastChild.textContent = "Loading…";
  try {
    const data = await api(`/api/conversations/${conversationId}/messages/${messageId}/speech`, { method: "POST" });
    await playAudioBlock(data.audio, messageId, label);
  } catch (error) {
    showToast(error.message);
  } finally {
    btn.classList.remove("is-loading");
    refreshListenButtons();
  }
}

function updateSeek() {
  const duration = player.duration;
  $("player-seek").value = Number.isFinite(duration) && duration > 0 ? (player.currentTime / duration) * 100 : 0;
  $("player-time").textContent = `${formatTime(player.currentTime)} / ${formatTime(duration)}`;
}

player.addEventListener("play", () => { setIcon($("player-icon"), "pause"); $("player-toggle").setAttribute("aria-label", "Pause"); refreshListenButtons(); restStatus(); });
player.addEventListener("pause", () => { setIcon($("player-icon"), "play"); $("player-toggle").setAttribute("aria-label", "Play"); refreshListenButtons(); restStatus(); });
player.addEventListener("ended", () => { setIcon($("player-icon"), "play"); refreshListenButtons(); restStatus(); if (!state.inCall) setWaveMode("idle"); });
player.addEventListener("timeupdate", updateSeek);
player.addEventListener("loadedmetadata", updateSeek);
player.addEventListener("play", () => { if (!state.recording && state.callPhase !== "capturing") setWaveMode("pulse"); });
player.addEventListener("pause", () => { if (!state.recording && !state.inCall) setWaveMode("idle"); });

function resetPlayerToGreeting() {
  stopSharedTtsSource();
  player.pause();
  player.removeAttribute("src");
  player.load();
  if (currentUrl) {
    URL.revokeObjectURL(currentUrl);
    currentUrl = null;
  }
  currentMessageId = "default-greeting";
  const toggleBtn = $("player-toggle");
  const seekEl = $("player-seek");
  const titleEl = $("player-title");
  const timeEl = $("player-time");
  if (toggleBtn) toggleBtn.disabled = false;
  if (seekEl) {
    seekEl.value = 0;
    seekEl.disabled = true;
  }
  if (titleEl) titleEl.textContent = "Welcome greeting — press play to listen.";
  if (timeEl) timeEl.textContent = "0:00";
  setIcon($("player-icon"), "play");
  refreshListenButtons();
}

async function playDefaultGreeting() {
  const key = "default-greeting";
  if (currentMessageId === key && player.src) {
    if (player.paused) player.play().catch(() => { }); else player.pause();
    return;
  }
  const toggleBtn = $("player-toggle");
  if (toggleBtn) toggleBtn.disabled = true;
  $("player-title").textContent = "Loading welcome greeting…";
  try {
    if (audioCache.has(key)) {
      await playBlob(audioCache.get(key), key, "Greeting");
      return;
    }
    const data = await api("/api/greeting", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ language: state.lang, voice_output: true }),
    });
    if (data.audio) {
      const label = `Greeting: ${data.text.length > 50 ? data.text.slice(0, 50) + "…" : data.text}`;
      await playAudioBlock(data.audio, key, label);
    } else {
      throw new Error(data.audio_error || "Greeting audio is unavailable.");
    }
  } catch (error) {
    $("player-title").textContent = "Welcome greeting — press play to listen.";
    showToast(error.message);
  } finally {
    if (toggleBtn) toggleBtn.disabled = false;
  }
}

function updatePlayConvButton() {
  const btn = $("play-conv-btn");
  if (!btn) return;
  btn.hidden = !state.conversationId || state.inCall;
}

$("player-toggle").addEventListener("click", () => {
  if (!player.src) {
    if (state.conversationId) {
      playSession(state.conversationId, "Conversation recording");
    } else {
      playDefaultGreeting();
    }
    return;
  }
  if (player.paused) player.play().catch(() => { }); else player.pause();
});
$("player-seek").addEventListener("input", (event) => {
  if (Number.isFinite(player.duration)) player.currentTime = (event.target.value / 100) * player.duration;
});
if ($("play-conv-btn")) {
  $("play-conv-btn").addEventListener("click", () => {
    if (!state.conversationId || state.inCall) return;
    ensureSharedTtsCtx();
    playSession(state.conversationId, "Full conversation recording", $("play-conv-btn"));
  });
}

/* ---------- 6. Recording and WAV conversion ---------- */
let mediaStream = null;
let recorder = null;
let recordedChunks = [];
let recordCtx = null;
let analyser = null;
let freqData = null;
let timerId = null;
let recordStart = 0;
let recordLang = "en";

function micErrorMessage(error) {
  switch (error && error.name) {
    case "NotAllowedError":
    case "SecurityError":
    case "PermissionDeniedError":
      return "Microphone access is blocked. Click the lock icon in the address bar, allow the microphone, and try again.";
    case "NotFoundError":
    case "DevicesNotFoundError":
      return "No microphone was found. Connect one and try again.";
    case "NotReadableError":
      return "Your microphone is being used by another app. Close it and try again.";
    default:
      return "The microphone couldn’t be started. You can still type your question.";
  }
}

async function startRecording() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !window.MediaRecorder) {
    showError("Voice recording isn’t available here. It needs a modern browser and a secure (https) page. You can still type your question.");
    return;
  }
  if (!player.paused) player.pause();   // never record the assistant’s own voice

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
  } catch (error) {
    showError(micErrorMessage(error));
    return;
  }

  recordLang = state.lang;
  recordedChunks = [];
  recorder = new MediaRecorder(mediaStream);
  recorder.addEventListener("dataavailable", (event) => { if (event.data.size > 0) recordedChunks.push(event.data); });
  recorder.start();

  // The analyser only feeds the waveform. It is not connected to the speakers (no echo).
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  recordCtx = new AudioCtx();
  recordCtx.resume().catch(() => { });
  analyser = recordCtx.createAnalyser();
  analyser.fftSize = 256;
  freqData = new Uint8Array(analyser.frequencyBinCount);
  recordCtx.createMediaStreamSource(mediaStream).connect(analyser);

  state.recording = true;
  micBtn.classList.add("is-recording");
  micBtn.setAttribute("aria-pressed", "true");
  micBtn.setAttribute("aria-label", "Stop recording");
  setIcon(micIcon, "stop");
  micHint.textContent = "Listening… tap again when you’re done.";
  setStatus("recording", "Recording");
  setWaveMode("live");

  recordStart = performance.now();
  recTimer.hidden = false;
  recTimer.textContent = `0:00 of ${formatTime(state.maxSeconds)}`;
  timerId = setInterval(() => {
    const elapsed = (performance.now() - recordStart) / 1000;
    recTimer.textContent = `${formatTime(elapsed)} of ${formatTime(state.maxSeconds)}`;
    if (elapsed >= state.maxSeconds) stopRecording();   // Gnani allows 30 seconds at most
  }, 200);
}

function releaseMicrophone() {
  clearInterval(timerId);
  if (mediaStream) mediaStream.getTracks().forEach((track) => track.stop());
  if (recordCtx) recordCtx.close().catch(() => { });
  mediaStream = null; recordCtx = null; analyser = null;
}

function stopRecording() {
  if (!state.recording || !recorder) return;
  state.recording = false;

  micBtn.classList.remove("is-recording");
  micBtn.setAttribute("aria-pressed", "false");
  micBtn.setAttribute("aria-label", "Start recording");
  setIcon(micIcon, "mic");
  recTimer.hidden = true;
  setWaveMode("pulse");

  const mimeType = recorder.mimeType;
  recorder.addEventListener("stop", () => {
    releaseMicrophone();
    processRecording(new Blob(recordedChunks, { type: mimeType }), recordLang);
  }, { once: true });
  recorder.stop();
}

/* Turn any browser recording (WebM, MP4...) into a mono 16 kHz WAV that Prisma accepts */
async function toWav16k(blob) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const OfflineCtx = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  const arrayBuffer = await blob.arrayBuffer();

  const ctx = new AudioCtx();
  let decoded;
  try {
    decoded = await new Promise((resolve, reject) => {
      const maybePromise = ctx.decodeAudioData(arrayBuffer, resolve, reject);
      if (maybePromise && maybePromise.catch) maybePromise.catch(() => { });
    });
  } finally {
    ctx.close().catch(() => { });
  }

  const frames = Math.max(1, Math.ceil(decoded.duration * TARGET_RATE));
  const offline = new OfflineCtx(1, frames, TARGET_RATE);       // 1 channel = mono
  const source = offline.createBufferSource();
  source.buffer = decoded;
  source.connect(offline.destination);
  source.start();
  const rendered = await offline.startRendering();

  let samples = rendered.getChannelData(0);
  samples = samples.slice(0, Math.floor(state.maxSeconds * TARGET_RATE));   // never longer than the limit

  let peak = 0;
  let sumSq = 0;
  for (let i = 0; i < samples.length; i++) {
    const value = Math.abs(samples[i]);
    if (value > peak) peak = value;
    sumSq += samples[i] * samples[i];
  }
  const rms = samples.length ? Math.sqrt(sumSq / samples.length) : 0;
  return { blob: encodeWav(samples, TARGET_RATE), duration: samples.length / TARGET_RATE, peak, rms };
}

function encodeWav(samples, sampleRate) {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const writeText = (offset, text) => { for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i)); };

  writeText(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true);
  writeText(8, "WAVE"); writeText(12, "fmt ");
  view.setUint32(16, 16, true);              // size of the format block
  view.setUint16(20, 1, true);               // 1 = plain PCM
  view.setUint16(22, 1, true);               // 1 channel (mono)
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);  // bytes per second
  view.setUint16(32, 2, true);               // bytes per sample
  view.setUint16(34, 16, true);              // 16 bits
  writeText(36, "data"); view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([view], { type: "audio/wav" });
}

async function processRecording(rawBlob, lang) {
  setBusy(true);
  setStatus("processing", "Transcribing");
  micHint.textContent = "Working on it…";

  try {
    if (rawBlob.size === 0) throw new ApiProblem("Nothing was recorded. Please try again.", "empty_audio");

    let wav;
    try {
      wav = await toWav16k(rawBlob);
    } catch {
      throw new ApiProblem("This browser couldn’t read the recording. Try Chrome or Edge, or type your question.", "decode");
    }
    if (wav.duration < MIN_SECONDS) {
      throw new ApiProblem("That was too short. Tap the microphone, speak for a little longer, then tap again.", "too_short");
    }
    if (wav.peak < SILENCE_PEAK || wav.rms < 0.004) {   // checked here so silent/noisy audio never costs credits
      throw new ApiProblem("I couldn’t hear clear speech. Check your microphone or reduce background noise and try again.", "silent");
    }

    const form = new FormData();
    form.append("audio", wav.blob, "recording.wav");
    form.append("language", lang);
    const data = await api("/api/transcribe", { method: "POST", body: form });

    pendingRecordingId = data.recording_id || null;   // the server saved this recording for "Recent voice sessions"
    setBusy(false);
    await askQuestion(data.text, "voice", data.language || state.lang);
  } catch (error) {
    setBusy(false);
    showError(error.message);
  } finally {
    micHint.textContent = "Tap the microphone and ask your question.";
    if (!state.recording) setWaveMode(isPlaying() ? "pulse" : "idle");
  }
}

/* ---------- 7. Waveform (canvas) ---------- */
const canvas = $("waveform");
const g = canvas.getContext("2d");
let waveMode = "idle";
let rafId = null;

// Waveform colours come from the theme in style.css (--wave-edge and --wave-core)
const themeStyle = getComputedStyle(document.documentElement);
const waveColors = {
  edge: themeStyle.getPropertyValue("--wave-edge").trim() || "#4fd1c5",
  core: themeStyle.getPropertyValue("--wave-core").trim() || "#f6a723",
};

function sizeCanvas() {
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(canvas.clientWidth * ratio);
  canvas.height = Math.round(canvas.clientHeight * ratio);
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
}

function drawWave(time) {
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  g.clearRect(0, 0, w, h);

  const barW = 4, gap = 6, step = barW + gap;
  const count = Math.max(3, Math.floor(w / step));
  const mid = (count - 1) / 2;
  const startX = (w - count * step + gap) / 2;

  const gradient = g.createLinearGradient(0, 0, w, 0);
  gradient.addColorStop(0, waveColors.edge);
  gradient.addColorStop(0.5, waveColors.core);
  gradient.addColorStop(1, waveColors.edge);
  g.fillStyle = gradient;

  const live = waveMode === "live" && analyser;
  if (live) analyser.getByteFrequencyData(freqData);

  for (let i = 0; i < count; i++) {
    const d = Math.abs(i - mid) / mid;              // 0 at the centre, 1 at the edges
    let level;
    if (live) {
      level = Math.min(1, Math.pow(freqData[1 + Math.floor(d * 35)] / 255, 0.8) * 1.5);
    } else if (waveMode === "pulse") {
      level = reduceMotion ? 0.25 : 0.22 + 0.2 * Math.sin(time / 260 - d * 7);
    } else {
      level = 0.05 + 0.025 * Math.sin(i * 0.9);     // calm, nearly flat line when idle
    }
    const envelope = 1 - 0.55 * d;                  // taller near the microphone, like the design
    const barH = Math.max(4, level * envelope * h * 0.9);
    const x = startX + i * step;
    const y = (h - barH) / 2;
    g.beginPath();
    if (g.roundRect) g.roundRect(x, y, barW, barH, 2); else g.rect(x, y, barW, barH);
    g.fill();
  }
}

function waveLoop(time) {
  drawWave(time);
  rafId = waveMode === "idle" ? null : requestAnimationFrame(waveLoop);
}

function setWaveMode(mode) {
  waveMode = mode;
  if (mode === "idle" || (mode === "pulse" && reduceMotion)) {
    if (rafId) cancelAnimationFrame(rafId);
    rafId = null;
    drawWave(0);
  } else if (!rafId) {
    rafId = requestAnimationFrame(waveLoop);
  }
}

window.addEventListener("resize", () => { sizeCanvas(); drawWave(performance.now()); });

/* ---------- 8. Ask a question (typed or spoken) ---------- */
async function askQuestion(text, inputType, langOverride = null, customerDetails = null) {
  if (state.busy) return;
  const isNewConversation = !state.conversationId || state.endedCall;
  if (inputType === "text" && isNewConversation && (!customerDetails || !customerDetails.name || !customerDetails.whatsapp)) {
    openCustomerCallModal({
      title: "Customer Details",
      subtitle: "Enter your name and contact number to continue.",
      submitLabel: "Continue",
      onSubmit: (details) => askQuestion(text, inputType, langOverride, details),
      onCancel: () => { if (!textInput.value) textInput.value = text; },
    });
    return;
  }
  if (state.endedCall) {
    state.conversationId = null;
    state.endedCall = false;
    state.handoff = null;
    state.aiPaused = false;
    seenMessageIds.clear();
    lastSyncedMsgId = 0;
    renderHandoffBanner(null, null);
    updateTranscriptTools(null);
    showNewConversationView();
  }
  setBusy(true);
  setStatus("processing", "Thinking");
  setWaveMode("pulse");

  const userRow = addMessage({ role: "user", text, inputType });
  const typingRow = addTyping();

  try {
    const payload = {
      text,
      language: langOverride || state.lang,
      input_type: inputType,
      voice_output: state.voiceOutput,
      conversation_id: state.conversationId,
      recording_id: inputType === "voice" ? pendingRecordingId : null,   // links the saved recording to this question
    };
    if (customerDetails && customerDetails.name && customerDetails.whatsapp) {
      payload.customer_name = customerDetails.name;
      payload.customer_whatsapp = customerDetails.whatsapp;
    }
    const data = await api("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    typingRow.remove();
    state.conversationId = data.conversation.id;
    audioCache.delete(`conv-${state.conversationId}`);

    if (data.user_message && data.user_message.id) {
      seenMessageIds.add(data.user_message.id);
      if (data.user_message.id > lastSyncedMsgId) lastSyncedMsgId = data.user_message.id;
    }

    if (data.ai_paused) {
      updateTranscriptTools(data.conversation);
      syncHandoffState(data.handoff, data.conversation);
      refreshSidebar();
      return;
    }

    const answer = data.assistant_message;
    const answerRow = addMessage({
      role: "assistant",
      text: answer.content,
      id: answer.id,
      conversationId: data.conversation.id,
      rag: data.rag || null,
    });
    updateTranscriptTools(data.conversation);
    syncHandoffState(data.handoff, data.conversation);

    if (data.audio) {
      playAudioBlock(data.audio, answer.id, `Answer: ${answer.content.slice(0, 60)}…`);
    } else if (data.audio_error) {
      addNote(answerRow, `Voice unavailable: ${data.audio_error}`);   // the written answer still works
    }
    refreshSidebar();
  } catch (error) {
    typingRow.remove();
    userRow.remove();                              // nothing was saved, so nothing stays on screen
    if (!textInput.value) textInput.value = text;  // let the user retry with one click
    if (error.code === "not_found") {              // the server restarted, so it forgot this conversation
      state.conversationId = null;
      refreshSidebar();
      showError("This conversation was reset because the server restarted. Press send to ask again.");
    } else {
      showError(error.message);
    }
  } finally {
    pendingRecordingId = null;
    setBusy(false);
    restStatus();
    if (!isPlaying()) setWaveMode("idle");
  }
}

/* ---------- 9. History, stats and voice sessions ---------- */
async function loadStats() {
  try {
    const { stats } = await api("/api/stats");
    $("stat-conversations").textContent = stats.conversations;
    $("stat-questions").textContent = stats.questions;
    $("stat-voice").textContent = stats.voice_questions;
  } catch { /* the numbers simply stay as they are */ }
}

let cachedConversations = [];
let historyFilter = "all";

function renderHistory(conversations) {
  cachedConversations = Array.isArray(conversations) ? conversations : [];
  const badge = $("history-count-badge");
  if (badge) {
    badge.textContent = String(cachedConversations.length);
    badge.hidden = cachedConversations.length === 0;
  }

  const list = $("sessions-list");
  if (!list) return;
  list.replaceChildren();

  const filtered = cachedConversations.filter((conv) => {
    if (historyFilter === "call") return conv.session_type === "call";
    if (historyFilter === "chat") return conv.session_type !== "call";
    return true;
  });

  const emptyEl = $("sessions-empty");
  if (emptyEl) {
    emptyEl.textContent = cachedConversations.length && !filtered.length
      ? "No saved recordings match this filter."
      : "Your saved conversations will appear here.";
  }

  filtered.forEach((conv) => {
    const row = el("li", "session-row" + (conv.id === state.conversationId ? " is-active" : ""));
    row.dataset.id = conv.id;

    const play = el("button", "round-btn");
    play.type = "button";
    play.setAttribute("aria-label", `Play and open conversation: ${conv.title}`);
    play.appendChild(makeIcon("play", 18, true));
    play.addEventListener("click", (e) => {
      e.stopPropagation();
      openConversation(conv.id, { autoPlay: true });
    });

    const isCall = conv.session_type === "call";
    const langLabel = state.langNames[conv.language] || conv.language;
    const count = conv.message_count || 0;
    const timeText = formatDate(conv.updated_at || conv.created_at);
    const metaText = `${isCall ? "Voice Call" : "Chat"} · ${langLabel} · ${count} message${count === 1 ? "" : "s"} · ${timeText}`;

    const open = el("button", "session-text");
    open.type = "button";
    open.append(
      el("span", "session-title", conv.title),
      el("span", "session-meta", metaText)
    );
    open.addEventListener("click", () => openConversation(conv.id, { autoPlay: true }));

    const bars = el("span", "session-bars");
    bars.setAttribute("aria-hidden", "true");
    for (let k = 0; k < 22; k++) {
      const bar = document.createElement("i");
      bar.style.height = `${6 + Math.abs(Math.sin(conv.id * 13 + k * 1.7)) * 20}px`;
      bars.appendChild(bar);
    }

    const durSecs = conv.recording_duration && conv.recording_duration > 0
      ? conv.recording_duration
      : (conv.duration_seconds !== null && conv.duration_seconds !== undefined ? conv.duration_seconds : 0);

    const actions = el("div", "history-row-actions");
    const detailsBtn = el("button", "ghost-mini-btn history-details-btn", "Details");
    detailsBtn.type = "button";
    detailsBtn.setAttribute("aria-label", `View customer details for ${conv.title}`);
    detailsBtn.title = "Customer details";
    detailsBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      openHistoryDetailsModal(conv);
    });

    const dl = el("button", "history-download");
    dl.type = "button";
    dl.setAttribute("aria-label", `Download transcript: ${conv.title}`);
    dl.title = "Download transcript";
    dl.appendChild(makeIcon("download", 16));
    dl.addEventListener("click", (e) => {
      e.stopPropagation();
      window.location.href = `/api/conversations/${conv.id}/transcript?format=txt`;
    });

    const del = el("button", "session-delete");
    del.type = "button";
    del.setAttribute("aria-label", `Delete saved recording: ${conv.title}`);
    del.title = "Delete recording";
    del.appendChild(makeIcon("trash", 16));
    del.addEventListener("click", (e) => {
      e.stopPropagation();
      deleteConversation(conv.id);
    });

    actions.append(detailsBtn, dl, del);
    row.append(play, open, bars, el("span", "session-duration", formatTime(durSecs)), actions);
    list.appendChild(row);
  });
  refreshListenButtons();
}

function openHistoryDetailsModal(conv) {
  const sub = $("history-details-sub");
  const nameEl = $("hist-detail-name");
  const phoneEl = $("hist-detail-phone");
  if (sub) sub.textContent = `Conversation #${conv.id}`;
  if (nameEl) nameEl.textContent = (conv && conv.customer_name) ? conv.customer_name : "Not provided";
  if (phoneEl) {
    phoneEl.replaceChildren();
    if (conv && conv.customer_whatsapp) {
      const link = el("a", "handoff-phone-link", conv.customer_whatsapp);
      link.href = `tel:${conv.customer_whatsapp}`;
      phoneEl.appendChild(link);
    } else {
      phoneEl.textContent = "Not provided";
    }
  }
  openModal("history-details-modal");
}

async function loadHistory() {
  try {
    const { conversations } = await api("/api/conversations");
    renderHistory(conversations);
  } catch { /* leave the list as it is */ }
}

/* Recent voice sessions / Saved recordings: unified store for all text & speech conversations */
function formatDate(iso) {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? "" : d.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

async function loadSessions() {
  return loadHistory();
}

async function playSession(convId, title, btn = null) {
  const key = `conv-${convId}`;
  if (currentMessageId === key && player.src) {
    if (player.paused) player.play().catch(() => { }); else player.pause();
    return;
  }
  if (btn) btn.disabled = true;
  try {
    if (!audioCache.has(key)) {
      const response = await fetch(`/api/conversations/${convId}/audio`);
      if (!response.ok) {
        const err = await response.json().catch(() => null);
        throw new Error((err && err.error && err.error.message) || "Audio for this conversation is unavailable.");
      }
      audioCache.set(key, await response.blob());
    }
    const label = title && title.length > 60 ? `${title.slice(0, 60)}…` : (title || `Conversation #${convId}`);
    await playBlob(audioCache.get(key), key, label);
  } catch (error) {
    showToast(error.message);
  } finally {
    if (btn) btn.disabled = false;
  }
}

function refreshSidebar() { loadHistory(); loadStats(); }

function updateTranscriptTools(conv) {
  const dlBtn = $("download-transcript-btn");
  const banner = $("call-summary-banner");
  if (dlBtn) {
    dlBtn.hidden = !(conv && conv.id);
  }
  updatePlayConvButton();
  if (banner) {
    if (conv && conv.summary) {
      banner.replaceChildren();
      const title = el("strong", "", conv.duration_seconds !== null && conv.duration_seconds !== undefined
        ? `Call Summary (${formatTime(conv.duration_seconds)})`
        : "Call Summary");
      const text = el("span", "", conv.summary);
      banner.append(title, text);
      banner.hidden = false;
    } else {
      banner.hidden = true;
      banner.replaceChildren();
    }
  }
}

async function openConversation(id, { autoPlay = true } = {}) {
  if (state.busy || state.recording || state.inCall) return;
  try {
    const data = await api(`/api/conversations/${id}`);
    stopHandoffSync();
    state.conversationId = id;
    state.endedCall = Boolean(data.conversation && data.conversation.call_status === "ended");
    audioCache.clear();
    seenMessageIds.clear();
    lastSyncedMsgId = 0;
    chatEl.replaceChildren();
    let activeHandoff = null;
    try {
      const live = await api(`/api/conversations/${id}/live`);
      activeHandoff = live.handoff || null;
    } catch { /* ignore */ }
    data.messages.forEach((m) => addMessage({
      role: m.role,
      text: m.content,
      id: m.id,
      conversationId: id,
      inputType: m.input_type,
      senderType: m.sender_type,
      senderName: m.sender_name,
      audioId: m.audio_id,
      handoffId: activeHandoff ? activeHandoff.id : null,
    }));
    updateTranscriptTools(data.conversation);
    syncHandoffState(activeHandoff, data.conversation);
    switchView("home");
    closeSidebar();
    loadHistory();
    if (autoPlay && data.messages && data.messages.length) {
      ensureSharedTtsCtx();
      playSession(id, (data.conversation && data.conversation.title) || `Conversation #${id}`);
    } else {
      resetPlayerToGreeting();
    }
  } catch (error) {
    showError(error.message);
  }
}

async function deleteConversation(id) {
  if (state.inCall && id === state.conversationId) {
    showToast("End the active call before deleting this conversation.", "info");
    return;
  }
  if (!window.confirm("Delete this conversation? Its voice recordings will be deleted too. This can’t be undone.")) return;
  try {
    await api(`/api/conversations/${id}`, { method: "DELETE" });
    if (id === state.conversationId) startNewConversation();
    refreshSidebar();
  } catch (error) {
    showError(error.message);
  }
}

function startNewConversation() {
  if (state.recording || state.inCall) return;
  stopHandoffSync();
  audioCache.clear();
  seenMessageIds.clear();
  lastSyncedMsgId = 0;
  state.conversationId = null;
  state.endedCall = false;
  state.handoff = null;
  state.aiPaused = false;
  renderHandoffBanner(null, null);
  updateTranscriptTools(null);
  resetPlayerToGreeting();
  showNewConversationView();
  switchView("home");
  closeSidebar();
  loadHistory();
  textInput.focus();
}

function switchView(viewName) {
  const target = ["history", "manager"].includes(viewName) ? viewName : "home";
  state.activeView = target;

  const homeView = $("home-view");
  const historyView = $("history-view");
  const managerView = $("manager-view");
  if (homeView) homeView.hidden = target !== "home";
  if (historyView) historyView.hidden = target !== "history";
  if (managerView) managerView.hidden = target !== "manager";

  const navMap = [
    ["home", $("nav-home-btn")],
    ["history", $("nav-history-btn")],
    ["manager", $("nav-manager-btn")],
  ];
  navMap.forEach(([key, btn]) => {
    if (!btn) return;
    const active = target === key;
    btn.classList.toggle("is-active", active);
    if (active) btn.setAttribute("aria-current", "page");
    else btn.removeAttribute("aria-current");
  });

  closeSidebar();
  if (target === "home") {
    sizeCanvas();
    drawWave(performance.now());
  } else if (target === "history") {
    loadHistory();
  } else if (target === "manager" && managerDashboard) {
    managerDashboard.loadQueue();
  }
}

/* ---------- 10. Page controls and start-up ---------- */
function setLanguage(key) {
  if (!["en", "hi", "gu"].includes(key)) return;
  state.lang = key;
  savePref("voicemate_lang", key);
  document.querySelectorAll(".lang-card").forEach((card) => {
    const active = card.dataset.lang === key;
    card.classList.toggle("is-active", active);
    card.setAttribute("aria-checked", String(active));
  });
}

function openSidebar() {
  $("sidebar").classList.add("is-open");
  $("sidebar-overlay").hidden = false;
  $("menu-btn").setAttribute("aria-expanded", "true");
}
function closeSidebar() {
  $("sidebar").classList.remove("is-open");
  $("sidebar-overlay").hidden = true;
  $("menu-btn").setAttribute("aria-expanded", "false");
}

micBtn.addEventListener("click", () => {
  if (state.busy || state.inCall) return;
  ensureSharedTtsCtx();
  if (state.recording) stopRecording(); else startRecording();
});

$("chat-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = textInput.value.trim();
  if (!text) return;
  if (state.recording) { showToast("Finish your recording first, then send.", "info"); return; }
  ensureSharedTtsCtx();
  textInput.value = "";
  if (state.inCall) {
    interruptAgentPlayback();
    clearSilenceTimer();
    executeCallTurn({ text });
    return;
  }
  askQuestion(text, "text");
});

document.querySelectorAll(".lang-card").forEach((card) => {
  card.addEventListener("click", () => setLanguage(card.dataset.lang));
});

$("voice-toggle").addEventListener("change", (event) => {
  state.voiceOutput = event.target.checked;
  savePref("voicemate_voice", state.voiceOutput ? "on" : "off");
  if (!state.voiceOutput) {
    stopCallTtsSource();
    stopSharedTtsSource();
    if (isPlaying()) player.pause();
  }
});

$("new-chat-btn").addEventListener("click", startNewConversation);
if ($("nav-home-btn")) $("nav-home-btn").addEventListener("click", () => switchView("home"));
if ($("nav-history-btn")) $("nav-history-btn").addEventListener("click", () => switchView("history"));
if ($("nav-manager-btn")) $("nav-manager-btn").addEventListener("click", () => switchView("manager"));
document.querySelectorAll(".history-filter-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    historyFilter = btn.dataset.filter || "all";
    document.querySelectorAll(".history-filter-btn").forEach((b) => {
      b.classList.toggle("is-active", b === btn);
    });
    renderHistory(cachedConversations);
  });
});
$("menu-btn").addEventListener("click", openSidebar);
$("sidebar-overlay").addEventListener("click", closeSidebar);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    closeSidebar();
    closeModal("kb-modal");
    closeModal("settings-modal");
    dismissCustomerModal();
    closeModal("history-details-modal");
  }
});

/* ---------- 11. Continuous Browser Voice Calling (VAD + Barge-in + Silence) ---------- */
const VAD_SPEECH_RMS = 0.030;
const VAD_SILENCE_RMS = 0.018;
const VAD_BARGE_IN_RMS = 0.085;
const VAD_START_FRAMES = 3;
const VAD_BARGE_IN_FRAMES = 4;
const VAD_END_SILENCE_MS = 750;
const VAD_PRE_ROLL_FRAMES = 4;
const CALL_TTS_ECHO_GUARD_MS = 400;
const CALL_SILENCE_PROMPT_MS = 12000;
const CALL_SILENCE_END_MS = 10000;
const CALL_MAX_UTTERANCE_MS = 28000;

let callClosingPlayback = false;
let callStream = null;
let callAudioCtx = null;
let callSource = null;
let callFilter = null;
let callProcessor = null;
let callSilentGain = null;
let callTtsSource = null;
let callTtsStartedAt = 0;
let callTimerId = null;
let callSilenceTimerId = null;
let callSilenceWarnings = 0;
let callSilenceDeadlineAt = 0;
let callAbortController = null;
let callPlaybackToken = 0;

let preRollFrames = [];
let captureFrames = [];
let speechOnsetCount = 0;
let bargeInCount = 0;
let activeSpeechFrames = 0;
let noiseFloorRms = 0.012;
let captureStartedAt = 0;
let lastSpeechAt = 0;

function downsampleFloat32(samples, inRate, outRate) {
  if (inRate === outRate) return samples;
  const ratio = inRate / outRate;
  const outLength = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(outLength);
  for (let i = 0; i < outLength; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = samples[idx] || 0;
    const s1 = samples[Math.min(samples.length - 1, idx + 1)] || s0;
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

function mergeFrames(frames) {
  const total = frames.reduce((acc, f) => acc + f.length, 0);
  const merged = new Float32Array(total);
  let offset = 0;
  for (const frame of frames) {
    merged.set(frame, offset);
    offset += frame.length;
  }
  return merged;
}

function setCallButtons(inCall) {
  const startBtn = $("start-call-btn");
  const endBtn = $("end-call-btn");
  const timerEl = $("call-timer");
  if (startBtn) startBtn.hidden = inCall;
  if (endBtn) endBtn.hidden = !inCall;
  if (timerEl) {
    timerEl.hidden = !inCall;
    if (!inCall) timerEl.textContent = "0:00";
  }
  micBtn.disabled = inCall || state.busy;
  sendBtn.disabled = state.busy;
}

function clearSilenceTimer() {
  clearTimeout(callSilenceTimerId);
  callSilenceTimerId = null;
}

function scheduleSilenceCheck(preserveDeadline = false) {
  clearSilenceTimer();
  if (!state.inCall || state.callPhase !== "listening" || state.aiPaused) return;
  const now = performance.now();
  const timeoutMs = callSilenceWarnings === 0 ? CALL_SILENCE_PROMPT_MS : CALL_SILENCE_END_MS;
  if (!preserveDeadline || callSilenceDeadlineAt <= now) {
    callSilenceDeadlineAt = now + timeoutMs;
  }
  const waitMs = Math.max(200, callSilenceDeadlineAt - now);
  callSilenceTimerId = setTimeout(async () => {
    if (!state.inCall || state.callPhase !== "listening" || state.aiPaused) return;
    if (callSilenceWarnings === 0) {
      callSilenceWarnings += 1;
      try {
        const data = await api("/api/call/silence", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            conversation_id: state.conversationId,
            language: state.lang,
            voice_output: state.voiceOutput,
          }),
        });
        if (!state.inCall) return;
        addMessage({ role: "assistant", text: data.text });
        if (data.audio && state.voiceOutput) {
          await playCallAudio(data.audio, `silence-${Date.now()}`, "Agent check-in");
        }
        if (state.inCall && state.callPhase !== "capturing") {
          enterListeningState();
        }
      } catch {
        if (state.inCall) enterListeningState();
      }
    } else {
      await endCall({ speakClosing: true, reason: "silence_timeout" });
    }
  }, waitMs);
}

function enterListeningState({ preserveSilenceTimer = false } = {}) {
  if (!state.inCall) return;
  state.callPhase = "listening";
  speechOnsetCount = 0;
  bargeInCount = 0;
  activeSpeechFrames = 0;
  captureFrames = [];
  if (state.aiPaused) {
    restStatus();
    micHint.textContent = "Manager connected — speak or type to reply directly.";
    setWaveMode("live");
    clearSilenceTimer();
    return;
  }
  setStatus("ready", "Call active");
  micHint.textContent = "Call active — speak naturally anytime.";
  setWaveMode("live");
  scheduleSilenceCheck(preserveSilenceTimer);
}

function stopCallTtsSource() {
  if (callTtsSource) {
    callTtsSource.onended = null;
    try { callTtsSource.stop(); } catch { /* ignore */ }
    try { callTtsSource.disconnect(); } catch { /* ignore */ }
    callTtsSource = null;
  }
}

async function playCallAudio(audioBlock, messageId, label, { allowBargeIn = true } = {}) {
  if (!audioBlock || !state.inCall || !state.voiceOutput) {
    return false;
  }
  const token = ++callPlaybackToken;
  callClosingPlayback = !allowBargeIn;
  stopCallTtsSource();
  if (!player.paused) player.pause();

  state.callPhase = "speaking";
  bargeInCount = 0;
  clearSilenceTimer();
  setStatus("speaking", allowBargeIn ? "Agent speaking" : "Ending call");
  micHint.textContent = allowBargeIn
    ? "Agent is speaking (speak anytime to interrupt)."
    : "Playing closing message…";
  setWaveMode("pulse");

  const blob = base64ToBlob(audioBlock.base64, audioBlock.mime);
  audioCache.set(messageId, blob);
  if (currentUrl) URL.revokeObjectURL(currentUrl);
  currentUrl = URL.createObjectURL(blob);
  currentMessageId = messageId;
  player.src = currentUrl;
  $("player-title").textContent = label;
  $("player-toggle").disabled = false;
  $("player-seek").disabled = false;

  // Prefer Web Audio playback on the already-unlocked callAudioCtx so STT & TTS run
  // reliably in parallel without <audio> autoplay blocks or src-swap pause races.
  if (callAudioCtx) {
    try {
      if (callAudioCtx.state === "suspended") await callAudioCtx.resume();
      const arrayBuffer = await blob.arrayBuffer();
      const audioBuffer = await callAudioCtx.decodeAudioData(arrayBuffer);
      if (!state.inCall || token !== callPlaybackToken) return false;

      return await new Promise((resolve) => {
        let settled = false;
        let safetyTimer = null;
        const finish = (ok) => {
          if (settled) return;
          settled = true;
          clearTimeout(safetyTimer);
          if (!allowBargeIn) callClosingPlayback = false;
          resolve(ok);
        };
        const source = callAudioCtx.createBufferSource();
        source.buffer = audioBuffer;
        source.connect(callAudioCtx.destination);
        callTtsSource = source;
        callTtsStartedAt = performance.now();

        source.onended = () => {
          if (callTtsSource === source) callTtsSource = null;
          finish(state.inCall && token === callPlaybackToken);
        };
        const maxWaitMs = Math.max(3000, Math.ceil((audioBuffer.duration || 10) * 1000) + 1500);
        safetyTimer = setTimeout(() => {
          if (callTtsSource === source) callTtsSource = null;
          finish(state.inCall && token === callPlaybackToken);
        }, maxWaitMs);
        source.start(0);
      });
    } catch (err) {
      if (!state.inCall || token !== callPlaybackToken) {
        callClosingPlayback = false;
        return false;
      }
      // Fall through to HTMLAudioElement if Web Audio decoding fails
      console.warn("Web Audio TTS fallback to <audio>:", err);
    }
  }

  return await new Promise((resolve) => {
    let settled = false;
    let safetyTimer = null;
    const finish = (completed) => {
      if (settled) return;
      settled = true;
      clearTimeout(safetyTimer);
      if (!allowBargeIn) callClosingPlayback = false;
      player.removeEventListener("ended", onEnded);
      player.removeEventListener("error", onError);
      resolve(completed && state.inCall && token === callPlaybackToken);
    };
    const onEnded = () => finish(true);
    const onError = () => finish(false);

    player.addEventListener("ended", onEnded, { once: true });
    player.addEventListener("error", onError, { once: true });
    safetyTimer = setTimeout(() => finish(false), 30000);
    callTtsStartedAt = performance.now();
    player.play().catch(() => finish(false));
  });
}

function interruptAgentPlayback() {
  callPlaybackToken += 1;
  stopCallTtsSource();
  if (!player.paused) player.pause();
  if (callAbortController) {
    callAbortController.abort();
    callAbortController = null;
  }
}

function startCapturingUtterance(initialFrame) {
  clearSilenceTimer();
  state.callPhase = "capturing";
  captureFrames = [...preRollFrames, new Float32Array(initialFrame)];
  preRollFrames = [];
  captureStartedAt = performance.now();
  lastSpeechAt = captureStartedAt;
  speechOnsetCount = 0;
  bargeInCount = 0;
  activeSpeechFrames = 1;
  setStatus("recording", "Listening");
  micHint.textContent = "Listening to you…";
  setWaveMode("live");
}

function finalizeCapturedUtterance() {
  if (!state.inCall || state.callPhase !== "capturing") return;
  const frames = captureFrames;
  const speechFrames = activeSpeechFrames;
  captureFrames = [];
  activeSpeechFrames = 0;
  const sampleRate = callAudioCtx ? callAudioCtx.sampleRate : TARGET_RATE;
  const merged = mergeFrames(frames);
  const duration = merged.length / sampleRate;

  let peak = 0;
  let sumSq = 0;
  for (let i = 0; i < merged.length; i++) {
    const v = Math.abs(merged[i]);
    if (v > peak) peak = v;
    sumSq += merged[i] * merged[i];
  }
  const rms = merged.length ? Math.sqrt(sumSq / merged.length) : 0;
  const minRms = Math.max(0.006, noiseFloorRms * 1.25);

  if (duration < 0.45 || peak < 0.020 || rms < minRms || speechFrames < 2) {
    enterListeningState({ preserveSilenceTimer: true });
    return;
  }

  const downsampled = downsampleFloat32(merged, sampleRate, TARGET_RATE);
  const clipped = downsampled.slice(0, Math.floor(state.maxSeconds * TARGET_RATE));
  const wavBlob = encodeWav(clipped, TARGET_RATE);
  executeCallTurn({ wavBlob });
}

async function executeCallTurn({ wavBlob = null, text = null } = {}) {
  if (!state.inCall) return;
  state.callPhase = "processing";
  clearSilenceTimer();
  setBusy(true);
  setStatus("processing", "Thinking");
  micHint.textContent = wavBlob ? "Processing your voice…" : "Thinking…";
  setWaveMode("pulse");

  const typingRow = addTyping();
  const controller = new AbortController();
  callAbortController = controller;

  try {
    let fetchOptions;
    if (wavBlob) {
      const form = new FormData();
      form.append("audio", wavBlob, "call_turn.wav");
      form.append("language", state.lang);
      form.append("conversation_id", state.conversationId ? String(state.conversationId) : "");
      form.append("voice_output", state.voiceOutput ? "true" : "false");
      fetchOptions = { method: "POST", body: form, signal: controller.signal };
    } else {
      fetchOptions = {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          language: state.lang,
          conversation_id: state.conversationId,
          voice_output: state.voiceOutput,
        }),
        signal: controller.signal,
      };
    }

    const response = await fetch("/api/call/turn", fetchOptions);
    let data = null;
    try { data = await response.json(); } catch { /* non-JSON */ }
    if (!response.ok || !data || data.success === false) {
      const info = (data && data.error) || {};
      throw new ApiProblem(info.message || "Call turn failed.", info.code || "error");
    }

    typingRow.remove();
    if (!state.inCall || controller.signal.aborted) return;

    setBusy(false);
    callSilenceWarnings = 0;
    state.conversationId = data.conversation.id;
    audioCache.delete(`conv-${state.conversationId}`);
    addMessage({
      role: "user",
      text: data.user_message.content,
      id: data.user_message.id,
      inputType: data.user_message.input_type || (wavBlob ? "voice" : "text"),
    });
    if (!data.ai_paused && data.assistant_message) {
      addMessage({
        role: "assistant",
        text: data.assistant_message.content,
        id: data.assistant_message.id,
        conversationId: data.conversation.id,
        rag: data.rag || null,
      });
    }
    syncHandoffState(data.handoff, data.conversation);
    refreshSidebar();

    if (data.ai_paused) {
      if (state.inCall && state.callPhase !== "capturing") enterListeningState();
      return;
    }

    if (data.end_call) {
      callClosingPlayback = true;
      if (data.audio && state.voiceOutput) {
        await playCallAudio(
          data.audio,
          data.assistant_message.id,
          `Closing: ${data.assistant_message.content.slice(0, 50)}`,
          { allowBargeIn: false }
        );
      }
      await endCall({
        skipServerEnd: true,
        conversation: data.conversation,
        whatsapp: data.whatsapp,
      });
      return;
    }

    if (data.audio && state.voiceOutput) {
      await playCallAudio(
        data.audio,
        data.assistant_message.id,
        `Answer: ${data.assistant_message.content.slice(0, 60)}…`
      );
    } else if (data.audio_error && state.voiceOutput) {
      showToast(`Voice unavailable: ${data.audio_error}`);
    }
    if (state.inCall && state.callPhase !== "capturing") {
      enterListeningState();
    }
  } catch (error) {
    typingRow.remove();
    setBusy(false);
    if (error.name === "AbortError") return;
    if (error.code === "no_speech" || error.code === "too_short" || error.code === "empty_audio") {
      if (state.inCall) enterListeningState();
      return;
    }
    if (!wavBlob && text && !textInput.value) textInput.value = text;
    showToast(error.message || "Temporary voice error. Please try again.");
    if (state.inCall) enterListeningState();
  } finally {
    setBusy(false);
    if (callAbortController === controller) callAbortController = null;
  }
}

function startCallAudioPipeline() {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!callAudioCtx || callAudioCtx.state === "closed") {
    callAudioCtx = new AudioCtx();
  }
  callAudioCtx.resume().catch(() => { });

  analyser = callAudioCtx.createAnalyser();
  analyser.fftSize = 256;
  freqData = new Uint8Array(analyser.frequencyBinCount);

  callSource = callAudioCtx.createMediaStreamSource(callStream);
  // High-pass filter at 100 Hz attenuates fan, AC, and traffic rumble before VAD and STT
  callFilter = callAudioCtx.createBiquadFilter();
  callFilter.type = "highpass";
  callFilter.frequency.value = 100;
  callFilter.Q.value = 0.7;

  callProcessor = callAudioCtx.createScriptProcessor(4096, 1, 1);
  callSilentGain = callAudioCtx.createGain();
  callSilentGain.gain.value = 0;

  callSource.connect(callFilter);
  callFilter.connect(analyser);
  callFilter.connect(callProcessor);
  callProcessor.connect(callSilentGain);
  callSilentGain.connect(callAudioCtx.destination);

  preRollFrames = [];
  captureFrames = [];
  speechOnsetCount = 0;
  bargeInCount = 0;
  activeSpeechFrames = 0;
  noiseFloorRms = 0.012;

  callProcessor.onaudioprocess = (event) => {
    if (!state.inCall || callClosingPlayback) return;
    const input = event.inputBuffer.getChannelData(0);
    let sumSq = 0;
    for (let i = 0; i < input.length; i++) sumSq += input[i] * input[i];
    const rms = Math.sqrt(sumSq / input.length);
    const now = performance.now();

    const speechThreshold = Math.max(VAD_SPEECH_RMS, noiseFloorRms * 2.3);
    const silenceThreshold = Math.max(VAD_SILENCE_RMS, noiseFloorRms * 1.45);
    const bargeInThreshold = Math.max(VAD_BARGE_IN_RMS, noiseFloorRms * 3.5);

    if (state.callPhase === "listening") {
      preRollFrames.push(new Float32Array(input));
      if (preRollFrames.length > VAD_PRE_ROLL_FRAMES) preRollFrames.shift();

      if (rms < speechThreshold) {
        noiseFloorRms = Math.min(0.055, Math.max(0.006, noiseFloorRms * 0.94 + rms * 0.06));
      }

      if (rms >= speechThreshold) {
        speechOnsetCount += 1;
        if (speechOnsetCount >= VAD_START_FRAMES) {
          startCapturingUtterance(input);
        }
      } else {
        speechOnsetCount = 0;
      }
      return;
    }

    if (state.callPhase === "speaking" || state.callPhase === "processing") {
      preRollFrames.push(new Float32Array(input));
      if (preRollFrames.length > VAD_PRE_ROLL_FRAMES) preRollFrames.shift();

      if (callClosingPlayback || (state.callPhase === "speaking" && now - callTtsStartedAt < CALL_TTS_ECHO_GUARD_MS)) {
        bargeInCount = 0;
        return;
      }

      if (rms >= bargeInThreshold) {
        bargeInCount += 1;
        if (bargeInCount >= VAD_BARGE_IN_FRAMES) {
          interruptAgentPlayback();
          startCapturingUtterance(input);
        }
      } else {
        bargeInCount = 0;
      }
      return;
    }

    if (state.callPhase === "capturing") {
      captureFrames.push(new Float32Array(input));
      if (rms >= speechThreshold * 0.85) {
        activeSpeechFrames += 1;
      }
      if (rms >= silenceThreshold) {
        lastSpeechAt = now;
      }
      if (now - lastSpeechAt >= VAD_END_SILENCE_MS || now - captureStartedAt >= CALL_MAX_UTTERANCE_MS) {
        finalizeCapturedUtterance();
      }
    }
  };
}

function releaseCallAudio() {
  clearSilenceTimer();
  clearInterval(callTimerId);
  callTimerId = null;
  stopCallTtsSource();
  if (callProcessor) {
    callProcessor.onaudioprocess = null;
    try { callProcessor.disconnect(); } catch { /* ignore */ }
  }
  if (callFilter) { try { callFilter.disconnect(); } catch { /* ignore */ } }
  if (callSource) { try { callSource.disconnect(); } catch { /* ignore */ } }
  if (callSilentGain) { try { callSilentGain.disconnect(); } catch { /* ignore */ } }
  if (callStream) callStream.getTracks().forEach((t) => t.stop());
  if (callAudioCtx) callAudioCtx.close().catch(() => { });
  callStream = null;
  callAudioCtx = null;
  callSource = null;
  callFilter = null;
  callProcessor = null;
  callSilentGain = null;
  analyser = null;
  freqData = null;
}

function validateCustomerDetails(rawName, rawWhatsapp) {
  const name = (rawName || "").trim().replace(/\s+/g, " ");
  if (name.length < 2 || name.length > 100 || !/[a-zA-Z\u0900-\u0AFF]/.test(name)) {
    return { error: "Please enter a valid customer name (at least 2 letters)." };
  }
  const phone = (rawWhatsapp || "").replace(/[\s\-()]+/g, "");
  if (!/^\+[1-9]\d{7,14}$/.test(phone)) {
    return { error: "Please enter a valid contact number with country code (e.g. +919876543210)." };
  }
  return { name, whatsapp: phone };
}

let pendingCustomerCancel = null;
let pendingCustomerSubmit = null;

function openCustomerCallModal({
  title = "Start Voice Call",
  subtitle = "Enter your name and contact number before connecting the call.",
  submitLabel = "Start Call",
  onSubmit = null,
  onCancel = null,
} = {}) {
  if (state.inCall || state.recording || state.busy) return;
  const titleEl = $("customer-call-title");
  const subEl = document.querySelector("#customer-call-modal .modal-sub");
  const btnSpan = document.querySelector("#cust-start-btn span");
  if (titleEl) titleEl.textContent = title;
  if (subEl) subEl.textContent = subtitle;
  if (btnSpan) btnSpan.textContent = submitLabel;
  pendingCustomerSubmit = typeof onSubmit === "function" ? onSubmit : (details) => startCall(details);
  pendingCustomerCancel = typeof onCancel === "function" ? onCancel : null;

  const errEl = $("cust-form-error");
  if (errEl) {
    errEl.hidden = true;
    errEl.textContent = "";
  }
  openModal("customer-call-modal");
  setTimeout(() => {
    const input = $("cust-name-input");
    if (input) input.focus();
  }, 40);
}

function dismissCustomerModal() {
  const modal = $("customer-call-modal");
  if (!modal || modal.hidden) return;
  const cancelCb = pendingCustomerCancel;
  pendingCustomerCancel = null;
  pendingCustomerSubmit = null;
  closeModal("customer-call-modal");
  if (cancelCb) cancelCb();
}

async function startCall(customerDetails = null) {
  if (state.inCall || state.recording || state.busy) return;
  if (!customerDetails || !customerDetails.name || !customerDetails.whatsapp) {
    openCustomerCallModal();
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("Live voice calling requires microphone access in a modern browser over HTTPS or localhost.");
    return;
  }

  // Create and unlock AudioContext synchronously inside the user click/submit gesture
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const prewarmCtx = new AudioCtx();
  prewarmCtx.resume().catch(() => { });

  const startBtn = $("start-call-btn");
  if (startBtn) startBtn.disabled = true;

  try {
    callStream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
  } catch (error) {
    prewarmCtx.close().catch(() => { });
    if (startBtn) startBtn.disabled = false;
    showError(micErrorMessage(error));
    return;
  }

  callAudioCtx = prewarmCtx;
  callClosingPlayback = false;
  state.inCall = true;
  state.callPhase = "starting";
  callSilenceWarnings = 0;
  setCallButtons(true);
  if (startBtn) startBtn.disabled = false;
  setStatus("processing", "Connecting");
  micHint.textContent = "Starting call…";
  setWaveMode("pulse");

  const startedAt = performance.now();
  callTimerId = setInterval(() => {
    const timerEl = $("call-timer");
    if (timerEl) timerEl.textContent = formatTime((performance.now() - startedAt) / 1000);
  }, 500);

  try {
    startCallAudioPipeline();

    const data = await api("/api/call/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        language: state.lang,
        voice_output: state.voiceOutput,
        customer_name: customerDetails.name,
        customer_whatsapp: customerDetails.whatsapp,
      }),
    });
    if (!state.inCall) return;

    state.conversationId = data.conversation.id;
    state.endedCall = false;
    audioCache.clear();
    seenMessageIds.clear();
    lastSyncedMsgId = 0;
    state.handoff = null;
    state.aiPaused = false;
    renderHandoffBanner(null, null);
    chatEl.replaceChildren();
    updateTranscriptTools(null);

    const greet = data.greeting_message;
    addMessage({
      role: "assistant",
      text: greet.content,
      id: greet.id,
      conversationId: data.conversation.id,
    });
    refreshSidebar();

    if (data.audio && state.voiceOutput) {
      await playCallAudio(data.audio, greet.id, "Greeting");
    } else if (data.audio_error && state.voiceOutput) {
      showToast(`Voice unavailable: ${data.audio_error}`);
    }
    if (state.inCall && state.callPhase !== "capturing") {
      enterListeningState();
    }
  } catch (error) {
    showError(error.message || "Could not start the voice call.");
    await endCall({ skipServerEnd: true });
  }
}

async function endCall({ speakClosing = false, reason = "user_hangup", skipServerEnd = false, conversation = null, whatsapp = null } = {}) {
  if ((!state.inCall && !skipServerEnd) || (state.callPhase === "ending" && !skipServerEnd)) return;
  const activeConvId = state.conversationId;
  state.callPhase = "ending";
  callClosingPlayback = true;
  clearSilenceTimer();
  interruptAgentPlayback();
  // Stop VAD capture while playing the complete final closing TTS response, then release the mic
  if (callProcessor) {
    callProcessor.onaudioprocess = null;
  }

  let finalConv = conversation;
  let waResult = whatsapp;
  if (!skipServerEnd && activeConvId) {
    try {
      const data = await api("/api/call/end", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          conversation_id: activeConvId,
          language: state.lang,
          speak_closing: speakClosing,
          voice_output: state.voiceOutput && speakClosing,
          reason,
        }),
      });
      finalConv = data.conversation;
      waResult = data.whatsapp || waResult;
      if (data.closing_message) {
        addMessage({
          role: "assistant",
          text: data.closing_message.content,
          id: data.closing_message.id,
          conversationId: activeConvId,
        });
      }
      if (data.audio && state.voiceOutput && speakClosing && state.inCall) {
        await playCallAudio(data.audio, data.closing_message.id, "Closing", { allowBargeIn: false });
      }
    } catch (error) {
      showToast(error.message || "Call ended, but failed to save call summary.");
    }
  }

  callClosingPlayback = false;
  state.inCall = false;
  releaseCallAudio();
  setCallButtons(false);
  setWaveMode("idle");
  state.callPhase = "idle";
  state.endedCall = true;
  stopHandoffSync();
  state.aiPaused = false;
  if (state.handoff && state.handoff.status === "accepted") {
    state.handoff = null;
  }
  renderHandoffBanner(state.handoff, finalConv);
  micHint.textContent = "Tap the microphone and ask your question.";
  restStatus();
  if (waResult && waResult.status === "sent" && !waResult.duplicate) {
    showToast(`WhatsApp follow-up sent to ${waResult.recipient || "customer"}.`, "info");
  } else if (waResult && waResult.status === "failed" && waResult.error) {
    console.warn("WhatsApp follow-up failed (saved on server):", waResult.error);
  }
  if (finalConv) {
    audioCache.delete(`conv-${finalConv.id}`);
    updateTranscriptTools(finalConv);
  } else {
    updatePlayConvButton();
  }
  refreshSidebar();
}

/* ---------- 11b. Manager Handoff Live Sync & Browser-to-Browser Audio ---------- */
function closeCustomerPeer() {
  if (customerPc) {
    try { customerPc.close(); } catch { /* ignore */ }
    customerPc = null;
  }
  customerPcHandoffId = null;
  if (customerExtraMicStream) {
    customerExtraMicStream.getTracks().forEach((t) => t.stop());
    customerExtraMicStream = null;
  }
  const remoteAudio = $("handoff-remote-audio");
  if (remoteAudio) remoteAudio.srcObject = null;
}

function stopHandoffSync() {
  clearInterval(handoffPollTimer);
  handoffPollTimer = null;
  lastCustomerSigId = 0;
  closeCustomerPeer();
}

function renderHandoffBanner(handoff, conv) {
  const banner = $("handoff-status-banner");
  if (!banner) return;
  const aiPaused = Boolean((conv && conv.ai_paused) || (handoff && handoff.status === "accepted"));
  state.aiPaused = aiPaused;

  if (!handoff && conv && conv.handoff_status === "unavailable") {
    banner.replaceChildren();
    banner.classList.remove("is-accepted");
    const title = el("strong", "", "Manager Not Available");
    const detail = el(
      "span",
      "",
      "No manager is available right now. You can continue talking with VoiceMate AI or end the session."
    );
    banner.append(title, detail);
    banner.hidden = false;
    restStatus();
    return;
  }

  if (!handoff || handoff.status === "resolved" || handoff.status === "cancelled") {
    banner.hidden = true;
    banner.classList.remove("is-accepted");
    banner.replaceChildren();
    restStatus();
    return;
  }

  banner.replaceChildren();
  if (handoff.status === "accepted") {
    banner.classList.add("is-accepted");
    const title = el("strong", "", `Manager Connected — ${handoff.manager_name || "Manager"} (AI Paused)`);
    const detail = el(
      "span",
      "",
      "Browser-to-browser live session active. Speak or type directly — AI responses are paused."
    );
    banner.append(title, detail);
    if (state.inCall) micHint.textContent = "Manager connected — speak or type to reply directly.";
  } else {
    banner.classList.remove("is-accepted");
    const callEnded = Boolean(conv && conv.call_status === "ended");
    const title = el(
      "strong",
      "",
      callEnded ? "Handoff Request Saved as Pending" : "Manager Handoff Requested"
    );
    const detail = el(
      "span",
      "",
      callEnded
        ? "No manager was available right now. Your request remains pending for follow-up."
        : "Waiting for an available manager on the Manager Dashboard. You can continue or end the call anytime."
    );
    banner.append(title, detail);
  }
  banner.hidden = false;
  restStatus();
}

async function ensureCustomerPeer(handoffId) {
  if (customerPc && customerPcHandoffId === handoffId) return customerPc;
  if (typeof RTCPeerConnection === "undefined") return null;
  closeCustomerPeer();

  const pc = new RTCPeerConnection({
    iceServers: [{ urls: "stun:stun.l.google.com:19302" }],
  });
  customerPc = pc;
  customerPcHandoffId = handoffId;

  let stream = callStream;
  if (!stream && navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
    try {
      customerExtraMicStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      stream = customerExtraMicStream;
    } catch {
      stream = null;
    }
  }
  if (stream) {
    stream.getAudioTracks().forEach((track) => pc.addTrack(track, stream));
  }

  pc.ontrack = (event) => {
    const remoteAudio = $("handoff-remote-audio");
    if (remoteAudio && event.streams && event.streams[0]) {
      remoteAudio.srcObject = event.streams[0];
      remoteAudio.play().catch(() => { });
    }
  };

  pc.onicecandidate = (event) => {
    if (!event.candidate) return;
    fetch(`/api/handoffs/${handoffId}/signal`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sender_role: "customer",
        signal_type: "ice",
        payload: event.candidate.toJSON ? event.candidate.toJSON() : event.candidate,
      }),
    }).catch(() => { });
  };

  return pc;
}

async function handleCustomerSignals(handoffId, signals) {
  if (!Array.isArray(signals) || !signals.length) return;
  for (const sig of signals) {
    if (sig.id > lastCustomerSigId) lastCustomerSigId = sig.id;
    let payload;
    try { payload = JSON.parse(sig.payload); } catch { continue; }
    if (sig.signal_type === "bye") {
      closeCustomerPeer();
      continue;
    }
    const pc = await ensureCustomerPeer(handoffId);
    if (!pc) continue;
    try {
      if (sig.signal_type === "offer") {
        await pc.setRemoteDescription(new RTCSessionDescription(payload));
        const answer = await pc.createAnswer();
        await pc.setLocalDescription(answer);
        await api(`/api/handoffs/${handoffId}/signal`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            sender_role: "customer",
            signal_type: "answer",
            payload: pc.localDescription.toJSON ? pc.localDescription.toJSON() : pc.localDescription,
          }),
        });
      } else if (sig.signal_type === "ice") {
        await pc.addIceCandidate(new RTCIceCandidate(payload));
      }
    } catch (err) {
      console.warn("Customer WebRTC signal error:", err);
    }
  }
}

function syncHandoffState(handoff, conv) {
  state.handoff = handoff || null;
  renderHandoffBanner(handoff, conv);
  if (handoff && (handoff.status === "pending" || handoff.status === "accepted") && conv && conv.id) {
    startHandoffSync(conv.id);
  } else if (!handoff || handoff.status === "resolved") {
    stopHandoffSync();
  }
}

function startHandoffSync(convId) {
  if (handoffPollTimer) return;
  handoffPollTimer = setInterval(async () => {
    if (!state.conversationId || state.conversationId !== convId) {
      stopHandoffSync();
      return;
    }
    try {
      const data = await api(
        `/api/conversations/${convId}/live?after_msg_id=${lastSyncedMsgId}&after_signal_id=${lastCustomerSigId}`
      );
      if (!state.conversationId || state.conversationId !== convId) return;

      const prevStatus = state.handoff ? state.handoff.status : null;
      state.handoff = data.handoff || null;
      renderHandoffBanner(data.handoff, data.conversation);

      if (data.handoff && data.handoff.status === "accepted" && prevStatus !== "accepted") {
        clearSilenceTimer();
        showToast(`${data.handoff.manager_name || "Manager"} joined the conversation.`, "info");
      }

      if (Array.isArray(data.messages)) {
        for (const m of data.messages) {
          const added = addMessage({
            role: m.role,
            text: m.content,
            id: m.id,
            conversationId: convId,
            inputType: m.input_type,
            senderType: m.sender_type,
            senderName: m.sender_name,
            audioId: m.audio_id,
            handoffId: data.handoff ? data.handoff.id : null,
          });
          if (added) {
            audioCache.delete(`conv-${convId}`);
          }
          if (added && m.sender_type === "manager" && m.audio_id && data.handoff && state.voiceOutput) {
            const rtcConnected = customerPc && customerPc.connectionState === "connected";
            if (!rtcConnected) {
              fetch(`/api/handoffs/${data.handoff.id}/audio/${m.audio_id}`)
                .then((r) => (r.ok ? r.blob() : null))
                .then((blob) => {
                  if (blob && state.voiceOutput) {
                    playBlob(blob, `h-${m.audio_id}`, `Manager: ${m.content.slice(0, 50)}`);
                  }
                })
                .catch(() => { });
            }
          } else if (
            added
            && state.voiceOutput
            && m.role === "assistant"
            && (m.sender_type === "system" || (m.sender_type === "manager" && !m.audio_id))
          ) {
            api(`/api/conversations/${convId}/messages/${m.id}/speech`, { method: "POST" })
              .then(async (res) => {
                if (res.audio && state.voiceOutput) {
                  if (state.inCall) {
                    await playCallAudio(res.audio, m.id, "Update");
                    if (state.inCall && state.callPhase !== "capturing") enterListeningState();
                  } else {
                    playAudioBlock(res.audio, m.id, "Update");
                  }
                }
              })
              .catch(() => { });
          }
        }
      }

      if (!data.handoff && data.conversation && data.conversation.handoff_status === "unavailable") {
        stopHandoffSync();
        showToast("Manager is not available right now.", "info");
        if (state.inCall && state.callPhase !== "capturing" && state.callPhase !== "speaking") {
          enterListeningState();
        }
        return;
      }

      if (data.handoff && Array.isArray(data.signals) && data.signals.length) {
        await handleCustomerSignals(data.handoff.id, data.signals);
      }

      if (data.conversation && data.conversation.call_status === "ended") {
        state.endedCall = true;
        stopHandoffSync();
        if (state.inCall) {
          await endCall({
            skipServerEnd: true,
            conversation: data.conversation,
            whatsapp: data.whatsapp,
          });
        } else {
          updateTranscriptTools(data.conversation);
          showToast("Conversation ended by manager.", "info");
          if (data.whatsapp && data.whatsapp.status === "sent") {
            showToast(`WhatsApp follow-up sent to ${data.whatsapp.recipient_number || "customer"}.`, "info");
          }
          refreshSidebar();
        }
        return;
      }

      if (data.handoff && data.handoff.status === "resolved") {
        stopHandoffSync();
        showToast("Manager returned conversation to VoiceMate AI.", "info");
        if (state.inCall && state.callPhase !== "capturing" && state.callPhase !== "speaking") {
          enterListeningState();
        } else {
          restStatus();
        }
        refreshSidebar();
      }
    } catch {
      /* ignore transient poll error */
    }
  }, 1500);
}

/* ---------- 12. Knowledge Base & Agent Settings Modals ---------- */
let pendingReplaceDocId = null;

function openModal(id) {
  const modal = $(id);
  if (modal) modal.hidden = false;
}
function closeModal(id) {
  const modal = $(id);
  if (modal) modal.hidden = true;
}

function formatBytes(bytes) {
  if (!bytes || bytes < 1024) return `${bytes || 0} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatCrawlStats(stats) {
  if (!stats || typeof stats !== "object") return "";
  const discovered = Number(stats.discovered ?? 0);
  const crawled = Number(stats.crawled ?? 0);
  const skipped = Number(stats.skipped ?? 0);
  const failed = Number(stats.failed ?? 0);
  return `Discovered: ${discovered} · Crawled: ${crawled} · Skipped: ${skipped} · Failed: ${failed}`;
}

function renderKbModal(data) {
  const badge = $("kb-count-badge");
  const count = (data.documents || []).length;
  if (badge) {
    badge.textContent = String(count);
    badge.hidden = count === 0;
  }

  const sumEl = $("kb-summary-text");
  if (sumEl && data.stats) {
    sumEl.textContent = `${data.stats.documents} source(s) · ${data.stats.pages} page(s) · ${data.stats.chunks} chunk(s) in ChromaDB`;
  }

  const capsEl = $("kb-capabilities");
  if (capsEl && data.capabilities) {
    capsEl.replaceChildren();
    const items = [
      ["PyMuPDF", data.capabilities.pymupdf],
      ["Web Crawler", true],
      ["Mistral OCR", data.capabilities.mistral_ocr],
      ["Vision AI", data.capabilities.vision_ai],
      ["ChromaDB", true],
    ];
    items.forEach(([label, active]) => {
      const pill = el("span", `kb-cap-pill${active ? "" : " is-off"}`, active ? `${label}: Active` : `${label}: Optional key not set`);
      capsEl.appendChild(pill);
    });
  }

  const list = $("kb-doc-list");
  if (!list) return;
  list.replaceChildren();

  (data.documents || []).forEach((doc) => {
    const row = el("li", "kb-doc-row");
    const info = el("div", "kb-doc-info");
    const isWebsite = /^https?:\/\//i.test(doc.filename || "");
    const statsLabel = isWebsite && doc.crawl_stats ? ` · ${formatCrawlStats(doc.crawl_stats)}` : "";
    info.append(
      el("span", "kb-doc-name", doc.filename),
      el("span", "kb-doc-meta", `${doc.page_count} page(s) · ${doc.chunk_count} chunk(s) · ${formatBytes(doc.file_size)} · ${(doc.extraction_methods || []).join(", ")}${statsLabel}`)
    );

    const actions = el("div", "kb-doc-actions");
    const replaceBtn = el("button", "kb-action-btn", isWebsite ? "Re-crawl" : "Replace");
    replaceBtn.type = "button";
    replaceBtn.addEventListener("click", () => {
      if (isWebsite) {
        crawlKbWebsite(doc.filename, doc.id);
      } else {
        pendingReplaceDocId = doc.id;
        $("kb-replace-input").click();
      }
    });

    const delBtn = el("button", "kb-action-btn is-danger", "Delete");
    delBtn.type = "button";
    delBtn.addEventListener("click", () => deleteKbDocument(doc.id, doc.filename));

    actions.append(replaceBtn, delBtn);
    row.append(info, actions);
    list.appendChild(row);
  });
}

async function loadKnowledgeBase() {
  try {
    const data = await api("/api/kb/documents");
    renderKbModal(data);
  } catch (error) {
    showToast(error.message);
  }
}

function setKbAlert(message = "", isError = false) {
  const box = $("kb-alert");
  if (!box) return;
  if (!message) {
    box.hidden = true;
    box.textContent = "";
    box.classList.remove("is-error");
    return;
  }
  box.textContent = message;
  box.classList.toggle("is-error", Boolean(isError));
  box.hidden = false;
}

function setKbProgress(visible, percent = 0, text = "") {
  const box = $("kb-progress-box");
  const fill = $("kb-progress-fill");
  const pctEl = $("kb-progress-pct");
  const txtEl = $("kb-progress-text");
  if (!box) return;
  box.hidden = !visible;
  if (visible) {
    const safePct = Math.max(0, Math.min(100, Math.round(percent)));
    if (fill) fill.style.width = `${safePct}%`;
    if (pctEl) pctEl.textContent = `${safePct}%`;
    if (txtEl && text) txtEl.textContent = text;
  }
}

function sendKbUploadXhr(url, method, form, onUploadProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open(method, url, true);
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onUploadProgress) {
        onUploadProgress(Math.round((event.loaded / event.total) * 100));
      }
    };
    xhr.onload = () => {
      let data = null;
      try { data = JSON.parse(xhr.responseText); } catch { /* non-JSON */ }
      if (xhr.status >= 200 && xhr.status < 300 && data && data.success) {
        resolve(data);
      } else {
        const info = (data && data.error) || {};
        reject(new ApiProblem(info.message || "PDF upload failed.", info.code || "upload_error"));
      }
    };
    xhr.onerror = () => reject(new ApiProblem("Network error while uploading PDF.", "network"));
    xhr.ontimeout = () => reject(new ApiProblem("Upload timed out. Please try again.", "timeout"));
    xhr.send(form);
  });
}

async function pollKbJob(jobId) {
  while (true) {
    const data = await api(`/api/kb/jobs/${jobId}`);
    const job = data.job;
    if (job.status === "completed") {
      setKbProgress(true, 100, job.message || "Indexing complete.");
      return job;
    }
    if (job.status === "error") {
      const errMsg = (job.error && job.error.message) || job.message || "Failed to process PDF.";
      throw new ApiProblem(errMsg, (job.error && job.error.code) || "pdf_error");
    }
    const statsText = job.stats ? formatCrawlStats(job.stats) : "";
    const rawMsg = job.message || "Processing PDF…";
    const progressMsg = statsText && job.stage === "crawling" && !rawMsg.includes("Discovered")
      ? `${statsText} — ${rawMsg}`
      : rawMsg;
    setKbProgress(true, job.percent || 5, progressMsg);
    await new Promise((r) => setTimeout(r, 650));
  }
}

async function uploadKbFile(file, replaceId = null) {
  const uploadBtn = $("kb-upload-btn");
  if (uploadBtn) uploadBtn.disabled = true;
  setKbAlert("");
  setKbProgress(true, 1, `Uploading "${file.name}"…`);
  try {
    const form = new FormData();
    form.append("file", file);
    form.append("async", "true");
    const url = replaceId ? `/api/kb/documents/${replaceId}` : "/api/kb/documents";
    const method = replaceId ? "PUT" : "POST";
    const initial = await sendKbUploadXhr(url, method, form, (upPct) => {
      // Scale upload bar 0-25% or show real upload progress until processing starts
      setKbProgress(true, Math.max(2, Math.round(upPct * 0.25)), `Uploading "${file.name}" (${upPct}%)…`);
    });

    const result = initial.async && initial.job_id
      ? await pollKbJob(initial.job_id)
      : initial;

    const doc = result.document;
    let msg;
    if (result.duplicate) {
      msg = `"${doc.filename}" is already indexed (${doc.chunk_count} chunks).`;
    } else if (result.replaced) {
      msg = `Replaced "${doc.filename}" (${doc.chunk_count} chunks indexed).`;
    } else {
      msg = `Uploaded "${doc.filename}" (${doc.chunk_count} chunks indexed).`;
    }
    if (Array.isArray(result.warnings) && result.warnings.length) {
      msg += ` Note: ${result.warnings[0]}`;
    }
    setKbAlert(msg, false);
    showToast(msg, "info");
    $("kb-file-input").value = "";
    $("kb-file-label").textContent = "Choose a PDF file (max 50 MB)";
    await loadKnowledgeBase();
    setTimeout(() => setKbProgress(false), 1200);
  } catch (error) {
    setKbProgress(false);
    setKbAlert(error.message, true);
    showToast(error.message);
  } finally {
    if (uploadBtn) uploadBtn.disabled = false;
  }
}

async function crawlKbWebsite(rawUrl, replaceId = null) {
  const url = (rawUrl || "").trim();
  if (!url) {
    setKbAlert("Please enter a website URL.", true);
    showToast("Please enter a website URL.");
    return;
  }
  const crawlBtn = $("kb-crawl-btn");
  const uploadBtn = $("kb-upload-btn");
  if (crawlBtn) crawlBtn.disabled = true;
  if (uploadBtn) uploadBtn.disabled = true;
  setKbAlert("");
  setKbProgress(true, 4, `Crawling "${url}"…`);
  try {
    const initial = await api("/api/kb/websites", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url,
        replace_id: replaceId,
        async: true,
      }),
    });

    const result = initial.async && initial.job_id
      ? await pollKbJob(initial.job_id)
      : initial;

    const doc = result.document;
    const stats = result.stats || (doc && doc.crawl_stats) || null;
    const statsSummary = stats ? ` [${formatCrawlStats(stats)}]` : "";
    let msg;
    if (result.duplicate) {
      msg = `Website "${doc.filename}" information is already fetched and up to date (${doc.chunk_count} chunks)${statsSummary}.`;
    } else if (result.replaced) {
      msg = `Website crawled & updated properly: "${doc.filename}" (${doc.page_count} page(s), ${doc.chunk_count} chunks)${statsSummary}.`;
    } else {
      msg = `Website crawled & information fetched properly: "${doc.filename}" (${doc.page_count} page(s), ${doc.chunk_count} chunks)${statsSummary}.`;
    }
    if (Array.isArray(result.warnings) && result.warnings.length) {
      msg += ` Note: ${result.warnings[0]}`;
    }
    setKbAlert(msg, false);
    showToast(msg, "info");
    if ($("kb-url-input") && !replaceId) $("kb-url-input").value = "";
    await loadKnowledgeBase();
    setTimeout(() => setKbProgress(false), 1200);
  } catch (error) {
    setKbProgress(false);
    setKbAlert(error.message || "Failed to crawl website URL.", true);
    showToast(error.message || "Failed to crawl website URL.");
  } finally {
    if (crawlBtn) crawlBtn.disabled = false;
    if (uploadBtn) uploadBtn.disabled = false;
  }
}

async function deleteKbDocument(docId, filename) {
  if (!window.confirm(`Delete "${filename}" from the company Knowledge Base?`)) return;
  try {
    await api(`/api/kb/documents/${docId}`, { method: "DELETE" });
    showToast(`Deleted "${filename}".`, "info");
    await loadKnowledgeBase();
  } catch (error) {
    showToast(error.message);
  }
}

async function loadAgentSettings() {
  try {
    const { settings } = await api("/api/settings");
    $("cfg-company-name").value = settings.company_name || "";
    $("cfg-agent-name").value = settings.agent_name || "";
    $("cfg-default-language").value = settings.default_language || "en";
    $("cfg-welcome-message").value = settings.welcome_message || "";
    $("cfg-fallback-message").value = settings.fallback_message || "";
    $("cfg-system-prompt").value = settings.system_prompt || "";
  } catch (error) {
    showToast(error.message);
  }
}

async function saveAgentSettings(event) {
  event.preventDefault();
  const saveBtn = $("cfg-save-btn");
  saveBtn.disabled = true;
  try {
    const payload = {
      company_name: $("cfg-company-name").value.trim(),
      agent_name: $("cfg-agent-name").value.trim(),
      default_language: $("cfg-default-language").value,
      welcome_message: $("cfg-welcome-message").value.trim(),
      fallback_message: $("cfg-fallback-message").value.trim(),
      system_prompt: $("cfg-system-prompt").value.trim(),
    };
    await api("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    showToast("Agent settings saved globally.", "info");
    closeModal("settings-modal");
  } catch (error) {
    showToast(error.message);
  } finally {
    saveBtn.disabled = false;
  }
}

async function resetAgentSettings() {
  if (!window.confirm("Reset company and agent settings back to defaults?")) return;
  try {
    await api("/api/settings/reset", { method: "POST" });
    await loadAgentSettings();
    showToast("Agent settings reset to defaults.", "info");
  } catch (error) {
    showToast(error.message);
  }
}

if ($("start-call-btn")) $("start-call-btn").addEventListener("click", () => openCustomerCallModal());
if ($("customer-call-form")) {
  $("customer-call-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const errEl = $("cust-form-error");
    const check = validateCustomerDetails(
      $("cust-name-input").value,
      $("cust-whatsapp-input").value
    );
    if (check.error) {
      if (errEl) {
        errEl.textContent = check.error;
        errEl.hidden = false;
      }
      return;
    }
    if (errEl) {
      errEl.hidden = true;
      errEl.textContent = "";
    }
    const submitCb = pendingCustomerSubmit || ((details) => startCall(details));
    pendingCustomerSubmit = null;
    pendingCustomerCancel = null;
    closeModal("customer-call-modal");
    submitCb({ name: check.name, whatsapp: check.whatsapp });
  });
}
if ($("end-call-btn")) $("end-call-btn").addEventListener("click", () => endCall({ speakClosing: true, reason: "user_hangup" }));
if ($("download-transcript-btn")) {
  $("download-transcript-btn").addEventListener("click", () => {
    if (!state.conversationId) return;
    window.location.href = `/api/conversations/${state.conversationId}/transcript?format=txt`;
  });
}

if ($("open-kb-btn")) {
  $("open-kb-btn").addEventListener("click", () => {
    setKbAlert("");
    openModal("kb-modal");
    loadKnowledgeBase();
  });
}
if ($("open-settings-btn")) {
  $("open-settings-btn").addEventListener("click", () => {
    openModal("settings-modal");
    loadAgentSettings();
  });
}
document.querySelectorAll("[data-close-modal]").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (btn.dataset.closeModal === "customer-call-modal") {
      dismissCustomerModal();
      return;
    }
    closeModal(btn.dataset.closeModal);
  });
});
document.querySelectorAll(".modal-backdrop").forEach((backdrop) => {
  backdrop.addEventListener("click", (event) => {
    if (event.target === backdrop) {
      if (backdrop.id === "customer-call-modal") {
        dismissCustomerModal();
        return;
      }
      closeModal(backdrop.id);
    }
  });
});

if ($("kb-file-input")) {
  $("kb-file-input").addEventListener("change", (event) => {
    const file = event.target.files[0];
    $("kb-file-label").textContent = file ? `${file.name} (${formatBytes(file.size)})` : "Choose a PDF file (max 50 MB)";
  });
}
if ($("kb-upload-form")) {
  $("kb-upload-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const file = $("kb-file-input").files[0];
    if (!file) { showToast("Please choose a PDF file first."); return; }
    uploadKbFile(file);
  });
}
if ($("kb-url-form")) {
  $("kb-url-form").addEventListener("submit", (event) => {
    event.preventDefault();
    crawlKbWebsite($("kb-url-input").value);
  });
}
if ($("kb-replace-input")) {
  $("kb-replace-input").addEventListener("change", (event) => {
    const file = event.target.files[0];
    const targetId = pendingReplaceDocId;
    pendingReplaceDocId = null;
    event.target.value = "";
    if (file && targetId) uploadKbFile(file, targetId);
  });
}
if ($("settings-form")) $("settings-form").addEventListener("submit", saveAgentSettings);
if ($("cfg-reset-btn")) $("cfg-reset-btn").addEventListener("click", resetAgentSettings);

let managerDashboard = null;
function updateManagerBadge(pendingCount) {
  const badge = $("manager-count-badge");
  if (!badge) return;
  const n = Number(pendingCount || 0);
  badge.textContent = String(n);
  badge.hidden = n <= 0;
}

function initManagerDashboard() {
  if (!window.VoiceMateManagerConsole || !$("dash-handoff-list")) return;
  managerDashboard = window.VoiceMateManagerConsole.create({
    prefix: "dash",
    filterRoot: "manager-view",
    onToast: showToast,
    onQueueLoaded: (data) => updateManagerBadge(data.pending_count),
    onResolved: () => refreshSidebar(),
  });
  managerDashboard.startQueuePolling();
}

async function init() {
  state.lang = "auto";
  state.voiceOutput = loadPref("voicemate_voice", "on") === "on";
  $("voice-toggle").checked = state.voiceOutput;

  sizeCanvas();
  setWaveMode("idle");
  resetPlayerToGreeting();
  updatePlayConvButton();

  try {
    const config = await api("/api/config");
    state.maxSeconds = config.limits.max_audio_seconds;
    config.languages.forEach((language) => { state.langNames[language.key] = language.label; });
  } catch (error) {
    showError(error.message);
  }
  refreshSidebar();
  loadKnowledgeBase();
  initManagerDashboard();
}

init();