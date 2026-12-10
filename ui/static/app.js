const modelSelect = document.getElementById("model");
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file");
const filenameEl = document.getElementById("filename");
const preview = document.getElementById("preview");
const recordBtn = document.getElementById("record");
const recordLabel = document.getElementById("record-label");
const timerEl = document.getElementById("timer");
const transcribeBtn = document.getElementById("transcribe");
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");
const transcriptEl = document.getElementById("transcript");
const metaEl = document.getElementById("meta");

let selectedFile = null;
let mediaRecorder = null;
let mediaStream = null;
let recordChunks = [];
let recordStartedAt = 0;
let timerInterval = null;

async function init() {
  statusEl.textContent = "Loading models…";
  try {
    const res = await fetch("/api/models");
    const data = await res.json();
    modelSelect.innerHTML = "";
    for (const m of data.models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.available ? m.label : `${m.label} — unavailable`;
      opt.disabled = !m.available;
      modelSelect.appendChild(opt);
    }
    const firstReady = data.models.find((m) => m.available);
    if (firstReady) modelSelect.value = firstReady.id;
    const preferred = data.models.find((m) => m.id === "whisper-medium-ft" && m.available);
    if (preferred) modelSelect.value = preferred.id;
    statusEl.textContent = `Ready · ${data.device}`;
  } catch (err) {
    statusEl.textContent = "Could not load model list.";
    console.error(err);
  }

  if (!navigator.mediaDevices?.getUserMedia) {
    recordBtn.disabled = true;
    recordBtn.title = "Microphone recording is not supported in this browser";
  }
}

function setFile(file) {
  if (!file) return;
  selectedFile = file;
  filenameEl.hidden = false;
  filenameEl.textContent = file.name;
  preview.hidden = false;
  if (preview.src) URL.revokeObjectURL(preview.src);
  preview.src = URL.createObjectURL(file);
  transcribeBtn.disabled = false;
  resultEl.hidden = true;
  statusEl.textContent = "Audio ready";
}

function formatTime(ms) {
  const total = Math.floor(ms / 1000);
  const m = Math.floor(total / 60);
  const s = String(total % 60).padStart(2, "0");
  return `${m}:${s}`;
}

function pickMimeType() {
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/mp4",
    "audio/ogg;codecs=opus",
  ];
  for (const type of candidates) {
    if (window.MediaRecorder?.isTypeSupported?.(type)) return type;
  }
  return "";
}

async function startRecording() {
  if (mediaRecorder?.state === "recording") return;

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        channelCount: 1,
      },
    });
  } catch (err) {
    statusEl.textContent = "Microphone permission denied";
    console.error(err);
    return;
  }

  recordChunks = [];
  const mimeType = pickMimeType();
  mediaRecorder = mimeType
    ? new MediaRecorder(mediaStream, { mimeType })
    : new MediaRecorder(mediaStream);

  mediaRecorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) recordChunks.push(e.data);
  };

  mediaRecorder.onstop = async () => {
    const type = mediaRecorder.mimeType || mimeType || "audio/webm";
    const blob = new Blob(recordChunks, { type });
    stopMediaTracks();
    statusEl.textContent = "Preparing recording…";
    try {
      // Convert to WAV in-browser so the server doesn't need FFmpeg for webm/opus.
      const wav = await blobToWavFile(blob);
      setFile(wav);
      statusEl.textContent = "Recording ready";
    } catch (err) {
      console.error(err);
      const ext = type.includes("mp4") ? "m4a" : type.includes("ogg") ? "ogg" : "webm";
      setFile(new File([blob], `recording-${Date.now()}.${ext}`, { type }));
      statusEl.textContent = "Recording ready";
    }
  };

  mediaRecorder.start(250);
  recordStartedAt = Date.now();
  timerEl.hidden = false;
  timerEl.textContent = "0:00";
  timerInterval = setInterval(() => {
    timerEl.textContent = formatTime(Date.now() - recordStartedAt);
  }, 200);

  recordBtn.classList.add("recording");
  recordBtn.setAttribute("aria-pressed", "true");
  recordLabel.textContent = "Stop";
  transcribeBtn.disabled = true;
  statusEl.textContent = "Recording…";
}

function stopRecording() {
  if (!mediaRecorder || mediaRecorder.state === "inactive") return;
  clearInterval(timerInterval);
  timerInterval = null;
  mediaRecorder.stop();
  recordBtn.classList.remove("recording");
  recordBtn.setAttribute("aria-pressed", "false");
  recordLabel.textContent = "Record";
}

function stopMediaTracks() {
  if (mediaStream) {
    for (const track of mediaStream.getTracks()) track.stop();
    mediaStream = null;
  }
}

async function blobToWavFile(blob) {
  const buffer = await blob.arrayBuffer();
  const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const decoded = await audioCtx.decodeAudioData(buffer.slice(0));
  await audioCtx.close();

  const sr = decoded.sampleRate;
  const ch = decoded.numberOfChannels;
  const len = decoded.length;
  // Mix to mono for ASR.
  const mono = new Float32Array(len);
  for (let c = 0; c < ch; c++) {
    const data = decoded.getChannelData(c);
    for (let i = 0; i < len; i++) mono[i] += data[i] / ch;
  }
  const wavBuffer = encodeWav(mono, sr);
  return new File([wavBuffer], `recording-${Date.now()}.wav`, { type: "audio/wav" });
}

function encodeWav(samples, sampleRate) {
  const bytesPerSample = 2;
  const blockAlign = bytesPerSample;
  const buffer = new ArrayBuffer(44 + samples.length * bytesPerSample);
  const view = new DataView(buffer);

  writeString(view, 0, "RIFF");
  view.setUint32(4, 36 + samples.length * bytesPerSample, true);
  writeString(view, 8, "WAVE");
  writeString(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * blockAlign, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, 16, true);
  writeString(view, 36, "data");
  view.setUint32(40, samples.length * bytesPerSample, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return buffer;
}

function writeString(view, offset, str) {
  for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
}

recordBtn.addEventListener("click", async () => {
  if (recordBtn.classList.contains("recording")) {
    stopRecording();
  } else {
    await startRecording();
  }
});

dropzone.addEventListener("click", (e) => {
  if (e.target.closest("audio")) return;
  fileInput.click();
});
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});
fileInput.addEventListener("change", () => {
  if (fileInput.files?.[0]) setFile(fileInput.files[0]);
});

["dragenter", "dragover"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
});
["dragleave", "drop"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  });
});
dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (file) setFile(file);
});

transcribeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  if (recordBtn.classList.contains("recording")) stopRecording();

  const modelId = modelSelect.value;
  if (!modelId) return;

  transcribeBtn.disabled = true;
  statusEl.textContent = "Transcribing… first load can take a minute";
  resultEl.hidden = true;

  const body = new FormData();
  body.append("model_id", modelId);
  body.append("audio", selectedFile);

  try {
    const res = await fetch("/api/transcribe", { method: "POST", body });
    const data = await res.json();
    if (!res.ok) {
      const detail = Array.isArray(data.detail)
        ? data.detail.map((d) => d.msg || d).join("; ")
        : data.detail || "Transcription failed";
      throw new Error(detail);
    }

    transcriptEl.textContent = data.text || "(empty transcript)";
    metaEl.textContent = `${data.elapsed_sec}s on ${data.device} · clip ${data.duration_sec}s · ${data.model_id}`;
    resultEl.hidden = false;
    statusEl.textContent = "Done";
  } catch (err) {
    statusEl.textContent = err.message || "Transcription failed";
    console.error(err);
  } finally {
    transcribeBtn.disabled = false;
  }
});

window.addEventListener("beforeunload", () => {
  if (recordBtn.classList.contains("recording")) stopRecording();
  stopMediaTracks();
});

init();
