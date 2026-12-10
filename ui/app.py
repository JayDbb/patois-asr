from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.asr_models import ModelCache, list_models  # noqa: E402
from common.device import get_device  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
TARGET_SR = 16_000

app = FastAPI(title="Patois ASR")
cache = ModelCache()

app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "device": str(get_device())}


@app.get("/api/models")
def models() -> dict:
    return {"models": list_models(), "device": str(get_device())}


@app.post("/api/transcribe")
async def transcribe(
    model_id: str = Form(...),
    audio: UploadFile = File(...),
) -> dict:
    raw = await audio.read()
    if not raw:
        raise HTTPException(400, "Empty audio upload")

    try:
        array, sr = _load_audio_bytes(raw)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"Could not decode audio: {exc}") from exc

    t0 = time.time()
    try:
        text = cache.predict(model_id, array, sr)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"Transcription failed: {exc}") from exc

    return {
        "text": text,
        "model_id": model_id,
        "duration_sec": round(len(array) / sr, 2),
        "elapsed_sec": round(time.time() - t0, 2),
        "device": str(get_device()),
    }


def _load_audio_bytes(raw: bytes) -> tuple[np.ndarray, int]:
    try:
        array, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    except Exception:
        array, sr = librosa.load(io.BytesIO(raw), sr=None, mono=True)
        array = np.asarray(array, dtype=np.float32)
    if array.ndim > 1:
        array = np.mean(array, axis=-1)
    if int(sr) != TARGET_SR:
        array = librosa.resample(array, orig_sr=int(sr), target_sr=TARGET_SR)
        sr = TARGET_SR
    return np.asarray(array, dtype=np.float32), int(sr)


def main() -> None:
    import uvicorn

    uvicorn.run("ui.app:app", host="127.0.0.1", port=7860, reload=False)


if __name__ == "__main__":
    main()
