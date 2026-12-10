from __future__ import annotations

import io
import os
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from datasets import Audio, Dataset, DatasetDict, load_dataset

TRAIN_DATASET_ID = "neddamj/asr-explicit-rating-data"
TARGET_SR = 16_000


def load_asr_dataset(
    dataset_id: str | None = None,
    *,
    split: str | None = None,
) -> Dataset | DatasetDict:
    """Load an ASR dataset with audio + transcript columns at 16 kHz.

    `dataset_id` may be a Hugging Face dataset id, or `local:/path` / a plain
    filesystem path to a saved Dataset / DatasetDict directory.

    Audio is kept undecoded in Arrow (decode=False) so we avoid the
    datasets→torchcodec→FFmpeg stack and decode with soundfile/librosa instead.
    """
    dataset_id = dataset_id or os.environ.get("TRAIN_DATASET", TRAIN_DATASET_ID)

    if dataset_id.startswith("local:"):
        path = dataset_id.removeprefix("local:")
        ds: Any = (
            DatasetDict.load_from_disk(path)
            if os.path.isdir(os.path.join(path, "train")) or _looks_like_dataset_dict(path)
            else Dataset.load_from_disk(path)
        )
    elif os.path.isdir(dataset_id) and (
        os.path.exists(os.path.join(dataset_id, "dataset_info.json"))
        or os.path.exists(os.path.join(dataset_id, "state.json"))
        or _looks_like_dataset_dict(dataset_id)
    ):
        ds = (
            DatasetDict.load_from_disk(dataset_id)
            if _looks_like_dataset_dict(dataset_id)
            else Dataset.load_from_disk(dataset_id)
        )
    else:
        ds = load_dataset(dataset_id, split=split) if split else load_dataset(dataset_id)

    if isinstance(ds, DatasetDict):
        for key in ds:
            ds[key] = _normalize_split(ds[key])
        return ds
    return _normalize_split(ds)


def prepare_splits(
    ds: Dataset | DatasetDict,
    *,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> DatasetDict:
    """95/5 train/val for early stopping only — not the external benchmark set."""
    if isinstance(ds, DatasetDict):
        if "train" in ds and ("validation" in ds or "val" in ds):
            val_key = "validation" if "validation" in ds else "val"
            return DatasetDict({"train": ds["train"], "validation": ds[val_key]})
        base = ds["train"] if "train" in ds else next(iter(ds.values()))
    else:
        base = ds

    split = base.train_test_split(test_size=val_ratio, seed=seed)
    return DatasetDict({"train": split["train"], "validation": split["test"]})


def audio_duration_seconds(audio: dict[str, Any]) -> float:
    """Duration in seconds without fully decoding to PCM when possible."""
    if audio is None:
        return 0.0
    if "array" in audio and audio["array"] is not None:
        sr = int(audio.get("sampling_rate") or TARGET_SR)
        return float(len(audio["array"]) / sr)
    try:
        if audio.get("bytes"):
            return float(sf.info(io.BytesIO(audio["bytes"])).duration)
        if audio.get("path"):
            return float(sf.info(audio["path"]).duration)
    except Exception:
        resolved = resolve_audio(audio)
        return float(len(resolved["array"]) / resolved["sampling_rate"])
    return 0.0


def subset_by_hours(
    ds: Dataset,
    max_hours: float,
    *,
    seed: int = 42,
    desc: str = "subset",
) -> Dataset:
    """Keep a shuffled prefix until cumulative audio duration reaches `max_hours`."""
    if max_hours is None or max_hours <= 0:
        return ds

    target_seconds = max_hours * 3600.0
    shuffled = ds.shuffle(seed=seed)
    keep_indices: list[int] = []
    total = 0.0
    n = len(shuffled)

    for i in range(n):
        total += audio_duration_seconds(shuffled[i]["audio"])
        keep_indices.append(i)
        pct = min(100.0, 100.0 * total / target_seconds)
        if i == 0 or (i + 1) % 50 == 0 or total >= target_seconds:
            print(
                f"\r[{desc}] {pct:6.2f}%  "
                f"{total / 3600.0:.2f}/{max_hours:.2f} h  "
                f"({len(keep_indices)} clips)",
                end="",
                flush=True,
            )
        if total >= target_seconds:
            break

    print()
    print(
        f"[{desc}] selected {len(keep_indices)} clips "
        f"({total / 3600.0:.2f} h of {max_hours:.2f} h target)"
    )
    return shuffled.select(keep_indices)


def resolve_audio(audio: dict[str, Any], *, sampling_rate: int = TARGET_SR) -> dict[str, Any]:
    """Decode an HF Audio cell into float32 mono PCM at `sampling_rate`."""
    if audio is None:
        raise ValueError("audio cell is None")

    # Already-decoded path (older datasets / manual decode).
    if "array" in audio and audio["array"] is not None:
        array = np.asarray(audio["array"], dtype=np.float32)
        sr = int(audio.get("sampling_rate") or sampling_rate)
        if sr != sampling_rate:
            array = librosa.resample(array, orig_sr=sr, target_sr=sampling_rate)
        if array.ndim > 1:
            array = np.mean(array, axis=-1)
        return {"array": array.astype(np.float32), "sampling_rate": sampling_rate}

    array: np.ndarray | None = None
    sr = sampling_rate
    if audio.get("bytes"):
        array, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=False)
    elif audio.get("path"):
        array, sr = sf.read(audio["path"], dtype="float32", always_2d=False)
    else:
        raise ValueError(f"Unrecognized audio cell keys: {list(audio.keys())}")

    if array.ndim > 1:
        array = np.mean(array, axis=-1)
    if int(sr) != sampling_rate:
        array = librosa.resample(array, orig_sr=int(sr), target_sr=sampling_rate)
    return {"array": np.asarray(array, dtype=np.float32), "sampling_rate": sampling_rate}


def _normalize_split(ds: Dataset) -> Dataset:
    cols = set(ds.column_names)
    if "transcript" not in cols and "text" in cols:
        ds = ds.rename_column("text", "transcript")
    if "audio" not in ds.column_names:
        raise ValueError(f"Dataset is missing an 'audio' column; got {ds.column_names}")
    if "transcript" not in ds.column_names:
        raise ValueError(f"Dataset is missing a 'transcript' column; got {ds.column_names}")
    # decode=False avoids torchcodec/FFmpeg; we decode in resolve_audio().
    return ds.cast_column("audio", Audio(sampling_rate=TARGET_SR, decode=False))


def _looks_like_dataset_dict(path: str) -> bool:
    return any(
        os.path.isdir(os.path.join(path, name))
        for name in ("train", "validation", "val", "test")
    )
