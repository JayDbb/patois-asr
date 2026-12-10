from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from tqdm import tqdm

from common.data import (
    TRAIN_DATASET_ID,
    load_asr_dataset,
    prepare_splits,
    resolve_audio,
)
from common.device import get_device, get_torch_dtype
from common.metrics import compute_cer, compute_wer

ROOT = Path(__file__).resolve().parent
TL = ROOT / "models"

# Optional external eval set. If unset, use the same 5% holdout as training
# (prepare_splits seed=42 on TRAIN_DATASET_ID). HF id, local path, or local:/path.
BENCHMARK_DATASET = os.environ.get("BENCHMARK_DATASET")
SPLIT_SEED = int(os.environ.get("BENCHMARK_SPLIT_SEED", "42"))

MAX_SAMPLES = int(os.environ.get("BENCHMARK_MAX_SAMPLES", "0"))  # 0 = all


@dataclass
class ModelSpec:
    name: str
    kind: str
    base_id: str
    weights_dir: Path | None


SPECS: list[ModelSpec] = [
    ModelSpec("whisper-medium-base", "whisper", "openai/whisper-medium", None),
    ModelSpec(
        "whisper-medium-ft",
        "whisper",
        "openai/whisper-medium",
        TL / "whisper" / "medium" / "weights",
    ),
    ModelSpec("whisper-large-base", "whisper", "openai/whisper-large-v3", None),
    ModelSpec(
        "whisper-large-ft",
        "whisper",
        "openai/whisper-large-v3",
        TL / "whisper" / "large" / "weights",
    ),
    ModelSpec("mms-base", "mms", "facebook/mms-1b-all", None),
    ModelSpec("mms-ft", "mms", "facebook/mms-1b-all", TL / "mms" / "weights"),
    ModelSpec("parakeet-base", "parakeet", "nvidia/parakeet-tdt-0.6b-v2", None),
    ModelSpec(
        "parakeet-ft",
        "parakeet",
        "nvidia/parakeet-tdt-0.6b-v2",
        TL / "parakeet" / "weights",
    ),
    ModelSpec("qwen-base", "qwen", "Qwen/Qwen2-Audio-7B-Instruct", None),
    ModelSpec("qwen-ft", "qwen", "Qwen/Qwen2-Audio-7B-Instruct", TL / "qwen" / "weights"),
]


def _load_eval_dataset():
    """Prefer an external bench set; otherwise the train-time validation holdout."""
    if BENCHMARK_DATASET:
        label = BENCHMARK_DATASET
        ds = load_asr_dataset(BENCHMARK_DATASET)
        if hasattr(ds, "keys"):
            split_name = (
                "test"
                if "test" in ds
                else ("validation" if "validation" in ds else "train")
            )
            ds = ds[split_name]
            label = f"{BENCHMARK_DATASET} [{split_name}]"
        return ds, label

    raw = load_asr_dataset(TRAIN_DATASET_ID)
    splits = prepare_splits(raw, seed=SPLIT_SEED)
    label = f"{TRAIN_DATASET_ID} [held-out validation, seed={SPLIT_SEED}]"
    return splits["validation"], label


def main() -> None:
    device = get_device()
    print(f"Device: {device}")

    ds, label = _load_eval_dataset()
    print(f"Benchmark dataset: {label}")
    if MAX_SAMPLES > 0:
        ds = ds.select(range(min(MAX_SAMPLES, len(ds))))
    print(f"Eval clips: {len(ds)}")

    references = [row["transcript"] for row in ds]
    results: list[dict[str, Any]] = []

    for spec in SPECS:
        if spec.weights_dir is not None and not _weights_ready(spec):
            print(f"SKIP {spec.name}: missing weights at {spec.weights_dir}")
            results.append(
                {
                    "name": spec.name,
                    "status": "skipped",
                    "reason": f"missing weights: {spec.weights_dir}",
                }
            )
            continue

        print(f"Evaluating {spec.name} ...")
        try:
            preds = _transcribe_dataset(spec, ds, device)
            wer = compute_wer(references, preds)
            cer = compute_cer(references, preds)
            row = {"name": spec.name, "status": "ok", "wer": wer, "cer": cer, "n": len(preds)}
            print(f"  WER={wer:.4f}  CER={cer:.4f}")
        except Exception as exc:  # noqa: BLE001
            row = {"name": spec.name, "status": "error", "error": str(exc)}
            print(f"  ERROR: {exc}")
        results.append(row)

    _print_table(results)
    out_path = ROOT / "benchmark_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out_path}")


def _weights_ready(spec: ModelSpec) -> bool:
    assert spec.weights_dir is not None
    if not spec.weights_dir.exists():
        return False
    if spec.kind == "parakeet":
        return any(spec.weights_dir.glob("*.nemo")) or any(spec.weights_dir.iterdir())
    return any(spec.weights_dir.iterdir())


def _transcribe_dataset(spec: ModelSpec, ds, device: torch.device) -> list[str]:
    if spec.kind == "whisper":
        fn = _load_whisper(spec, device)
    elif spec.kind == "mms":
        fn = _load_mms(spec, device)
    elif spec.kind == "qwen":
        fn = _load_qwen(spec, device)
    elif spec.kind == "parakeet":
        fn = _load_parakeet(spec, device)
    else:
        raise ValueError(spec.kind)

    preds: list[str] = []
    for row in tqdm(ds, desc=spec.name):
        audio = resolve_audio(row["audio"])
        preds.append(fn(audio["array"], audio["sampling_rate"]))
    return preds


def _load_whisper(spec: ModelSpec, device: torch.device) -> Callable[[Any, int], str]:
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(
        spec.base_id if spec.weights_dir is None else str(spec.weights_dir),
        language="en",
        task="transcribe",
    )
    model = WhisperForConditionalGeneration.from_pretrained(spec.base_id)
    if spec.weights_dir is not None:
        model = PeftModel.from_pretrained(model, str(spec.weights_dir))
    model.to(device)
    model.eval()

    def predict(array, sr: int) -> str:
        inputs = processor(array, sampling_rate=sr, return_tensors="pt")
        input_features = inputs.input_features.to(device)
        with torch.no_grad():
            ids = model.generate(input_features, language="en", task="transcribe")
        return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    return predict


def _load_mms(spec: ModelSpec, device: torch.device) -> Callable[[Any, int], str]:
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    if spec.weights_dir is not None:
        processor = Wav2Vec2Processor.from_pretrained(str(spec.weights_dir))
        model = Wav2Vec2ForCTC.from_pretrained(str(spec.weights_dir))
    else:
        processor = Wav2Vec2Processor.from_pretrained(spec.base_id)
        model = Wav2Vec2ForCTC.from_pretrained(spec.base_id)
        try:
            model.load_adapter("eng")
            model.set_adapter("eng")
        except Exception:
            pass
    model.to(device)
    model.eval()

    def predict(array, sr: int) -> str:
        inputs = processor(array, sampling_rate=sr, return_tensors="pt", padding=True)
        input_values = inputs.input_values.to(device)
        attn = inputs.get("attention_mask")
        if attn is not None:
            attn = attn.to(device)
        with torch.no_grad():
            logits = model(input_values, attention_mask=attn).logits
        pred_ids = torch.argmax(logits, dim=-1)
        return processor.batch_decode(pred_ids)[0].strip()

    return predict


def _load_qwen(spec: ModelSpec, device: torch.device) -> Callable[[Any, int], str]:
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

    dtype = get_torch_dtype(device)
    processor = AutoProcessor.from_pretrained(
        str(spec.weights_dir) if spec.weights_dir is not None else spec.base_id
    )
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        spec.base_id, torch_dtype=dtype
    )
    if spec.weights_dir is not None:
        model = PeftModel.from_pretrained(model, str(spec.weights_dir))
    model.to(device)
    model.eval()

    prompt = "Transcribe the following audio to text:"

    def predict(array, sr: int) -> str:
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio_url": "clip.wav"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )
        inputs = processor(
            text=text, audio=array, sampling_rate=sr, return_tensors="pt", padding=True
        )
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=256)
        prompt_len = inputs["input_ids"].shape[1]
        return processor.batch_decode(
            out[:, prompt_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

    return predict


def _load_parakeet(spec: ModelSpec, device: torch.device) -> Callable[[Any, int], str]:
    if device.type != "cuda":
        # NeMo inference is CUDA-oriented; still attempt CPU restore if user insists.
        print(f"  warning: Parakeet/NeMo on {device} is unsupported officially")

    try:
        from nemo.collections.asr.models import ASRModel
    except ImportError as exc:
        raise RuntimeError(
            "nemo_toolkit[asr] required for Parakeet benchmark entries"
        ) from exc

    if spec.weights_dir is not None:
        nemo_files = list(spec.weights_dir.glob("*.nemo"))
        if not nemo_files:
            raise FileNotFoundError(f"No .nemo file in {spec.weights_dir}")
        model = ASRModel.restore_from(str(nemo_files[0]))
    else:
        model = ASRModel.from_pretrained(model_name=spec.base_id)
    model.eval()

    def predict(array, sr: int) -> str:
        import numpy as np
        import tempfile
        import soundfile as sf

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            sf.write(tmp.name, np.asarray(array), sr)
            hyp = model.transcribe([tmp.name])
        if isinstance(hyp, list):
            first = hyp[0]
            return (first.text if hasattr(first, "text") else str(first)).strip()
        return str(hyp).strip()

    return predict


def _print_table(results: list[dict[str, Any]]) -> None:
    print("\n=== Benchmark ===")
    print(f"{'model':28} {'status':8} {'WER':>8} {'CER':>8}")
    for r in results:
        if r.get("status") == "ok":
            print(
                f"{r['name']:28} {'ok':8} {r['wer']:8.4f} {r['cer']:8.4f}"
            )
        else:
            print(f"{r['name']:28} {r.get('status', '?'):8} {'—':>8} {'—':>8}")


if __name__ == "__main__":
    main()
