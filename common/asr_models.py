from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from common.device import get_device, get_torch_dtype

ROOT = Path(__file__).resolve().parents[1]
TL = ROOT / "models"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    kind: str
    base_id: str
    weights_dir: Path | None


CATALOG: list[ModelSpec] = [
    ModelSpec("whisper-medium-base", "Whisper Medium (base)", "whisper", "openai/whisper-medium", None),
    ModelSpec(
        "whisper-medium-ft",
        "Whisper Medium (fine-tuned)",
        "whisper",
        "openai/whisper-medium",
        TL / "whisper" / "medium" / "weights",
    ),
    ModelSpec("whisper-large-base", "Whisper Large v3 (base)", "whisper", "openai/whisper-large-v3", None),
    ModelSpec(
        "whisper-large-ft",
        "Whisper Large v3 (fine-tuned)",
        "whisper",
        "openai/whisper-large-v3",
        TL / "whisper" / "large" / "weights",
    ),
    ModelSpec("mms-base", "MMS 1B (base)", "mms", "facebook/mms-1b-all", None),
    ModelSpec("mms-ft", "MMS 1B (fine-tuned)", "mms", "facebook/mms-1b-all", TL / "mms" / "weights"),
    ModelSpec("parakeet-base", "Parakeet TDT 0.6B (base)", "parakeet", "nvidia/parakeet-tdt-0.6b-v2", None),
    ModelSpec(
        "parakeet-ft",
        "Parakeet TDT 0.6B (fine-tuned)",
        "parakeet",
        "nvidia/parakeet-tdt-0.6b-v2",
        TL / "parakeet" / "weights",
    ),
    ModelSpec("qwen-base", "Qwen2-Audio 7B (base)", "qwen", "Qwen/Qwen2-Audio-7B-Instruct", None),
    ModelSpec(
        "qwen-ft",
        "Qwen2-Audio 7B (fine-tuned)",
        "qwen",
        "Qwen/Qwen2-Audio-7B-Instruct",
        TL / "qwen" / "weights",
    ),
]


def list_models() -> list[dict[str, Any]]:
    return [
        {
            "id": m.id,
            "label": m.label,
            "kind": m.kind,
            "available": weights_ready(m),
            "fine_tuned": m.weights_dir is not None,
        }
        for m in CATALOG
    ]


def get_spec(model_id: str) -> ModelSpec:
    for m in CATALOG:
        if m.id == model_id:
            return m
    raise KeyError(f"Unknown model id: {model_id}")


def weights_ready(spec: ModelSpec) -> bool:
    if spec.weights_dir is None:
        return True
    if not spec.weights_dir.exists():
        return False
    if spec.kind == "parakeet":
        return any(spec.weights_dir.glob("*.nemo")) or any(spec.weights_dir.iterdir())
    return any(spec.weights_dir.iterdir())


class ModelCache:
    def __init__(self) -> None:
        self._id: str | None = None
        self._predict: Callable[[np.ndarray, int], str] | None = None
        self._device = get_device()

    def predict(self, model_id: str, array: np.ndarray, sr: int) -> str:
        if self._id != model_id or self._predict is None:
            spec = get_spec(model_id)
            if not weights_ready(spec):
                raise FileNotFoundError(f"Weights not found for {model_id}")
            self._predict = load_predictor(spec, self._device)
            self._id = model_id
        assert self._predict is not None
        return self._predict(array, sr)


def load_predictor(spec: ModelSpec, device: torch.device) -> Callable[[np.ndarray, int], str]:
    if spec.kind == "whisper":
        return _load_whisper(spec, device)
    if spec.kind == "mms":
        return _load_mms(spec, device)
    if spec.kind == "qwen":
        return _load_qwen(spec, device)
    if spec.kind == "parakeet":
        return _load_parakeet(spec, device)
    raise ValueError(spec.kind)


def _load_whisper(spec: ModelSpec, device: torch.device) -> Callable[[np.ndarray, int], str]:
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    proc_src = str(spec.weights_dir) if spec.weights_dir is not None else spec.base_id
    processor = WhisperProcessor.from_pretrained(proc_src, language="en", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(spec.base_id)
    if spec.weights_dir is not None:
        model = PeftModel.from_pretrained(model, str(spec.weights_dir))
    model.to(device)
    model.eval()

    def predict(array: np.ndarray, sr: int) -> str:
        inputs = processor(array, sampling_rate=sr, return_tensors="pt")
        input_features = inputs.input_features.to(device)
        with torch.no_grad():
            ids = model.generate(input_features, language="en", task="transcribe")
        return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    return predict


def _load_mms(spec: ModelSpec, device: torch.device) -> Callable[[np.ndarray, int], str]:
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

    def predict(array: np.ndarray, sr: int) -> str:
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


def _load_qwen(spec: ModelSpec, device: torch.device) -> Callable[[np.ndarray, int], str]:
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

    dtype = get_torch_dtype(device)
    processor = AutoProcessor.from_pretrained(
        str(spec.weights_dir) if spec.weights_dir is not None else spec.base_id
    )
    model = Qwen2AudioForConditionalGeneration.from_pretrained(spec.base_id, torch_dtype=dtype)
    if spec.weights_dir is not None:
        model = PeftModel.from_pretrained(model, str(spec.weights_dir))
    model.to(device)
    model.eval()
    prompt = "Transcribe the following audio to text:"

    def predict(array: np.ndarray, sr: int) -> str:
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


def _load_parakeet(spec: ModelSpec, device: torch.device) -> Callable[[np.ndarray, int], str]:
    try:
        from nemo.collections.asr.models import ASRModel
    except ImportError as exc:
        raise RuntimeError("nemo_toolkit[asr] required for Parakeet") from exc

    if spec.weights_dir is not None:
        nemo_files = list(spec.weights_dir.glob("*.nemo"))
        if not nemo_files:
            raise FileNotFoundError(f"No .nemo file in {spec.weights_dir}")
        model = ASRModel.restore_from(str(nemo_files[0]))
    else:
        model = ASRModel.from_pretrained(model_name=spec.base_id)
    model.eval()

    def predict(array: np.ndarray, sr: int) -> str:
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
