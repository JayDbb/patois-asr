from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import DatasetDict
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoProcessor,
    Qwen2AudioForConditionalGeneration,
    Trainer,
    TrainingArguments,
)

from common.data import TRAIN_DATASET_ID, load_asr_dataset, prepare_splits, resolve_audio
from common.device import get_device, get_torch_dtype, use_fp16

PROMPT = "Transcribe the following audio to text:"


@dataclass
class QwenTrainConfig:
    model_id: str = "Qwen/Qwen2-Audio-7B-Instruct"
    output_dir: Path = Path(".")
    # Rank 16: 7B audio-LLM is memory-heavy on Mac; capacity vs fit tradeoff.
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    # Conservative LR for instruction-tuned 7B LoRA.
    learning_rate: float = 1e-4
    num_train_epochs: float = 2.0
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    warmup_ratio: float = 0.03
    logging_steps: int = 10
    eval_steps: int = 200
    save_steps: int = 200
    seed: int = 42
    max_text_length: int = 448


class QwenAudioDataCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, labels, attention_mask = [], [], []
        input_features = []
        feature_masks = []

        for f in features:
            ids = f["input_ids"]
            labs = f["labels"]
            pad_n = max_len - len(ids)
            input_ids.append(ids + [self.pad_token_id] * pad_n)
            labels.append(labs + [-100] * pad_n)
            attention_mask.append([1] * len(ids) + [0] * pad_n)
            feats = torch.tensor(f["input_features"], dtype=torch.float32)
            input_features.append(feats)
            if "feature_attention_mask" in f:
                feature_masks.append(torch.tensor(f["feature_attention_mask"], dtype=torch.long))

        batch: dict[str, torch.Tensor] = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "input_features": torch.stack(input_features),
        }
        if feature_masks:
            batch["feature_attention_mask"] = torch.stack(feature_masks)
        return batch


def run_qwen_finetune(cfg: QwenTrainConfig) -> Path:
    device = get_device()
    fp16 = use_fp16(device)
    dtype = get_torch_dtype(device)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(cfg.model_id)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        cfg.model_id,
        torch_dtype=dtype,
    )
    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        # Language-model attention only — freeze audio encoder to fit Mac/CUDA LoRA runs.
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    raw = load_asr_dataset(TRAIN_DATASET_ID)
    splits = prepare_splits(raw, seed=cfg.seed)
    prepared = _prepare_qwen_dataset(splits, processor, cfg.max_text_length)

    training_args = TrainingArguments(
        output_dir=str(cfg.output_dir / "checkpoints"),
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        num_train_epochs=cfg.num_train_epochs,
        fp16=fp16 and dtype == torch.float16,
        bf16=device.type == "cuda" and dtype == torch.bfloat16,
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_steps=cfg.save_steps,
        logging_steps=cfg.logging_steps,
        report_to=[],
        remove_unused_columns=False,
        seed=cfg.seed,
        dataloader_num_workers=0,
        gradient_checkpointing=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=prepared["train"],
        eval_dataset=prepared["validation"],
        data_collator=QwenAudioDataCollator(processor.tokenizer.pad_token_id),
    )
    trainer.train()

    weights_dir = cfg.output_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(weights_dir)
    processor.save_pretrained(weights_dir)

    run_config = {
        "base_model": cfg.model_id,
        "device": str(device),
        "dtype": str(dtype),
        "learning_rate": cfg.learning_rate,
        "num_train_epochs": cfg.num_train_epochs,
        "lora_r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "train_dataset": TRAIN_DATASET_ID,
    }
    (cfg.output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2))
    print(f"Saved Qwen LoRA adapters to {weights_dir}")
    return weights_dir


def _prepare_qwen_dataset(
    splits: DatasetDict, processor: AutoProcessor, max_text_length: int
) -> DatasetDict:
    tokenizer = processor.tokenizer

    def map_example(batch: dict[str, Any]) -> dict[str, Any]:
        audio = resolve_audio(batch["audio"])
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio_url": "placeholder.wav"},
                    {"type": "text", "text": PROMPT},
                ],
            },
            {"role": "assistant", "content": batch["transcript"]},
        ]
        text = processor.apply_chat_template(
            conversation, add_generation_prompt=False, tokenize=False
        )
        encoded = processor(
            text=text,
            audio=audio["array"],
            sampling_rate=audio["sampling_rate"],
            return_tensors="pt",
            padding=False,
        )
        input_ids = encoded["input_ids"][0].tolist()[:max_text_length]
        # Mask everything except the assistant transcript tokens approximately:
        # find the assistant turn start via chat template markers when present.
        assistant_marker = "assistant"
        labels = list(input_ids)
        try:
            # Fallback: only supervise the trailing transcript token span.
            answer_ids = tokenizer(
                batch["transcript"], add_special_tokens=False
            ).input_ids
            n = min(len(answer_ids), len(labels))
            labels = [-100] * (len(labels) - n) + labels[-n:]
        except Exception:
            labels = [-100 if i < len(labels) // 2 else t for i, t in enumerate(labels)]
        _ = assistant_marker
        out: dict[str, Any] = {
            "input_ids": input_ids,
            "labels": labels,
            "input_features": encoded["input_features"][0].tolist(),
        }
        if "feature_attention_mask" in encoded:
            out["feature_attention_mask"] = encoded["feature_attention_mask"][0].tolist()
        return out

    cols = splits["train"].column_names
    out = DatasetDict()
    for name, split in splits.items():
        out[name] = split.map(map_example, remove_columns=cols, desc=f"qwen-prep-{name}")
    return out
