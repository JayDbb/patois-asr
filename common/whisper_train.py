from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import DatasetDict
from peft import LoraConfig, get_peft_model
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)
from transformers.models.whisper.english_normalizer import BasicTextNormalizer

from common.data import (
    TRAIN_DATASET_ID,
    load_asr_dataset,
    prepare_splits,
    resolve_audio,
    subset_by_hours,
)
from common.device import get_device, use_fp16


@dataclass
class WhisperTrainConfig:
    model_id: str
    output_dir: Path
    # LoRA r/alpha are the HF Whisper-ASR defaults used across PEFT tutorials;
    # r=32 keeps adapters expressive enough for dialect shift without full FT.
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    # Higher LR is standard for LoRA (only adapter params update).
    learning_rate: float = 1e-3
    num_train_epochs: float = 3.0
    # Effective batch ~16 via accumulation; per-device batch stays small for Mac.
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    warmup_steps: int = 100
    logging_steps: int = 25
    eval_steps: int = 200
    save_steps: int = 200
    seed: int = 42
    # Patois is English-lexified and Whisper has no `jam` code — use English
    # decoder path so forced decoder ids stay stable.
    language: str = "en"
    task: str = "transcribe"
    # Cap train audio hours for smoke runs (None / <=0 = use full split).
    max_train_hours: float | None = None
    # Keep a little val audio even on smoke runs so eval still runs.
    max_val_hours: float | None = 0.25


class PercentProgressCallback(TrainerCallback):
    """Heartbeat + percent so MPS runs don't look frozen on the first step."""

    def __init__(self) -> None:
        self._step_t0 = time.time()

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        print(
            f"[train] starting — {state.max_steps} optimizer steps planned "
            f"(first MPS step can take 1–3 min while graphs compile)",
            flush=True,
        )

    def on_step_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self._step_t0 = time.time()
        step = state.global_step + 1
        total = state.max_steps or 0
        pct = 100.0 * state.global_step / total if total else 0.0
        print(f"[train] {pct:6.2f}%  entering step {step}/{total} ...", flush=True)

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        dt = time.time() - self._step_t0
        total = state.max_steps or 0
        pct = 100.0 * state.global_step / total if total else 0.0
        print(
            f"[train] {pct:6.2f}%  finished step {state.global_step}/{total}  ({dt:.1f}s)",
            flush=True,
        )

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        if state.max_steps and state.max_steps > 0:
            pct = 100.0 * state.global_step / state.max_steps
            loss = ""
            if logs and "loss" in logs:
                loss = f"  loss={logs['loss']:.4f}"
            print(
                f"[train] {pct:6.2f}%  "
                f"step {state.global_step}/{state.max_steps}"
                f"{loss}",
                flush=True,
            )


class DataCollatorSpeechSeq2SeqWithPadding:
    def __init__(self, processor: WhisperProcessor):
        self.processor = processor

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def run_whisper_finetune(cfg: WhisperTrainConfig) -> Path:
    device = get_device()
    fp16 = use_fp16(device)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    # MPS: smaller micro-batch + no pin_memory. Batch 4 often looks "stuck" on first step.
    train_bs = cfg.per_device_train_batch_size
    eval_bs = cfg.per_device_eval_batch_size
    grad_accum = cfg.gradient_accumulation_steps
    if device.type == "mps":
        train_bs = min(train_bs, 1)
        eval_bs = min(eval_bs, 1)
        # Keep effective batch near 16.
        grad_accum = max(grad_accum, 16 // max(train_bs, 1))
        print(
            f"[device] MPS — using train_bs={train_bs}, grad_accum={grad_accum}, "
            "pin_memory=False",
            flush=True,
        )

    processor = WhisperProcessor.from_pretrained(
        cfg.model_id, language=cfg.language, task=cfg.task
    )
    model = WhisperForConditionalGeneration.from_pretrained(cfg.model_id)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    # Needed for training; with cache=True decoder training can hang / OOM on MPS.
    model.config.use_cache = False
    model.generation_config.language = cfg.language
    model.generation_config.task = cfg.task

    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=cfg.lora_dropout,
        bias="none",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.enable_input_require_grads()

    raw = load_asr_dataset(TRAIN_DATASET_ID)
    splits = prepare_splits(raw, seed=cfg.seed)
    if cfg.max_train_hours and cfg.max_train_hours > 0:
        splits["train"] = subset_by_hours(
            splits["train"],
            cfg.max_train_hours,
            seed=cfg.seed,
            desc="train-subset",
        )
    if cfg.max_val_hours and cfg.max_val_hours > 0:
        splits["validation"] = subset_by_hours(
            splits["validation"],
            cfg.max_val_hours,
            seed=cfg.seed + 1,
            desc="val-subset",
        )

    prepared = _prepare_whisper_dataset(splits, processor)

    # Warmup scaled down for short smoke runs so we don't burn half the budget warming up.
    warmup_steps = cfg.warmup_steps
    if cfg.max_train_hours and cfg.max_train_hours <= 5:
        warmup_steps = min(warmup_steps, 50)

    # Skip generate-based eval on MPS — Whisper.generate is what usually freezes Mac runs.
    predict_with_generate = device.type == "cuda"
    eval_strategy = "steps" if predict_with_generate else "no"

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(cfg.output_dir / "checkpoints"),
        per_device_train_batch_size=train_bs,
        per_device_eval_batch_size=eval_bs,
        gradient_accumulation_steps=grad_accum,
        learning_rate=cfg.learning_rate,
        warmup_steps=warmup_steps,
        num_train_epochs=cfg.num_train_epochs,
        fp16=fp16,
        bf16=False,
        eval_strategy=eval_strategy,
        eval_steps=cfg.eval_steps,
        save_steps=cfg.save_steps,
        logging_steps=cfg.logging_steps,
        predict_with_generate=predict_with_generate,
        generation_max_length=225,
        report_to=[],
        remove_unused_columns=False,
        label_names=["labels"],
        seed=cfg.seed,
        dataloader_num_workers=0,
        dataloader_pin_memory=device.type == "cuda",
        disable_tqdm=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=prepared["train"],
        eval_dataset=prepared["validation"] if predict_with_generate else None,
        data_collator=DataCollatorSpeechSeq2SeqWithPadding(processor),
        processing_class=processor.feature_extractor,
        callbacks=[PercentProgressCallback()],
    )

    print("[train] launching trainer.train()", flush=True)
    trainer.train()

    weights_dir = cfg.output_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(weights_dir)
    processor.save_pretrained(weights_dir)

    run_config = {
        "base_model": cfg.model_id,
        "device": str(device),
        "fp16": fp16,
        "learning_rate": cfg.learning_rate,
        "num_train_epochs": cfg.num_train_epochs,
        "lora_r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "language": cfg.language,
        "task": cfg.task,
        "train_dataset": TRAIN_DATASET_ID,
        "max_train_hours": cfg.max_train_hours,
        "max_val_hours": cfg.max_val_hours,
        "per_device_train_batch_size": train_bs,
        "gradient_accumulation_steps": grad_accum,
    }
    (cfg.output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2))
    print(f"Saved Whisper adapters to {weights_dir}")
    return weights_dir


def _prepare_whisper_dataset(splits: DatasetDict, processor: WhisperProcessor) -> DatasetDict:
    normalizer = BasicTextNormalizer()

    def map_example(batch: dict[str, Any]) -> dict[str, Any]:
        audio = resolve_audio(batch["audio"])
        feats = processor.feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"]
        ).input_features[0]
        # Keep orthography for labels; normalizer only used if you extend metrics later.
        _ = normalizer
        labels = processor.tokenizer(batch["transcript"]).input_ids
        return {"input_features": feats, "labels": labels}

    cols = splits["train"].column_names
    out = DatasetDict()
    for name, split in splits.items():
        out[name] = split.map(
            map_example,
            remove_columns=cols,
            desc=f"whisper-prep-{name}",
        )
    return out
