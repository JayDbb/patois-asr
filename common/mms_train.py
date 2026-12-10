from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import DatasetDict
from transformers import (
    Trainer,
    TrainingArguments,
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
)

from common.data import TRAIN_DATASET_ID, load_asr_dataset, prepare_splits, resolve_audio
from common.device import get_device, use_fp16


@dataclass
class MMSTrainConfig:
    model_id: str = "facebook/mms-1b-all"
    output_dir: Path = Path(".")
    # 3e-4 is the usual CTC fine-tune LR when the CNN encoder is frozen.
    learning_rate: float = 3e-4
    num_train_epochs: float = 4.0
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.1
    logging_steps: int = 25
    eval_steps: int = 200
    save_steps: int = 200
    seed: int = 42
    # Target Jamaican English / Patois via MMS English adapter id when present.
    target_lang: str = "eng"


class DataCollatorCTCWithPadding:
    def __init__(self, processor: Wav2Vec2Processor, padding: bool | str = "longest"):
        self.processor = processor
        self.padding = padding

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_values": f["input_values"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]
        batch = self.processor.feature_extractor.pad(
            input_features, padding=self.padding, return_tensors="pt"
        )
        labels_batch = self.processor.tokenizer.pad(
            label_features, padding=self.padding, return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        batch["labels"] = labels
        return batch


def run_mms_finetune(cfg: MMSTrainConfig) -> Path:
    device = get_device()
    fp16 = use_fp16(device)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_asr_dataset(TRAIN_DATASET_ID)
    splits = prepare_splits(raw, seed=cfg.seed)

    vocab_file = cfg.output_dir / "vocab.json"
    _build_vocab(splits["train"]["transcript"], vocab_file)

    tokenizer = Wav2Vec2CTCTokenizer(
        str(vocab_file),
        unk_token="[UNK]",
        pad_token="[PAD]",
        word_delimiter_token="|",
    )
    feature_extractor = Wav2Vec2FeatureExtractor(
        feature_size=1,
        sampling_rate=16_000,
        padding_value=0.0,
        do_normalize=True,
        return_attention_mask=True,
    )
    processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)

    model = Wav2Vec2ForCTC.from_pretrained(
        cfg.model_id,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        feat_proj_dropout=0.0,
        mask_time_prob=0.05,
        layerdrop=0.0,
        ctc_loss_reduction="mean",
        pad_token_id=processor.tokenizer.pad_token_id,
        vocab_size=len(processor.tokenizer),
        ignore_mismatched_sizes=True,
    )
    # Freeze CNN feature encoder — adapts transformer + CTC head to Patois with far less VRAM.
    model.freeze_feature_encoder()
    try:
        # Prefer language-adapter FT when the checkpoint ships eng adapters.
        model.load_adapter(cfg.target_lang)
        model.init_adapter_layers()
        model.freeze_base_model()
        for param in model._get_adapters().values():
            param.requires_grad = True
        # Custom char vocab replaces the LM head — keep it trainable after freeze_base_model.
        for param in model.lm_head.parameters():
            param.requires_grad = True
    except Exception as exc:  # noqa: BLE001 — adapters optional depending on checkpoint layout
        print(f"MMS adapter load skipped ({exc}); training unfrozen transformer + head only.")


    prepared = _prepare_mms_dataset(splits, processor)

    training_args = TrainingArguments(
        output_dir=str(cfg.output_dir / "checkpoints"),
        group_by_length=True,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        num_train_epochs=cfg.num_train_epochs,
        fp16=fp16,
        eval_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_steps=cfg.save_steps,
        logging_steps=cfg.logging_steps,
        report_to=[],
        seed=cfg.seed,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=prepared["train"],
        eval_dataset=prepared["validation"],
        processing_class=processor.feature_extractor,
        data_collator=DataCollatorCTCWithPadding(processor),
    )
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
        "target_lang": cfg.target_lang,
        "train_dataset": TRAIN_DATASET_ID,
    }
    (cfg.output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2))
    print(f"Saved MMS weights to {weights_dir}")
    return weights_dir


def _build_vocab(transcripts: list[str], vocab_file: Path) -> None:
    chars: set[str] = set()
    for text in transcripts:
        chars.update(text.lower())
    chars.discard(" ")
    vocab = {c: i for i, c in enumerate(sorted(chars))}
    vocab["|"] = len(vocab)
    vocab["[UNK]"] = len(vocab)
    vocab["[PAD]"] = len(vocab)
    vocab_file.write_text(json.dumps(vocab, ensure_ascii=False, indent=2))


def _prepare_mms_dataset(splits: DatasetDict, processor: Wav2Vec2Processor) -> DatasetDict:
    def map_example(batch: dict[str, Any]) -> dict[str, Any]:
        audio = resolve_audio(batch["audio"])
        inputs = processor(
            audio["array"], sampling_rate=audio["sampling_rate"]
        ).input_values[0]
        # Character CTC over lowercased text — MMS/CTC heads expect compact alphabets.
        labels = processor.tokenizer(batch["transcript"].lower()).input_ids
        return {"input_values": inputs, "labels": labels, "length": len(inputs)}

    cols = splits["train"].column_names
    out = DatasetDict()
    for name, split in splits.items():
        out[name] = split.map(map_example, remove_columns=cols, desc=f"mms-prep-{name}")
    return out
