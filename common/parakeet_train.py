from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf
from tqdm import tqdm

from common.data import TRAIN_DATASET_ID, load_asr_dataset, prepare_splits, resolve_audio
from common.device import get_device


@dataclass
class ParakeetTrainConfig:
    # NeMo NGC / HF-style pretrained name used by EncDecRNNT / TDT restore.
    model_id: str = "nvidia/parakeet-tdt-0.6b-v2"
    output_dir: Path = Path(".")
    # NeMo ASR fine-tunes usually sit around 1e-4 with a pretrained encoder.
    learning_rate: float = 1e-4
    max_steps: int = 5000
    # Batch 4 is a common NeMo ASR default on a single 24GB GPU; accumulate if OOM.
    batch_size: int = 4
    num_workers: int = 2
    seed: int = 42
    val_check_interval: float = 0.25


def run_parakeet_finetune(cfg: ParakeetTrainConfig) -> Path:
    device = get_device()
    if device.type != "cuda":
        raise SystemExit(
            "Parakeet (NeMo) fine-tuning requires CUDA. "
            f"Current device is '{device}'. Run this script on a CUDA machine; "
            "Mac/MPS is not supported for NeMo ASR training."
        )

    try:
        from nemo.collections.asr.models import ASRModel
    except ImportError as exc:
        raise SystemExit(
            "nemo_toolkit[asr] is required for Parakeet training. "
            "Install on the CUDA machine: pip install 'nemo_toolkit[asr]'"
        ) from exc

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = cfg.output_dir / "nemo_data"
    data_dir.mkdir(parents=True, exist_ok=True)

    raw = load_asr_dataset(TRAIN_DATASET_ID)
    splits = prepare_splits(raw, seed=cfg.seed)
    train_manifest = _export_manifest(splits["train"], data_dir / "train", data_dir / "train_manifest.json")
    val_manifest = _export_manifest(
        splits["validation"], data_dir / "val", data_dir / "val_manifest.json"
    )

    print(f"Restoring pretrained Parakeet: {cfg.model_id}")
    model = ASRModel.from_pretrained(model_name=cfg.model_id)

    model.cfg.train_ds.manifest_filepath = str(train_manifest)
    model.cfg.train_ds.batch_size = cfg.batch_size
    model.cfg.train_ds.num_workers = cfg.num_workers
    model.cfg.train_ds.is_tarred = False

    model.cfg.validation_ds.manifest_filepath = str(val_manifest)
    model.cfg.validation_ds.batch_size = cfg.batch_size
    model.cfg.validation_ds.num_workers = cfg.num_workers

    # Keep optimizer LR explicit — 1e-4 is the usual pretrained ASR fine-tune default.
    if hasattr(model.cfg, "optim") and model.cfg.optim is not None:
        model.cfg.optim.lr = cfg.learning_rate

    model.setup_training_data(model.cfg.train_ds)
    model.setup_validation_data(model.cfg.validation_ds)

    from lightning.pytorch import Trainer
    from lightning.pytorch.callbacks import ModelCheckpoint

    weights_dir = cfg.output_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_cb = ModelCheckpoint(
        dirpath=str(cfg.output_dir / "checkpoints"),
        save_top_k=1,
        monitor="val_wer",
        mode="min",
        filename="parakeet-{step}",
    )

    trainer = Trainer(
        accelerator="gpu",
        devices=1,
        max_steps=cfg.max_steps,
        # 5k steps ≈ light domain adapt on ~9k clips without multi-day runs.
        val_check_interval=cfg.val_check_interval,
        enable_checkpointing=True,
        callbacks=[checkpoint_cb],
        default_root_dir=str(cfg.output_dir / "lightning_logs"),
        log_every_n_steps=25,
    )
    trainer.fit(model)

    nemo_path = weights_dir / "parakeet_finetuned.nemo"
    model.save_to(str(nemo_path))

    run_config = {
        "base_model": cfg.model_id,
        "device": str(device),
        "learning_rate": cfg.learning_rate,
        "max_steps": cfg.max_steps,
        "batch_size": cfg.batch_size,
        "train_dataset": TRAIN_DATASET_ID,
        "weights": str(nemo_path),
    }
    (cfg.output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2))
    print(f"Saved Parakeet NeMo checkpoint to {nemo_path}")
    return weights_dir


def _export_manifest(dataset, wav_dir: Path, manifest_path: Path) -> Path:
    wav_dir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for i, row in enumerate(tqdm(dataset, desc=f"export-{wav_dir.name}")):
        audio = resolve_audio(row["audio"])
        wav_path = wav_dir / f"{i:06d}.wav"
        sf.write(str(wav_path), audio["array"], audio["sampling_rate"])
        duration = float(len(audio["array"]) / audio["sampling_rate"])
        entry = {
            "audio_filepath": str(wav_path.resolve()),
            "duration": duration,
            "text": row["transcript"],
        }
        lines.append(json.dumps(entry, ensure_ascii=False))
    manifest_path.write_text("\n".join(lines) + "\n")
    return manifest_path
