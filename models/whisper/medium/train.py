from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _candidate in (HERE, *HERE.parents):
    if (_candidate / "common" / "data.py").exists():
        sys.path.insert(0, str(_candidate))
        break

from common.whisper_train import WhisperTrainConfig, run_whisper_finetune

# Medium is the Mac-friendly run; same LoRA recipe as large for fair compare.
MODEL_ID = "openai/whisper-medium"


def main() -> None:
    run_whisper_finetune(
        WhisperTrainConfig(
            model_id=MODEL_ID,
            output_dir=HERE,
            # Mac smoke: ~5 h of audio instead of the full ~42 h corpus.
            # max_train_hours=5.0,
            # max_val_hours=0.25,
            # 1 epoch keeps the smoke run finishable on Apple Silicon.
            num_train_epochs=1.0,
            # Overridden to 1 automatically on MPS inside whisper_train.
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            # Log often so the running % callback updates frequently.
            logging_steps=1,
            eval_steps=100,
            save_steps=100,
            warmup_steps=20,
        )
    )


if __name__ == "__main__":
    main()
