from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _candidate in (HERE, *HERE.parents):
    if (_candidate / "common" / "data.py").exists():
        sys.path.insert(0, str(_candidate))
        break

from common.whisper_train import WhisperTrainConfig, run_whisper_finetune

# large-v3 is the strongest open Whisper checkpoint; LoRA keeps Mac + CUDA viable.
MODEL_ID = "openai/whisper-large-v3"


def main() -> None:
    run_whisper_finetune(
        WhisperTrainConfig(
            model_id=MODEL_ID,
            output_dir=HERE,
            # Smaller micro-batch than medium — large-v3 activations dominate VRAM/unified memory.
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            # Slightly lower LR than medium: larger base model, same adapter rank.
            learning_rate=5e-4,
        )
    )


if __name__ == "__main__":
    main()
