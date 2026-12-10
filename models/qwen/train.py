from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _candidate in (HERE, *HERE.parents):
    if (_candidate / "common" / "data.py").exists():
        sys.path.insert(0, str(_candidate))
        break

from common.qwen_train import QwenTrainConfig, run_qwen_finetune

MODEL_ID = "Qwen/Qwen2-Audio-7B-Instruct"


def main() -> None:
    run_qwen_finetune(
        QwenTrainConfig(
            model_id=MODEL_ID,
            output_dir=HERE,
            # Single-sample steps + high accumulation: 7B + audio features need headroom.
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            num_train_epochs=2.0,
        )
    )


if __name__ == "__main__":
    main()
