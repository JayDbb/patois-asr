from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _candidate in (HERE, *HERE.parents):
    if (_candidate / "common" / "data.py").exists():
        sys.path.insert(0, str(_candidate))
        break

from common.parakeet_train import ParakeetTrainConfig, run_parakeet_finetune

MODEL_ID = "nvidia/parakeet-tdt-0.6b-v2"


def main() -> None:
    run_parakeet_finetune(
        ParakeetTrainConfig(
            model_id=MODEL_ID,
            output_dir=HERE,
            # 0.6B TDT fits a single modern GPU at batch 4; lower if you OOM.
            batch_size=4,
            max_steps=5000,
            learning_rate=1e-4,
        )
    )


if __name__ == "__main__":
    main()
