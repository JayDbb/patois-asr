from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _candidate in (HERE, *HERE.parents):
    if (_candidate / "common" / "data.py").exists():
        sys.path.insert(0, str(_candidate))
        break

from common.mms_train import MMSTrainConfig, run_mms_finetune

MODEL_ID = "facebook/mms-1b-all"


def main() -> None:
    run_mms_finetune(
        MMSTrainConfig(
            model_id=MODEL_ID,
            output_dir=HERE,
            # Batch kept tiny: 1B CTC + long 15–30s clips stress unified memory on Mac.
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
        )
    )


if __name__ == "__main__":
    main()
