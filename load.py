"""Load the Patois ASR fine-tune corpus."""

from common.data import TRAIN_DATASET_ID, load_asr_dataset, prepare_splits

if __name__ == "__main__":
    ds = load_asr_dataset(TRAIN_DATASET_ID)
    splits = prepare_splits(ds)
    print(splits)
