# Patois ASR

Fine-tune open ASR models on Jamaican Patois audio, benchmark them, and try checkpoints in a local UI.

**Train set:** [`neddamj/asr-explicit-rating-data`](https://huggingface.co/datasets/neddamj/asr-explicit-rating-data) (`audio` + `transcript`)  
**Benchmark set:** To Be Determined

## Setup

```bash
source ~/venvs/patois-asr/bin/activate   # or your venv
pip install -r requirements.txt
```

Uses **CUDA → MPS → CPU**. Parakeet (NeMo) training needs CUDA.

## Flow

```mermaid
flowchart LR
  trainData[Train HF dataset] --> trains[per-model train.py]
  trains --> weights[folder weights/]
  benchData[External bench set] --> bench[benchmark.py]
  weights --> bench
  bases[Base HF / NeMo] --> bench
  weights --> ui[ui app]
  bases --> ui
  bench --> report[WER / CER]
```

## Models

| Folder | Base |
|---|---|
| `models/whisper/medium` | `openai/whisper-medium` |
| `models/whisper/large` | `openai/whisper-large-v3` |
| `models/mms` | `facebook/mms-1b-all` |
| `models/parakeet` | `nvidia/parakeet-tdt-0.6b-v2` |
| `models/qwen` | `Qwen/Qwen2-Audio-7B-Instruct` |

Weights save next to each script as `weights/` (+ `run_config.json`).

```mermaid
flowchart TB
  subgraph whisper [Whisper]
    wm[medium/train.py]
    wl[large/train.py]
  end
  subgraph others [Other]
    mms[mms/train.py]
    qwen[qwen/train.py]
    para[parakeet/train.py]
  end
  common[common/ shared data + trainers]
  common --> whisper
  common --> others
```

## Train

```bash
python models/whisper/medium/train.py   
python models/whisper/large/train.py
python models/mms/train.py
python models/qwen/train.py
python models/parakeet/train.py         # CUDA only
```

## Benchmark

Scores **base + fine-tuned** with WER/CER. Skips missing `weights/`.

By default this uses the **same 5% held-out validation split** as training (`prepare_splits`, seed 42). Point `BENCHMARK_DATASET` at a true external set when you have one.

```bash
python benchmark.py
# quick smoke:
BENCHMARK_MAX_SAMPLES=50 python benchmark.py
# external set instead of the holdout:
BENCHMARK_DATASET="hf-user/your-eval-set" python benchmark.py   # or local:./benchmark_data
```

## UI

Upload or **live-record** audio, pick a model from the dropdown.

```bash
python -m ui.app
# → http://127.0.0.1:7860
```

```mermaid
sequenceDiagram
  participant You
  participant UI
  participant API as ui/app.py
  participant Model as asr_models cache
  You->>UI: pick model + audio/record
  UI->>API: POST /api/transcribe
  API->>Model: load once, predict
  Model-->>API: text
  API-->>UI: transcript
```

## Related Papers
[JamPatoisNLI](https://arxiv.org/pdf/2212.03419) | 
[Scaling Speech Technology to 1,000+ Languages](https://arxiv.org/pdf/2305.13516) | 
[Scaling Speech Technology to 1,000+ Languages Repo](https://github.com/facebookresearch/fairseq/tree/main/examples/mms) |
[MMS (CTC) Forced Aligner](https://github.com/MahmoudAshraf97/ctc-forced-aligner)

