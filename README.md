# CAMGR

CAMGR is an efficient context-faithful RAG pipeline for knowledge-conflict question answering.

The default method in this release is:

```text
Direct Self-Fact Mining
  -> Multi-Granularity Retrieval with Cross-Granularity Fusion
  -> Context-First Prompting
```

It is built from the FaithfulRAG pipeline and keeps ablation switches for the original three-step fact mining, uniform fusion, and optional NLI-based conflict-aware fusion.

## What Is Included

- `run_camgr.py`: end-to-end experiment runner.
- `camgr/`: CAMGR pipeline package.
- `datas/`: benchmark files used by the runner.
- `requirements.txt`: lightweight Python dependencies for the CAMGR code.

## Method Defaults

The runner defaults to the final CAMGR configuration:

| Stage | Default |
|---|---|
| Stage 1 | `--fact-mining-type direct` |
| Stage 2 retrieval | `--retrieval-mode cosine` |
| Stage 2 fusion | `--fusion-method cross_granularity` |
| Stage 3 | context-first `normal_cot` prompting |
| Stage 1 max tokens | `1000` |
| Stage 3 max tokens | `512` |

`conflict_aware` fusion is kept as an optional NLI-based ablation, not the default method.

## Installation

Create an environment and install dependencies:

```bash
cd CAMGR
conda create -n camgr python=3.10 -y
conda activate camgr
pip install -r requirements.txt
```

If you want to serve a local model with vLLM, install vLLM separately according to your CUDA/PyTorch setup. The CAMGR runner only needs an OpenAI-compatible chat completion endpoint.

## Model Setup

Start an OpenAI-compatible LLM server. For example, with vLLM:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model /path/to/Qwen2.5-7B-Instruct \
  --served-model-name Qwen2.5-7B-Instruct \
  --host 0.0.0.0 \
  --port 8002 \
  --tensor-parallel-size 1
```

By default, CAMGR looks for the embedding model locally first:

- `./all-MiniLM-L6-v2`
- `./models/all-MiniLM-L6-v2`
- `../Faithful-RAG-new/all-MiniLM-L6-v2`

If no local model is found, it falls back to the HuggingFace model id:

```text
sentence-transformers/all-MiniLM-L6-v2
```

For the optional NLI ablation, CAMGR similarly searches for `nli-deberta-v3-large` locally and otherwise uses:

```text
cross-encoder/nli-deberta-v3-large
```

## Quick Smoke Test

Validate arguments, data files, and model references without loading models or making LLM calls:

```bash
python run_camgr.py \
  --dataset RealtimeQA \
  --sample-size 2 \
  --dry-run
```

## Run CAMGR

Run the final CAMGR method on all four datasets:

```bash
python run_camgr.py \
  --dataset FaithEval,RealtimeQA,MuSiQue,SQuAD \
  --fact-mining-type direct \
  --retrieval-mode cosine \
  --fusion-method cross_granularity \
  --generation-type normal_cot \
  --base-url http://127.0.0.1:8002/v1 \
  --model-name Qwen2.5-7B-Instruct \
  --stage1-max-tokens 1000 \
  --max-tokens 512 \
  --results-dir results_paper_main/camgr_direct_cross_cf \
  --overwrite
```

For a small test run:

```bash
python run_camgr.py \
  --dataset RealtimeQA \
  --sample-size 5 \
  --base-url http://127.0.0.1:8002/v1 \
  --model-name Qwen2.5-7B-Instruct \
  --results-dir results_smoke/camgr_realtimeqa_5 \
  --overwrite
```

## Ablations

Original three-step fact mining:

```bash
python run_camgr.py \
  --dataset RealtimeQA \
  --fact-mining-type default \
  --base-url http://127.0.0.1:8002/v1 \
  --model-name Qwen2.5-7B-Instruct
```

Uniform multi-granularity fusion:

```bash
python run_camgr.py \
  --dataset RealtimeQA \
  --fusion-method uniform \
  --base-url http://127.0.0.1:8002/v1 \
  --model-name Qwen2.5-7B-Instruct
```

Optional NLI-based conflict-aware fusion:

```bash
python run_camgr.py \
  --dataset RealtimeQA \
  --fusion-method conflict_aware \
  --nli-device cuda \
  --base-url http://127.0.0.1:8002/v1 \
  --model-name Qwen2.5-7B-Instruct
```

## Outputs

Results are written under `<results-dir>/<dataset>/`:

- `*_self_facts.json`: Stage 1 self-facts.
- `*_topk_chunks.json`: Stage 2 retrieved evidence.
- `*_predictions.json`: Stage 3 generated predictions.
- `*_evaluation.json`: EM / ACC / F1.
- `*_details.json`: per-sample predictions and scores.
- `*_meta.json`: configuration, runtime, and file paths.
- `camgr_summary.json`: cross-dataset summary.

The runner caches each stage. Use `--overwrite` to recompute all stages.

## Data

The included `datas/` directory contains:

- `faitheval_data.json`
- `timeqa_2022_nota.json`
- `musique_negative.json`
- `musique_golden.json`
- `squad_negative.json`
- `squad_golden.json`

`MuSiQue` and `SQuAD` use the negative/substituted files for evaluation. The golden files are provided for optional context-faithfulness analyses such as parametric-memory checks.

## Notes For Reproducibility

- The paper experiments used Qwen2.5-7B-Instruct served through vLLM.
- Generation uses `temperature=0.0` and `top_p=1.0`.
- Reported average scores should specify whether they are macro averages over datasets or sample-weighted averages.
- RealtimeQA contains `I don't know` / NOTA examples and can be more sensitive to prompt and fact-generation differences than the substitution-style datasets.
