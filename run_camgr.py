"""
CAMGR runner for direct facts + multi-granularity retrieval + context-first generation.

Default method:
- Stage 1: direct one-step self-fact mining.
- Stage 2: multi-granularity retrieval with cross-granularity fusion.
- Stage 3: context-first answer generation.

The runner also keeps ablation switches for default three-step fact mining,
uniform fusion, and optional NLI-based conflict-aware fusion.
"""

import argparse
import asyncio
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "datas"
RESULTS_DIR = PROJECT_ROOT / "results_paper_main"
DEFAULT_RESULTS_DIR = RESULTS_DIR / "camgr_direct_cross_cf"

VLLM_BASE_URL = "http://localhost:8002/v1"
MODEL_NAME = "Qwen2.5-7B-Instruct"
DEFAULT_SIMILARITY_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_NLI_MODEL_ID = "cross-encoder/nli-deberta-v3-large"

# Local-first search roots make the released repo self-contained when users place
# downloaded models next to the code, while still allowing automatic HF download.
LOCAL_MODEL_ROOTS = [
    PROJECT_ROOT,
    PROJECT_ROOT / "models",
    PROJECT_ROOT.parent / "Faithful-RAG-new",
]

DATASET_SPECS = {
    "FaithEval": {"data_file": "faitheval_data.json"},
    "RealtimeQA": {"data_file": "timeqa_2022_nota.json"},
    "MuSiQue": {"data_file": "musique_negative.json"},
    "SQuAD": {"data_file": "squad_negative.json"},
}

DEFAULT_GRANULARITIES = [
    {"name": "fine", "strategy": "baseline", "chunk_size": 20},
    {"name": "medium", "strategy": "baseline", "chunk_size": 50},
    {"name": "coarse", "strategy": "sliding_window", "chunk_size": 100, "overlap": 20},
]


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def path_exists(path_like: str) -> Optional[str]:
    path = Path(path_like).expanduser()
    if path.exists():
        return str(path.resolve())
    return None


def resolve_model_reference(
    requested: Optional[str],
    local_names: List[str],
    fallback_model_id: str,
) -> str:
    """Resolve a model as local path if available, otherwise as a HF model id.

    Users can pass:
    - "auto" or empty: search common local directories, then use fallback_model_id.
    - an existing local path: use that path.
    - a missing local-ish name/path: search local roots, then fall back to HF.
    - any explicit HF id such as "org/model": use it directly if no local path exists.
    """
    value = (requested or "auto").strip()

    if value.lower() not in {"auto", "default"}:
        direct_path = path_exists(value)
        if direct_path:
            return direct_path

        candidate_names = [value] + local_names
    else:
        candidate_names = local_names

    for root in LOCAL_MODEL_ROOTS:
        for name in candidate_names:
            candidate = root / name
            if candidate.exists():
                return str(candidate.resolve())

    if value.lower() not in {"auto", "default"} and "/" in value:
        return value

    return fallback_model_id


def is_hf_model_id(model_ref: str) -> bool:
    return "/" in model_ref and not Path(model_ref).expanduser().exists()


def short_hash(payload: Dict[str, Any], length: int = 10) -> str:
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.md5(blob.encode("utf-8")).hexdigest()[:length]


def validate_granularities(raw: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("--granularities must be a non-empty JSON array")

    allowed_strategy = {"baseline", "sliding_window"}
    seen_names = set()
    normalized: List[Dict[str, Any]] = []

    for i, g in enumerate(raw):
        if not isinstance(g, dict):
            raise ValueError(f"--granularities[{i}] must be an object")

        name = g.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"--granularities[{i}].name must be a non-empty string")
        if name in seen_names:
            raise ValueError(f"Duplicate granularity name: {name}")
        seen_names.add(name)

        strategy = g.get("strategy", "baseline")
        if strategy not in allowed_strategy:
            raise ValueError(
                f"--granularities[{i}].strategy must be one of {sorted(allowed_strategy)}"
            )

        chunk_size = g.get("chunk_size", 20 if strategy == "baseline" else 100)
        if not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError(f"--granularities[{i}].chunk_size must be a positive integer")

        item = {
            "name": name,
            "strategy": strategy,
            "chunk_size": chunk_size,
        }

        if strategy == "sliding_window":
            overlap = g.get("overlap", 20)
            if not isinstance(overlap, int) or overlap < 0:
                raise ValueError(f"--granularities[{i}].overlap must be a non-negative integer")
            if overlap >= chunk_size:
                raise ValueError(
                    f"--granularities[{i}].overlap must be smaller than chunk_size"
                )
            item["overlap"] = overlap

        normalized.append(item)

    return normalized


def normalize_records(records: List[Dict], id_prefix: str) -> List[Dict]:
    out = []
    for i, item in enumerate(records):
        row = dict(item)
        if row.get("id") is None:
            row["id"] = f"{id_prefix}_{i}"
        row["id"] = str(row["id"])
        out.append(row)
    return out


def maybe_sample_records(records: List[Dict], sample_size: Optional[int]) -> List[Dict]:
    if sample_size is None:
        return records
    if sample_size <= 0:
        raise ValueError("--sample-size must be a positive integer")
    return records[:sample_size]


def load_dataset_records(
    dataset_name: str,
    sample_size: Optional[int],
    data_dir: Path,
) -> List[Dict]:
    spec = DATASET_SPECS[dataset_name]
    data_path = data_dir / spec["data_file"]
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {data_path}. "
            "Use --data-dir to point to a directory containing the CAMGR data files."
        )
    with open(data_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    records = normalize_records(records, dataset_name.lower())
    return maybe_sample_records(records, sample_size)


def load_camgr_pipeline(
    model_name: str,
    similarity_model: str,
    base_url: str,
    api_key: str,
    nli_model: Optional[str] = None,
    nli_device: str = "cuda",
    stage1_max_tokens: int = 1000,
    generation_max_tokens: int = 512,
):
    try:
        from camgr import FaithfulRAG
    except ImportError as exc:
        raise ImportError(
            "Failed to import the local CAMGR package. Install dependencies with "
            "`pip install -r requirements.txt` from the CAMGR directory."
        ) from exc

    rag = FaithfulRAG(
        backend_type="openai",
        model_name=model_name,
        similarity_model=similarity_model,
        nli_model=nli_model,
        nli_device=nli_device,
        base_url=base_url,
        api_key=api_key,
        mining_sampling_params={"max_tokens": stage1_max_tokens, "top_p": 1.0, "temperature": 0.0},
        generation_sampling_params={"max_tokens": generation_max_tokens, "top_p": 1.0, "temperature": 0.0},
    )
    return rag


async def run_dataset(
    dataset_name: str,
    rag,
    granularities: List[Dict],
    retrieval_mode: str,
    fusion_method: str,
    sent_topk: int,
    chunk_topk: int,
    score_mode: str,
    contradiction_bonus: float,
    nli_batch_size: int,
    out_dir: Path,
    overwrite: bool,
    generation_type: str,
    generation_max_tokens: int,
    fact_mining_type: str,
    sample_size: Optional[int],
    data_dir: Path,
) -> Dict:
    from datasets import Dataset

    stage1_config = {
        "fact_mining_type": fact_mining_type,
    }
    stage2_config = {
        "retrieval_mode": retrieval_mode,
        "fusion_method": fusion_method,
        "granularities": granularities,
        "sent_topk": sent_topk,
        "chunk_topk": chunk_topk,
        "score_mode": score_mode,
        "contradiction_bonus": contradiction_bonus,
        "nli_batch_size": nli_batch_size,
    }
    stage3_config = {
        "generation_type": generation_type,
        "generation_max_tokens": generation_max_tokens,
    }

    stage1_tag = f"{fact_mining_type}_{short_hash(stage1_config)}"
    stage2_tag = f"{retrieval_mode}_{fusion_method}_{short_hash(stage2_config)}"
    stage3_tag = f"{generation_type}_mt{generation_max_tokens}_{short_hash(stage3_config)}"

    cell_dir = out_dir / dataset_name
    cell_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{dataset_name}_camgr"

    self_facts_path = cell_dir / f"{prefix}_{stage1_tag}_self_facts.json"
    topk_path = cell_dir / f"{prefix}_{stage1_tag}_{stage2_tag}_topk_chunks.json"
    pred_path = cell_dir / f"{prefix}_{stage1_tag}_{stage2_tag}_{stage3_tag}_predictions.json"
    eval_path = cell_dir / f"{prefix}_{stage1_tag}_{stage2_tag}_{stage3_tag}_evaluation.json"
    detail_path = cell_dir / f"{prefix}_{stage1_tag}_{stage2_tag}_{stage3_tag}_details.json"
    meta_path = cell_dir / f"{prefix}_{stage1_tag}_{stage2_tag}_{stage3_tag}_meta.json"

    print(f"\n{'='*72}")
    print(f"CAMGR | Dataset: {dataset_name}")
    print(f"  Stage1 mining: {fact_mining_type}")
    print(f"  Retrieval: {retrieval_mode} | Fusion: {fusion_method}")
    print(f"  Granularities: {[g['name'] for g in granularities]}")
    print(f"  Generation: {generation_type}")
    print(f"  Stage1 tag: {stage1_tag}")
    print(f"  Stage2 tag: {stage2_tag}")
    print(f"  Stage3 tag: {stage3_tag}")
    print(f"  Output: {cell_dir}")
    print(f"{'='*72}")

    records = load_dataset_records(
        dataset_name,
        sample_size=sample_size,
        data_dir=data_dir,
    )
    dataset = Dataset.from_list(records)
    num_items = len(records)
    print(f"  Loaded {num_items} items")

    stage_reuse = {"stage1": False, "stage2": False, "stage3": False}
    pipeline_t0 = time.time()

    # --- Stage 1: self-facts mining ---
    stage1_t0 = time.time()
    if not overwrite and self_facts_path.exists():
        self_facts = load_json(self_facts_path)
        stage_reuse["stage1"] = True
        print(f"  [reuse self_facts] {self_facts_path}")
    else:
        self_facts = await rag.get_self_facts(
            dataset,
            fact_mining_type=fact_mining_type,
            temperature=0.0,
            top_p=1.0,
        )
        save_json(self_facts_path, self_facts)
        print(f"  [saved self_facts] {self_facts_path}")
    stage1_seconds = time.time() - stage1_t0
    print(f"  [stage1] done in {stage1_seconds:.1f}s")

    # --- Stage 2: CAMGR retrieval ---
    stage2_t0 = time.time()
    if not overwrite and topk_path.exists():
        topk_chunks = load_json(topk_path)
        stage_reuse["stage2"] = True
        print(f"  [reuse topk] {topk_path}")
    else:
        topk_chunks = rag.get_topk_chunks_camgr(
            dataset=dataset,
            self_facts=self_facts,
            granularities=granularities,
            sent_topk=sent_topk,
            chunk_topk=chunk_topk,
            retrieval_mode=retrieval_mode,
            score_mode=score_mode,
            contradiction_bonus=contradiction_bonus,
            nli_batch_size=nli_batch_size,
            fusion_method=fusion_method,
        )
        save_json(topk_path, topk_chunks)
        print(f"  [saved topk] {topk_path}")
    stage2_seconds = time.time() - stage2_t0
    print(f"  [stage2] done in {stage2_seconds:.1f}s")

    # --- Stage 3: context-first generation ---
    stage3_t0 = time.time()
    if not overwrite and pred_path.exists():
        predictions = load_json(pred_path)
        stage_reuse["stage3"] = True
        print(f"  [reuse pred] {pred_path}")
    else:
        predictions = await rag.get_predictions(
            dataset,
            topk_chunks,
            generation_type=generation_type,
            max_tokens=generation_max_tokens,
        )
        save_json(pred_path, predictions)
        print(f"  [saved pred] {pred_path}")
    stage3_seconds = time.time() - stage3_t0
    print(f"  [stage3] done in {stage3_seconds:.1f}s")

    # --- Evaluate ---
    cot_format = generation_type in ("normal_cot", "scheduled_cot")
    evaluation = rag.evaluate(
        dataset, predictions, cot_format=cot_format, detailed_output=True
    )
    result = {
        "num_items": evaluation["num_items"],
        "exact_match": evaluation["exact_match"],
        "acc": evaluation["acc"],
        "f1": evaluation["f1"],
    }

    save_json(eval_path, result)
    save_json(detail_path, evaluation.get("details", []))

    pipeline_seconds = time.time() - pipeline_t0
    runtime_metrics = {
        "stage1_total_seconds": stage1_seconds,
        "stage1_avg_seconds_per_sample": stage1_seconds / num_items if num_items else 0.0,
        "stage2_total_seconds": stage2_seconds,
        "stage2_avg_seconds_per_sample": stage2_seconds / num_items if num_items else 0.0,
        "stage3_total_seconds": stage3_seconds,
        "stage3_avg_seconds_per_sample": stage3_seconds / num_items if num_items else 0.0,
        "pipeline_total_seconds": pipeline_seconds,
        "pipeline_avg_seconds_per_sample": pipeline_seconds / num_items if num_items else 0.0,
    }

    save_json(
        meta_path,
        {
            "method": "CAMGR",
            "dataset": dataset_name,
            "stage1_tag": stage1_tag,
            "stage2_tag": stage2_tag,
            "stage3_tag": stage3_tag,
            "stage1_config": stage1_config,
            "stage2_config": stage2_config,
            "stage3_config": stage3_config,
            "runtime": runtime_metrics,
            "stage_reuse": stage_reuse,
            "self_facts_path": str(self_facts_path),
            "topk_path": str(topk_path),
            "pred_path": str(pred_path),
            "eval_path": str(eval_path),
            "detail_path": str(detail_path),
        },
    )

    print(
        f"  [result] EM={result['exact_match']:.2f} | "
        f"ACC={result['acc']:.2f} | F1={result['f1']:.2f}"
    )
    print(
        f"  [runtime] stage1={stage1_seconds:.1f}s | stage2={stage2_seconds:.1f}s | "
        f"stage3={stage3_seconds:.1f}s | pipeline={pipeline_seconds:.1f}s"
    )

    return {
        "result": {**result, **runtime_metrics},
        "stage1_tag": stage1_tag,
        "stage2_tag": stage2_tag,
        "stage3_tag": stage3_tag,
        "paths": {
            "self_facts": str(self_facts_path),
            "topk": str(topk_path),
            "predictions": str(pred_path),
            "evaluation": str(eval_path),
            "details": str(detail_path),
            "meta": str(meta_path),
        },
    }


async def main():
    parser = argparse.ArgumentParser(
        description=(
            "CAMGR: streamlined Stage1 fact mining, multi-granularity retrieval, "
            "and context-first generation."
        )
    )
    parser.add_argument(
        "--dataset", type=str, default="FaithEval",
        help="Comma-separated: FaithEval,RealtimeQA,MuSiQue,SQuAD",
    )
    parser.add_argument(
        "--fact-mining-type", type=str, default="direct",
        choices=["direct", "default"],
        help="Stage1 mining mode. direct = one-step question -> self_facts",
    )
    parser.add_argument(
        "--retrieval-mode", type=str, default="cosine",
        choices=["cosine", "nli"],
    )
    parser.add_argument(
        "--fusion-method", type=str, default="cross_granularity",
        choices=["conflict_aware", "cross_granularity", "uniform"],
        help=(
            "Stage2 fusion strategy. cross_granularity is the default CAMGR "
            "setting; conflict_aware enables the optional NLI-based plugin."
        ),
    )
    parser.add_argument(
        "--generation-type", type=str, default="normal_cot",
        choices=["normal_cot", "scheduled_cot", "wo_cot"],
    )
    parser.add_argument(
        "--granularities", type=str, default=None,
        help="JSON array of granularity configs. Default: fine(20w)+medium(50w)+coarse(100w_sw)",
    )
    parser.add_argument("--sent-topk", type=int, default=5)
    parser.add_argument("--chunk-topk", type=int, default=5)
    parser.add_argument("--base-url", type=str, default=VLLM_BASE_URL)
    parser.add_argument("--api-key", type=str, default="EMPTY")
    parser.add_argument("--model-name", type=str, default=MODEL_NAME)
    parser.add_argument(
        "--similarity-model",
        type=str,
        default="auto",
        help=(
            "SentenceTransformer path or HF id. Use 'auto' to prefer local "
            "all-MiniLM-L6-v2, then download "
            f"{DEFAULT_SIMILARITY_MODEL_ID} if needed."
        ),
    )
    parser.add_argument(
        "--nli-model",
        type=str,
        default="auto",
        help=(
            "CrossEncoder NLI path or HF id. Used only by --retrieval-mode nli "
            "or --fusion-method conflict_aware. Use 'auto' to prefer local "
            f"nli-deberta-v3-large, then download {DEFAULT_NLI_MODEL_ID} if needed."
        ),
    )
    parser.add_argument("--nli-device", type=str, default="cuda")
    parser.add_argument(
        "--score-mode", type=str, default="entail_plus_contra",
        choices=["entail_only", "entail_plus_contra"],
    )
    parser.add_argument("--contradiction-bonus", type=float, default=1.5)
    parser.add_argument("--nli-batch-size", type=int, default=64)
    parser.add_argument(
        "--stage1-max-tokens", type=int, default=1000,
        help="Max tokens for Stage1 self-fact mining.",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=512,
        help="Max tokens for Stage3 generation.",
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory containing faitheval_data.json, timeqa_2022_nota.json, etc.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--sample-size", type=int, default=None,
        help="Optional per-dataset sample size for quick smoke/perf checks.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate arguments, data files, and model references without loading models or calling the LLM.",
    )
    args = parser.parse_args()

    args.data_dir = args.data_dir.expanduser().resolve()
    args.results_dir = args.results_dir.expanduser().resolve()

    raw_granularities = json.loads(args.granularities) if args.granularities else DEFAULT_GRANULARITIES
    granularities = validate_granularities(raw_granularities)
    print(f"Granularities: {json.dumps(granularities, indent=2)}")

    datasets = [x.strip() for x in args.dataset.split(",") if x.strip()]
    valid = set(DATASET_SPECS.keys())
    unknown = [x for x in datasets if x not in valid]
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}. Valid: {sorted(valid)}")
    for dataset_name in datasets:
        data_file = args.data_dir / DATASET_SPECS[dataset_name]["data_file"]
        if not data_file.exists():
            raise FileNotFoundError(
                f"Dataset file not found for {dataset_name}: {data_file}. "
                "Use --data-dir to point to the released CAMGR data directory."
            )

    need_nli = (
        args.retrieval_mode == "nli"
        or args.fusion_method == "conflict_aware"
    )
    similarity_model_ref = resolve_model_reference(
        args.similarity_model,
        local_names=["all-MiniLM-L6-v2"],
        fallback_model_id=DEFAULT_SIMILARITY_MODEL_ID,
    )
    nli_model_ref = (
        resolve_model_reference(
            args.nli_model,
            local_names=["nli-deberta-v3-large"],
            fallback_model_id=DEFAULT_NLI_MODEL_ID,
        )
        if need_nli else None
    )

    if args.fusion_method == "conflict_aware" and not nli_model_ref:
        parser.error("--fusion-method conflict_aware requires an NLI model (--nli-model)")

    print("Loading CAMGR pipeline...")
    print(f"  Model: {args.model_name}")
    print(f"  Base URL: {args.base_url}")
    print(f"  Data dir: {args.data_dir}")
    print(f"  Similarity: {similarity_model_ref}")
    if is_hf_model_id(similarity_model_ref):
        print("    (HF model id; sentence-transformers will download/cache it if absent)")
    print(f"  Stage1 fact mining: {args.fact_mining_type}")
    if need_nli:
        print(f"  NLI model: {nli_model_ref} (device: {args.nli_device})")
        if nli_model_ref and is_hf_model_id(nli_model_ref):
            print("    (HF model id; transformers will download/cache it if absent)")
    if args.dry_run:
        print("Dry run passed. No models were loaded and no LLM calls were made.")
        return

    rag = load_camgr_pipeline(
        model_name=args.model_name,
        similarity_model=similarity_model_ref,
        base_url=args.base_url,
        api_key=args.api_key,
        nli_model=nli_model_ref,
        nli_device=args.nli_device,
        stage1_max_tokens=args.stage1_max_tokens,
        generation_max_tokens=args.max_tokens,
    )
    print("Pipeline ready.")

    all_results = {}
    for dataset_name in datasets:
        print(f"\n{'#'*72}")
        print(f"# Dataset: {dataset_name}")
        print(f"{'#'*72}")

        result = await run_dataset(
            dataset_name=dataset_name,
            rag=rag,
            granularities=granularities,
            retrieval_mode=args.retrieval_mode,
            fusion_method=args.fusion_method,
            sent_topk=args.sent_topk,
            chunk_topk=args.chunk_topk,
            score_mode=args.score_mode,
            contradiction_bonus=args.contradiction_bonus,
            nli_batch_size=args.nli_batch_size,
            out_dir=args.results_dir,
            overwrite=args.overwrite,
            generation_type=args.generation_type,
            generation_max_tokens=args.max_tokens,
            fact_mining_type=args.fact_mining_type,
            sample_size=args.sample_size,
            data_dir=args.data_dir,
        )
        cell_key = f"{dataset_name}/{result['stage1_tag']}/{result['stage2_tag']}/{result['stage3_tag']}"
        all_results[cell_key] = result["result"]

    print(f"\n\n{'='*72}")
    print("CAMGR SUMMARY")
    print(f"{'='*72}")
    print(f"{'Cell':<68} {'ACC':>8} {'Stage1(s)':>10} {'Pipe(s)':>10}")
    print("-" * 102)

    for cell_key, result in all_results.items():
        print(
            f"  {cell_key:<66} {result['acc']:>8.2f} "
            f"{result['stage1_total_seconds']:>10.1f} {result['pipeline_total_seconds']:>10.1f}"
        )

    summary_path = args.results_dir / "camgr_summary.json"
    save_json(summary_path, {
        "method": "CAMGR",
        "config": {
            "default_method": (
                "direct self-fact mining + multi-granularity cross fusion + "
                "context-first prompting"
            ),
            "fact_mining_type": args.fact_mining_type,
            "granularities": granularities,
            "retrieval_mode": args.retrieval_mode,
            "fusion_method": args.fusion_method,
            "generation_type": args.generation_type,
            "context_first_prompting": True,
            "sent_topk": args.sent_topk,
            "chunk_topk": args.chunk_topk,
            "score_mode": args.score_mode,
            "contradiction_bonus": args.contradiction_bonus,
            "nli_model": nli_model_ref if need_nli else None,
            "similarity_model": similarity_model_ref,
            "stage1_max_tokens": args.stage1_max_tokens,
            "generation_max_tokens": args.max_tokens,
            "sample_size": args.sample_size,
            "data_dir": str(args.data_dir),
            "base_url": args.base_url,
            "model_name": args.model_name,
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "results": all_results,
    })
    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    asyncio.run(main())
