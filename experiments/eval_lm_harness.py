import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from utils.data_utils import ACCURACY_TASKS, PPL_TASKS, canonical_dataset_name
from utils.model_utils import get_model_from_huggingface, get_model_from_local

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


PPL_EVAL_TASKS = {
    "wikitext2": "wikitext",
    "ptb": "ptb_local",
    "c4": "c4_local",
}

ACCURACY_EVAL_TASKS = {
    "openbookqa": "openbookqa",
    "arc_easy": "arc_easy",
    "arc_challenge": "arc_challenge",
    "winogrande": "winogrande",
    "hellaswag": "hellaswag",
    "piqa": "piqa_parquet",
    "mathqa": "mathqa_parquet",
}

HARNESS_TO_DATASET = {
    task: dataset for dataset, task in (PPL_EVAL_TASKS | ACCURACY_EVAL_TASKS).items()
}
HARNESS_TO_DATASET.update({"wikitext2": "wikitext2", "ptb": "ptb", "c4": "c4"})

PRIMARY_METRICS = {
    "wikitext2": "ppl",
    "ptb": "ppl",
    "c4": "ppl",
    "wikitext": "word_perplexity",
    "ptb_local": "word_perplexity",
    "c4_local": "word_perplexity",
    "openbookqa": "acc_norm",
    "arc_easy": "acc_norm",
    "arc_challenge": "acc_norm",
    "winogrande": "acc",
    "hellaswag": "acc_norm",
    "piqa_parquet": "acc_norm",
    "mathqa_parquet": "acc_norm",
}


def parse_tasks(task_arg, task_group):
    if task_arg:
        parsed = []
        for raw_name in task_arg.split(","):
            raw_name = raw_name.strip()
            if not raw_name:
                continue
            if raw_name in HARNESS_TO_DATASET:
                parsed.append(raw_name)
            else:
                parsed.append((PPL_EVAL_TASKS | ACCURACY_EVAL_TASKS)[canonical_dataset_name(raw_name)])
        return parsed
    if task_group == "ppl":
        return PPL_TASKS
    if task_group == "accuracy":
        return ACCURACY_TASKS
    if task_group == "all":
        return PPL_TASKS + ACCURACY_TASKS
    raise ValueError(f"Unknown task group: {task_group}")


def cast_model(model, dtype):
    if dtype == "float16":
        return model.half()
    if dtype == "bfloat16":
        return model.to(torch.bfloat16)
    if dtype == "float32":
        return model.float()
    if dtype == "auto":
        return model
    raise ValueError(f"Unknown dtype: {dtype}")


def load_model_and_tokenizer(args):
    if args.model_path == "original":
        model, tokenizer = get_model_from_huggingface(args.model)
    else:
        model, tokenizer = get_model_from_local(args.model_path)
    model.seqlen = args.model_seq_len
    model = cast_model(model.eval(), args.dtype)
    model = model.to(args.device)
    return model, tokenizer


def build_lm(model, tokenizer, args):
    from lm_eval.models.huggingface import HFLM

    class SVDHFLM(HFLM):
        def _model_call(self, inps, attn_mask=None, labels=None):
            with torch.no_grad():
                if attn_mask is not None:
                    return self.model(input_ids=inps, attention_mask=attn_mask).logits
                return self.model(inps).logits

    return SVDHFLM(
        pretrained=model,
        tokenizer=tokenizer,
        backend="causal",
        batch_size=args.batch_size,
        max_batch_size=args.max_batch_size,
        max_length=args.model_seq_len,
        device=args.device,
        add_bos_token=args.add_bos_token,
        logits_cache=not args.disable_logits_cache,
    )


def summarize_results(results):
    rows = []
    for harness_task, metrics in results.get("results", {}).items():
        dataset = HARNESS_TO_DATASET.get(harness_task, harness_task)
        primary_metric = PRIMARY_METRICS.get(harness_task)
        for metric_name, value in metrics.items():
            if metric_name.endswith("_stderr") or metric_name.endswith("_stderr,none"):
                continue
            clean_metric = metric_name.split(",", 1)[0]
            if not isinstance(value, (int, float)):
                continue
            rows.append(
                {
                    "dataset": dataset,
                    "harness_task": harness_task,
                    "metric": clean_metric,
                    "value": float(value),
                    "is_primary": clean_metric == primary_metric,
                }
            )
    return rows


def write_summary_csv(rows, output_csv, calibration_dataset, model_path):
    import csv

    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "calibration_dataset",
        "model_path",
        "dataset",
        "harness_task",
        "metric",
        "value",
        "is_primary",
    ]
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "calibration_dataset": calibration_dataset,
                    "model_path": model_path,
                    **row,
                }
            )


def json_default(obj):
    if isinstance(obj, Path):
        return str(obj)
    try:
        import numpy as np

        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:
        pass
    if isinstance(obj, torch.dtype):
        return str(obj)
    if isinstance(obj, torch.device):
        return str(obj)
    return str(obj)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help='Compressed checkpoint path, or "original".')
    parser.add_argument("--model", type=str, default="jeffwan/llama-7b-hf", help="HF model id for original evaluation.")
    parser.add_argument("--calibration_dataset", type=str, default=None, help="Dataset used to produce this checkpoint.")
    parser.add_argument("--tasks", type=str, default=None, help="Comma-separated dataset aliases or lm-eval task names.")
    parser.add_argument("--task_group", type=str, choices=["ppl", "accuracy", "all"], default="all")
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--output_csv", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dtype", type=str, choices=["auto", "float16", "bfloat16", "float32"], default="float32")
    parser.add_argument("--batch_size", type=str, default="1")
    parser.add_argument("--max_batch_size", type=int, default=64)
    parser.add_argument("--model_seq_len", type=int, default=2048)
    parser.add_argument("--limit", type=float, default=None, help="lm-eval limit for smoke tests. Omit for full evaluation.")
    parser.add_argument("--bootstrap_iters", type=int, default=0)
    parser.add_argument("--use_cache", type=str, default=None, help="lm-eval sqlite response cache prefix.")
    parser.add_argument("--cache_requests", action="store_true")
    parser.add_argument("--add_bos_token", action="store_true")
    parser.add_argument("--disable_logits_cache", action="store_true")
    parser.add_argument("--include_path", type=str, default=str(ROOT / "lm_eval_tasks"), help="Extra lm-evaluation-harness task directory.")
    args = parser.parse_args()

    requested_tasks = parse_tasks(args.tasks, args.task_group)
    harness_tasks = [
        task if task in HARNESS_TO_DATASET else (PPL_EVAL_TASKS | ACCURACY_EVAL_TASKS)[canonical_dataset_name(task)]
        for task in requested_tasks
    ]

    model, tokenizer = load_model_and_tokenizer(args)
    lm = build_lm(model, tokenizer, args)

    import lm_eval
    from lm_eval.tasks import TaskManager

    include_path = args.include_path if args.include_path and os.path.exists(args.include_path) else None

    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=harness_tasks,
        num_fewshot=0,
        batch_size=args.batch_size,
        device=args.device,
        limit=args.limit,
        bootstrap_iters=args.bootstrap_iters,
        log_samples=False,
        use_cache=args.use_cache,
        cache_requests=args.cache_requests,
        task_manager=TaskManager(include_path=include_path),
    )

    payload = {
        "model_path": args.model_path,
        "model": args.model,
        "calibration_dataset": args.calibration_dataset,
        "tasks": harness_tasks,
        "primary_metrics": PRIMARY_METRICS,
        "results": results.get("results", {}),
        "versions": results.get("versions", {}),
        "config": results.get("config", {}),
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=json_default)

    rows = summarize_results(payload)
    if args.output_csv:
        write_summary_csv(
            rows,
            args.output_csv,
            calibration_dataset=args.calibration_dataset,
            model_path=args.model_path,
        )


if __name__ == "__main__":
    main()
