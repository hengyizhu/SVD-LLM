import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from utils.data_utils import CALIBRATION_DATASETS, canonical_dataset_name
from eval_lm_harness import (
    ACCURACY_EVAL_TASKS,
    HARNESS_TO_DATASET,
    PPL_EVAL_TASKS,
    PRIMARY_METRICS,
)


DEFAULT_EVAL_DATASETS = list(PPL_EVAL_TASKS.keys()) + list(ACCURACY_EVAL_TASKS.keys())
EVAL_PROTOCOL = "original_ppl_lm_eval_accuracy_v1"


def model_slug(model_name):
    return model_name.replace("/", "_").replace("-", "_")


def checkpoint_path(args, calibration_dataset):
    keep_ratio = 1 - args.ratio
    return (
        Path(args.output_dir)
        / "checkpoints"
        / (
            f"{model_slug(args.model)}_whitening_only_keep{keep_ratio}"
            f"_calib-{calibration_dataset}_n{args.whitening_nsamples}_seed{args.seed}.pt"
        )
    )


def result_paths(args, calibration_dataset):
    stem = f"eval_calib-{calibration_dataset}_n{args.whitening_nsamples}_seed{args.seed}"
    return (
        Path(args.output_dir) / "results" / f"{stem}.json",
        Path(args.output_dir) / "results" / f"{stem}.csv",
    )


def valid_result_json(path):
    if not path.exists():
        return False
    try:
        with open(path) as f:
            payload = json.load(f)
    except Exception:
        return False
    return payload.get("eval_protocol") == EVAL_PROTOCOL and bool(payload.get("results"))


def run_command(cmd, dry_run=False):
    print(" ".join(str(x) for x in cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def parse_csv_arg(value, default):
    if value is None:
        return default
    return [canonical_dataset_name(x.strip()) for x in value.split(",") if x.strip()]


def primary_metric_present(metrics, metric):
    if not metrics:
        return False
    for key, value in metrics.items():
        if key.split(",", 1)[0] == metric and isinstance(value, (int, float)):
            return True
    return False


def result_has_accuracy(path, accuracy_datasets):
    if not accuracy_datasets or not Path(path).exists():
        return False
    try:
        with open(path) as f:
            payload = json.load(f)
    except Exception:
        return False
    results = payload.get("results", {})
    for dataset in accuracy_datasets:
        task = ACCURACY_EVAL_TASKS[dataset]
        metric = PRIMARY_METRICS[task]
        if not primary_metric_present(results.get(task), metric):
            return False
    return True


def extend_csv_rows(csv_rows, csv_path, allowed_datasets):
    if not csv_path or not Path(csv_path).exists():
        return
    allowed_datasets = set(allowed_datasets)
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("dataset") in allowed_datasets:
                csv_rows.append(row)


def combine_eval_outputs(args, calibration_dataset, model_path, result_json, result_csv, ppl_json, ppl_csv, accuracy_json, accuracy_csv, ppl_datasets, accuracy_datasets):
    payload = {
        "eval_protocol": EVAL_PROTOCOL,
        "model_path": str(model_path),
        "model": args.model,
        "calibration_dataset": calibration_dataset,
        "primary_metrics": {},
        "results": {},
        "versions": {},
        "config": {
            "model_seq_len": args.model_seq_len,
            "eval_dtype": args.eval_dtype,
            "eval_batch_size": args.eval_batch_size,
        },
    }
    csv_rows = []

    if ppl_json and Path(ppl_json).exists():
        with open(ppl_json) as f:
            ppl_payload = json.load(f)
        for task, metrics in ppl_payload.get("results", {}).items():
            dataset = HARNESS_TO_DATASET.get(task, task)
            if dataset in ppl_datasets:
                payload["results"][task] = metrics
        payload["primary_metrics"].update(ppl_payload.get("primary_metrics", {}))
    extend_csv_rows(csv_rows, ppl_csv, ppl_datasets)

    if accuracy_json and Path(accuracy_json).exists():
        with open(accuracy_json) as f:
            acc_payload = json.load(f)
        for task, metrics in acc_payload.get("results", {}).items():
            dataset = HARNESS_TO_DATASET.get(task, task)
            if dataset in accuracy_datasets:
                payload["results"][task] = metrics
        payload["primary_metrics"].update(acc_payload.get("primary_metrics", {}))
        payload["versions"].update(acc_payload.get("versions", {}))
    extend_csv_rows(csv_rows, accuracy_csv, accuracy_datasets)

    Path(result_json).parent.mkdir(parents=True, exist_ok=True)
    with open(result_json, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)

    if result_csv:
        fieldnames = [
            "calibration_dataset",
            "model_path",
            "dataset",
            "harness_task",
            "metric",
            "value",
            "is_primary",
        ]
        with open(result_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)


def append_manifest(args, row):
    manifest = Path(args.output_dir) / "manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "calibration_dataset",
        "checkpoint_path",
        "result_json",
        "result_csv",
        "model",
        "ratio",
        "whitening_nsamples",
        "seed",
        "model_seq_len",
    ]
    rows = []
    if manifest.exists():
        with open(manifest, newline="") as f:
            rows = list(csv.DictReader(f))
    rows = [
        existing
        for existing in rows
        if existing.get("calibration_dataset") != row["calibration_dataset"]
    ]
    rows.append(row)
    with open(manifest, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="jeffwan/llama-7b-hf")
    parser.add_argument("--output_dir", type=str, default="outputs/calib_matrix")
    parser.add_argument("--calibration_datasets", type=str, default=None)
    parser.add_argument("--eval_datasets", type=str, default=None)
    parser.add_argument("--ratio", type=float, default=0.2, help="Compression ratio passed to SVDLLM.py.")
    parser.add_argument("--whitening_nsamples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--model_seq_len", type=int, default=2048)
    parser.add_argument("--compress_device", type=str, default="cuda")
    parser.add_argument("--checkpoint_dtype", type=str, choices=["auto", "float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--eval_device", type=str, default="cuda:0")
    parser.add_argument("--eval_dtype", type=str, choices=["auto", "float16", "bfloat16", "float32"], default="float32")
    parser.add_argument("--eval_batch_size", type=str, default="1")
    parser.add_argument("--ppl_batch_size", type=int, default=1, help="Batch size for original token-level PPL evaluation.")
    parser.add_argument("--eval_limit", type=float, default=None, help="Smoke-test limit; omit for full paper runs.")
    parser.add_argument("--skip_compress", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--save_profile", action="store_true")
    parser.add_argument("--delete_checkpoint_after_eval", action="store_true", help="Delete each compressed checkpoint after its lm-eval results are written.")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    calibration_datasets = parse_csv_arg(args.calibration_datasets, CALIBRATION_DATASETS)
    eval_datasets = parse_csv_arg(args.eval_datasets, DEFAULT_EVAL_DATASETS)
    ppl_eval_datasets = [dataset for dataset in eval_datasets if dataset in PPL_EVAL_TASKS]
    accuracy_eval_datasets = [dataset for dataset in eval_datasets if dataset in ACCURACY_EVAL_TASKS]

    Path(args.output_dir, "checkpoints").mkdir(parents=True, exist_ok=True)
    Path(args.output_dir, "results").mkdir(parents=True, exist_ok=True)

    for calibration_dataset in calibration_datasets:
        ckpt = checkpoint_path(args, calibration_dataset)
        result_json, result_csv = result_paths(args, calibration_dataset)
        result_is_valid = valid_result_json(result_json)

        if not args.skip_compress and (args.force or (not ckpt.exists() and not result_is_valid)):
            compress_cmd = [
                sys.executable,
                str(ROOT / "SVDLLM.py"),
                "--model",
                args.model,
                "--step",
                "1",
                "--ratio",
                str(args.ratio),
                "--whitening_nsamples",
                str(args.whitening_nsamples),
                "--dataset",
                calibration_dataset,
                "--seed",
                str(args.seed),
                "--model_seq_len",
                str(args.model_seq_len),
                "--save_path",
                str(Path(args.output_dir) / "checkpoints"),
                "--DEV",
                args.compress_device,
                "--checkpoint_dtype",
                args.checkpoint_dtype,
            ]
            if args.save_profile:
                compress_cmd.append("--save_profile")
            run_command(compress_cmd, dry_run=args.dry_run)
        else:
            print(f"Skipping compression for {calibration_dataset}: {ckpt}")

        if not args.skip_eval and (args.force or not result_is_valid):
            can_reuse_accuracy = (
                not args.force and result_has_accuracy(result_json, accuracy_eval_datasets)
            )
            tmp_dir = Path(args.output_dir) / "results" / "tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            ppl_json = tmp_dir / f"{result_json.stem}_ppl.json"
            ppl_csv = tmp_dir / f"{result_json.stem}_ppl.csv"
            accuracy_json = tmp_dir / f"{result_json.stem}_accuracy.json"
            accuracy_csv = tmp_dir / f"{result_json.stem}_accuracy.csv"

            if ppl_eval_datasets:
                ppl_cmd = [
                    sys.executable,
                    str(ROOT / "experiments" / "eval_ppl_original.py"),
                    "--model_path",
                    str(ckpt),
                    "--model",
                    args.model,
                    "--calibration_dataset",
                    calibration_dataset,
                    "--datasets",
                    ",".join(ppl_eval_datasets),
                    "--output_json",
                    str(ppl_json),
                    "--output_csv",
                    str(ppl_csv),
                    "--device",
                    args.eval_device,
                    "--dtype",
                    args.eval_dtype,
                    "--batch_size",
                    str(args.ppl_batch_size),
                    "--model_seq_len",
                    str(args.model_seq_len),
                ]
                if args.eval_limit is not None:
                    ppl_cmd.extend(["--limit_batches", str(int(args.eval_limit))])
                run_command(ppl_cmd, dry_run=args.dry_run)

            if accuracy_eval_datasets and not can_reuse_accuracy:
                eval_cmd = [
                    sys.executable,
                    str(ROOT / "experiments" / "eval_lm_harness.py"),
                    "--model_path",
                    str(ckpt),
                    "--model",
                    args.model,
                    "--calibration_dataset",
                    calibration_dataset,
                    "--tasks",
                    ",".join(accuracy_eval_datasets),
                    "--output_json",
                    str(accuracy_json),
                    "--output_csv",
                    str(accuracy_csv),
                    "--device",
                    args.eval_device,
                    "--dtype",
                    args.eval_dtype,
                    "--batch_size",
                    args.eval_batch_size,
                    "--model_seq_len",
                    str(args.model_seq_len),
                ]
                if args.eval_limit is not None:
                    eval_cmd.extend(["--limit", str(args.eval_limit)])
                run_command(eval_cmd, dry_run=args.dry_run)
            elif accuracy_eval_datasets:
                print(f"Reusing existing lm-eval accuracy results: {result_json}")
                accuracy_json = result_json
                accuracy_csv = result_csv

            if not args.dry_run:
                combine_eval_outputs(
                    args,
                    calibration_dataset,
                    ckpt,
                    result_json,
                    result_csv,
                    ppl_json if ppl_eval_datasets else None,
                    ppl_csv if ppl_eval_datasets else None,
                    accuracy_json if accuracy_eval_datasets else None,
                    accuracy_csv if accuracy_eval_datasets else None,
                    ppl_eval_datasets,
                    accuracy_eval_datasets,
                )
            if args.delete_checkpoint_after_eval and not args.dry_run and result_json.exists():
                ckpt.unlink(missing_ok=True)
                print(f"Deleted checkpoint after evaluation: {ckpt}")
        else:
            print(f"Skipping evaluation for {calibration_dataset}: {result_json}")

        append_manifest(
            args,
            {
                "calibration_dataset": calibration_dataset,
                "checkpoint_path": ckpt,
                "result_json": result_json,
                "result_csv": result_csv,
                "model": args.model,
                "ratio": args.ratio,
                "whitening_nsamples": args.whitening_nsamples,
                "seed": args.seed,
                "model_seq_len": args.model_seq_len,
            },
        )

    metadata = {
        "model": args.model,
        "ratio": args.ratio,
        "whitening_nsamples": args.whitening_nsamples,
        "seed": args.seed,
        "model_seq_len": args.model_seq_len,
        "checkpoint_dtype": args.checkpoint_dtype,
        "calibration_datasets": calibration_datasets,
        "eval_datasets": eval_datasets,
        "eval_protocol": EVAL_PROTOCOL,
    }
    with open(Path(args.output_dir) / "run_config.json", "w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
