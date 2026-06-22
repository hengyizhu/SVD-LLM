import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

EVAL_PROTOCOL = "plain_svd_rank_selection_v1"
ACCURACY_TASKS = [
    "openbookqa",
    "arc_easy",
    "arc_challenge",
    "winogrande",
    "hellaswag",
    "piqa",
    "mathqa",
]
DEFAULT_DATASETS = ["wikitext2", "ptb", "c4"] + ACCURACY_TASKS
DATASET_ALIASES = {
    "wiki": "wikitext2",
    "wikitext": "wikitext2",
    "wikitext2": "wikitext2",
    "ptb": "ptb",
    "paloma_ptb": "ptb",
    "c4": "c4",
    "openb": "openbookqa",
    "openbook": "openbookqa",
    "openbookqa": "openbookqa",
    "arc_e": "arc_easy",
    "arc_easy": "arc_easy",
    "arc-c": "arc_challenge",
    "arc_c": "arc_challenge",
    "arc_challenge": "arc_challenge",
    "winog": "winogrande",
    "winogrande": "winogrande",
    "hellas": "hellaswag",
    "hellaswag": "hellaswag",
    "piqa": "piqa",
    "mathqa": "mathqa",
    "math_qa": "mathqa",
}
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
    "openbookqa": "acc_norm",
    "arc_easy": "acc_norm",
    "arc_challenge": "acc_norm",
    "winogrande": "acc",
    "hellaswag": "acc_norm",
    "piqa_parquet": "acc_norm",
    "mathqa_parquet": "acc_norm",
}


def canonical_dataset_name(name):
    key = name.lower().replace("-", "_")
    if key not in DATASET_ALIASES:
        raise NotImplementedError(f"Unknown dataset: {name}")
    return DATASET_ALIASES[key]


def model_slug(model_name):
    return model_name.replace("/", "_").replace("-", "_")


def parse_csv_arg(value, default):
    if value is None:
        return default
    return [canonical_dataset_name(x.strip()) for x in value.split(",") if x.strip()]


def run_command(cmd, dry_run=False):
    print(" ".join(str(x) for x in cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def primary_metric_present(metrics, metric):
    if not metrics:
        return False
    for key, value in metrics.items():
        if key.split(",", 1)[0] == metric and isinstance(value, (int, float)):
            return True
    return False


def valid_combined_result(path, expected_datasets):
    path = Path(path)
    if not path.exists():
        return False
    try:
        with open(path) as f:
            payload = json.load(f)
    except Exception:
        return False
    if payload.get("eval_protocol") != EVAL_PROTOCOL:
        return False
    results = payload.get("results", {})
    for dataset in expected_datasets:
        if dataset in PPL_EVAL_TASKS:
            task = dataset
        else:
            task = ACCURACY_EVAL_TASKS[dataset]
        metric = PRIMARY_METRICS.get(task, "ppl")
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


def combine_eval_outputs(args, label, model_path, result_json, result_csv, ppl_json, ppl_csv, accuracy_json, accuracy_csv, ppl_datasets, accuracy_datasets):
    payload = {
        "eval_protocol": EVAL_PROTOCOL,
        "label": label,
        "model_path": str(model_path),
        "model": args.model,
        "primary_metrics": {},
        "results": {},
        "versions": {},
        "config": {
            "compression_ratio": args.compression_ratio,
            "keep_ratio": 1.0 - args.compression_ratio,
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
        fieldnames = ["label", "model_path", "dataset", "harness_task", "metric", "value", "is_primary"]
        with open(result_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in csv_rows:
                writer.writerow(
                    {
                        "label": label,
                        "model_path": model_path,
                        "dataset": row["dataset"],
                        "harness_task": row["harness_task"],
                        "metric": row["metric"],
                        "value": row["value"],
                        "is_primary": row["is_primary"],
                    }
                )


def eval_checkpoint(args, label, ckpt, eval_datasets, force=False):
    result_json = Path(args.output_dir) / "results" / f"eval_{label}.json"
    result_csv = Path(args.output_dir) / "results" / f"eval_{label}.csv"
    if not force and valid_combined_result(result_json, eval_datasets):
        print(f"Skipping valid evaluation for {label}: {result_json}")
        return result_json, result_csv

    ppl_datasets = [dataset for dataset in eval_datasets if dataset in PPL_EVAL_TASKS]
    accuracy_datasets = [dataset for dataset in eval_datasets if dataset in ACCURACY_EVAL_TASKS]
    tmp_dir = Path(args.output_dir) / "results" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ppl_json = tmp_dir / f"{label}_ppl.json"
    ppl_csv = tmp_dir / f"{label}_ppl.csv"
    accuracy_json = tmp_dir / f"{label}_accuracy.json"
    accuracy_csv = tmp_dir / f"{label}_accuracy.csv"

    if ppl_datasets:
        ppl_cmd = [
            sys.executable,
            str(ROOT / "experiments" / "eval_ppl_original.py"),
            "--model_path",
            str(ckpt),
            "--model",
            args.model,
            "--calibration_dataset",
            label,
            "--datasets",
            ",".join(ppl_datasets),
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
        run_command(ppl_cmd, args.dry_run)

    if accuracy_datasets:
        eval_cmd = [
            sys.executable,
            str(ROOT / "experiments" / "eval_lm_harness.py"),
            "--model_path",
            str(ckpt),
            "--model",
            args.model,
            "--calibration_dataset",
            label,
            "--tasks",
            ",".join(accuracy_datasets),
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
        run_command(eval_cmd, args.dry_run)

    if not args.dry_run:
        combine_eval_outputs(
            args,
            label,
            ckpt,
            result_json,
            result_csv,
            ppl_json if ppl_datasets else None,
            ppl_csv if ppl_datasets else None,
            accuracy_json if accuracy_datasets else None,
            accuracy_csv if accuracy_datasets else None,
            ppl_datasets,
            accuracy_datasets,
        )
    return result_json, result_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/jeffwan_llama_7b_hf")
    parser.add_argument("--output_dir", type=str, default="outputs/plain_svd_rank_experiment")
    parser.add_argument("--eval_datasets", type=str, default=None)
    parser.add_argument("--gradient_tasks", type=str, default=None)
    parser.add_argument("--compression_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--model_seq_len", type=int, default=2048)
    parser.add_argument("--gradient_seq_len", type=int, default=512)
    parser.add_argument("--samples_per_task", type=int, default=32)
    parser.add_argument("--target_modules", type=str, default="all")
    parser.add_argument("--compress_device", type=str, default="cuda:0")
    parser.add_argument("--factor_dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--gradient_device", type=str, default="cuda:0")
    parser.add_argument("--gradient_dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--eval_device", type=str, default="cuda:0")
    parser.add_argument("--eval_dtype", choices=["auto", "float16", "bfloat16", "float32"], default="float32")
    parser.add_argument("--eval_batch_size", type=str, default="1")
    parser.add_argument("--ppl_batch_size", type=int, default=1)
    parser.add_argument("--eval_limit", type=float, default=None)
    parser.add_argument("--skip_build", action="store_true")
    parser.add_argument("--skip_gradients", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument(
        "--gradtopk_eval_scope",
        choices=["self", "all"],
        default="self",
        help="Evaluate gradient-selected checkpoints only on their source dataset, or on all eval datasets.",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--delete_checkpoints_after_eval", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (output_dir / "results").mkdir(parents=True, exist_ok=True)

    eval_datasets = parse_csv_arg(args.eval_datasets, DEFAULT_DATASETS)
    gradient_tasks = parse_csv_arg(args.gradient_tasks, eval_datasets)

    full_rank_ckpt = output_dir / "checkpoints" / f"{model_slug(args.model)}_plain_full_rank_svd_seed{args.seed}.pt"
    if not args.skip_build and (args.force or not full_rank_ckpt.exists()):
        run_command(
            [
                sys.executable,
                str(ROOT / "experiments" / "build_plain_full_rank_svd.py"),
                "--model",
                args.model,
                "--seed",
                str(args.seed),
                "--model_seq_len",
                str(args.model_seq_len),
                "--device",
                args.compress_device,
                "--factor_dtype",
                args.factor_dtype,
                "--output_dir",
                str(output_dir),
            ]
            + (["--force"] if args.force else []),
            args.dry_run,
        )
    else:
        print(f"Skipping plain full-rank SVD build: {full_rank_ckpt}")

    gradient_json = output_dir / "gradients" / "plain_rank_gradient_sweep.json"
    if not args.skip_gradients and (args.force or not gradient_json.exists()):
        run_command(
            [
                sys.executable,
                str(ROOT / "experiments" / "run_plain_rank_gradient_sweep.py"),
                "--model_path",
                str(full_rank_ckpt),
                "--tasks",
                ",".join(gradient_tasks),
                "--target_modules",
                args.target_modules,
                "--samples_per_task",
                str(args.samples_per_task),
                "--seed",
                str(args.seed),
                "--model_seq_len",
                str(args.gradient_seq_len),
                "--compression_ratio",
                str(args.compression_ratio),
                "--device",
                args.gradient_device,
                "--model_dtype",
                args.gradient_dtype,
                "--output_dir",
                str(output_dir / "gradients"),
            ],
            args.dry_run,
        )
    else:
        print(f"Skipping rank-gradient sweep: {gradient_json}")

    static_ckpt = output_dir / "checkpoints" / f"{model_slug(args.model)}_plain_svd_static_keep{1 - args.compression_ratio}_seed{args.seed}.pt"
    if args.force or not static_ckpt.exists():
        run_command(
            [
                sys.executable,
                str(ROOT / "experiments" / "apply_plain_rank_selection.py"),
                "--model_path",
                str(full_rank_ckpt),
                "--selection",
                "static",
                "--target_modules",
                args.target_modules,
                "--compression_ratio",
                str(args.compression_ratio),
                "--seed",
                str(args.seed),
                "--output_dir",
                str(output_dir),
            ]
            + (["--force"] if args.force else []),
            args.dry_run,
        )

    manifest_rows = []
    if not args.skip_eval:
        result_json, result_csv = eval_checkpoint(args, "plain_static", static_ckpt, eval_datasets, force=args.force)
        manifest_rows.append({"label": "plain_static", "checkpoint_path": static_ckpt, "result_json": result_json, "result_csv": result_csv})

    for task in gradient_tasks:
        grad_ckpt = output_dir / "checkpoints" / (
            f"{model_slug(args.model)}_plain_svd_gradtopk-{task}_keep{1 - args.compression_ratio}_seed{args.seed}.pt"
        )
        if args.force or not grad_ckpt.exists():
            run_command(
                [
                    sys.executable,
                    str(ROOT / "experiments" / "apply_plain_rank_selection.py"),
                    "--model_path",
                    str(full_rank_ckpt),
                    "--selection",
                    "gradient",
                    "--gradient_json",
                    str(gradient_json),
                    "--gradient_task",
                    task,
                    "--target_modules",
                    args.target_modules,
                    "--compression_ratio",
                    str(args.compression_ratio),
                    "--seed",
                    str(args.seed),
                    "--output_dir",
                    str(output_dir),
                ]
                + (["--force"] if args.force else []),
                args.dry_run,
            )
        if not args.skip_eval:
            task_eval_datasets = eval_datasets if args.gradtopk_eval_scope == "all" else [task]
            result_json, result_csv = eval_checkpoint(
                args,
                f"plain_gradtopk_{task}",
                grad_ckpt,
                task_eval_datasets,
                force=args.force,
            )
            manifest_rows.append({"label": f"plain_gradtopk_{task}", "checkpoint_path": grad_ckpt, "result_json": result_json, "result_csv": result_csv})
        if args.delete_checkpoints_after_eval and not args.dry_run and grad_ckpt.exists():
            grad_ckpt.unlink()

    if args.delete_checkpoints_after_eval and not args.dry_run and static_ckpt.exists():
        static_ckpt.unlink()

    if not args.dry_run:
        manifest = output_dir / "manifest.csv"
        with open(manifest, "w", newline="") as f:
            fieldnames = ["label", "checkpoint_path", "result_json", "result_csv"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(manifest_rows)
        with open(output_dir / "run_config.json", "w") as f:
            json.dump(vars(args) | {"eval_datasets": eval_datasets, "gradient_tasks": gradient_tasks}, f, indent=2, sort_keys=True)
        print(f"Wrote manifest: {manifest}")


if __name__ == "__main__":
    main()
