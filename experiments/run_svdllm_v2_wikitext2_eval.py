import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


PPL_DATASETS = ["wikitext2", "ptb", "c4"]
ACCURACY_DATASETS = [
    "openbookqa",
    "arc_easy",
    "arc_challenge",
    "winogrande",
    "hellaswag",
    "piqa",
    "mathqa",
]


def model_slug(model_name):
    return model_name.replace("/", "_").replace("-", "_")


def checkpoint_path(args):
    return (
        Path(args.output_dir)
        / "checkpoints"
        / (
            f"{model_slug(args.model)}_svdllm_v2_keep{1 - args.compression_ratio}"
            f"_calib-wikitext2_n{args.calibration_nsamples}_seed{args.seed}.pt"
        )
    )


def run_command(cmd, dry_run=False):
    print(" ".join(str(x) for x in cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def extend_csv_rows(rows, csv_path):
    if not csv_path or not Path(csv_path).exists():
        return
    with open(csv_path, newline="") as f:
        rows.extend(csv.DictReader(f))


def combine_outputs(args, ckpt, ppl_json, ppl_csv, acc_json, acc_csv):
    result_json = Path(args.output_dir) / "results" / "eval_svdllm_v2_wikitext2.json"
    result_csv = Path(args.output_dir) / "results" / "eval_svdllm_v2_wikitext2.csv"
    payload = {
        "eval_protocol": "svdllm_v2_wikitext2_eval_v1",
        "model": args.model,
        "model_path": str(ckpt),
        "calibration_dataset": "wikitext2",
        "results": {},
        "versions": {},
        "config": {
            "compression_ratio": args.compression_ratio,
            "keep_ratio": 1.0 - args.compression_ratio,
            "model_seq_len": args.model_seq_len,
            "calibration_nsamples": args.calibration_nsamples,
            "seed": args.seed,
            "eval_dtype": args.eval_dtype,
        },
    }
    rows = []
    if Path(ppl_json).exists():
        with open(ppl_json) as f:
            ppl_payload = json.load(f)
        payload["results"].update(ppl_payload.get("results", {}))
        extend_csv_rows(rows, ppl_csv)
    if Path(acc_json).exists():
        with open(acc_json) as f:
            acc_payload = json.load(f)
        payload["results"].update(acc_payload.get("results", {}))
        payload["versions"].update(acc_payload.get("versions", {}))
        extend_csv_rows(rows, acc_csv)

    result_json.parent.mkdir(parents=True, exist_ok=True)
    with open(result_json, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    with open(result_csv, "w", newline="") as f:
        fieldnames = [
            "calibration_dataset",
            "model_path",
            "dataset",
            "harness_task",
            "metric",
            "value",
            "is_primary",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote V2 combined eval JSON: {result_json}")
    print(f"Wrote V2 combined eval CSV: {result_csv}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/jeffwan_llama_7b_hf")
    parser.add_argument("--output_dir", type=str, default="outputs/svdllm_v2_wikitext2")
    parser.add_argument("--compression_ratio", type=float, default=0.2)
    parser.add_argument("--calibration_nsamples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--model_seq_len", type=int, default=2048)
    parser.add_argument("--build_device", type=str, default="cuda:0")
    parser.add_argument("--eval_device", type=str, default="cuda:0")
    parser.add_argument("--factor_dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--checkpoint_dtype", choices=["auto", "float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--eval_dtype", choices=["auto", "float16", "bfloat16", "float32"], default="float32")
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--relative_eps", type=float, default=1e-7)
    parser.add_argument("--diagnostic_modules", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=str, default="1")
    parser.add_argument("--ppl_batch_size", type=int, default=1)
    parser.add_argument("--eval_limit", type=float, default=None)
    parser.add_argument("--skip_build", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (output_dir / "results" / "tmp").mkdir(parents=True, exist_ok=True)
    ckpt = checkpoint_path(args)

    if not args.skip_build and (args.force or not ckpt.exists()):
        cmd = [
            sys.executable,
            str(ROOT / "experiments" / "build_svdllm_v2.py"),
            "--model",
            args.model,
            "--calibration_dataset",
            "wikitext2",
            "--calibration_nsamples",
            str(args.calibration_nsamples),
            "--compression_ratio",
            str(args.compression_ratio),
            "--seed",
            str(args.seed),
            "--model_seq_len",
            str(args.model_seq_len),
            "--device",
            args.build_device,
            "--factor_dtype",
            args.factor_dtype,
            "--checkpoint_dtype",
            args.checkpoint_dtype,
            "--eps",
            str(args.eps),
            "--relative_eps",
            str(args.relative_eps),
            "--diagnostic_modules",
            str(args.diagnostic_modules),
            "--output_dir",
            str(output_dir),
        ]
        if args.force:
            cmd.append("--force")
        run_command(cmd, args.dry_run)
    else:
        print(f"Skipping V2 build: {ckpt}")

    if args.skip_eval:
        return

    tmp_dir = output_dir / "results" / "tmp"
    ppl_json = tmp_dir / "svdllm_v2_wikitext2_ppl.json"
    ppl_csv = tmp_dir / "svdllm_v2_wikitext2_ppl.csv"
    acc_json = tmp_dir / "svdllm_v2_wikitext2_accuracy.json"
    acc_csv = tmp_dir / "svdllm_v2_wikitext2_accuracy.csv"

    ppl_cmd = [
        sys.executable,
        str(ROOT / "experiments" / "eval_ppl_original.py"),
        "--model_path",
        str(ckpt),
        "--model",
        args.model,
        "--calibration_dataset",
        "wikitext2_v2",
        "--datasets",
        ",".join(PPL_DATASETS),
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

    acc_cmd = [
        sys.executable,
        str(ROOT / "experiments" / "eval_lm_harness.py"),
        "--model_path",
        str(ckpt),
        "--model",
        args.model,
        "--calibration_dataset",
        "wikitext2_v2",
        "--tasks",
        ",".join(ACCURACY_DATASETS),
        "--output_json",
        str(acc_json),
        "--output_csv",
        str(acc_csv),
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
        acc_cmd.extend(["--limit", str(args.eval_limit)])
    run_command(acc_cmd, args.dry_run)

    if not args.dry_run:
        combine_outputs(args, ckpt, ppl_json, ppl_csv, acc_json, acc_csv)


if __name__ == "__main__":
    main()
