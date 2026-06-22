import argparse
import gc
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from utils.model_utils import get_model_from_huggingface, get_model_from_local


def model_slug(model_name):
    return model_name.replace("/", "_").replace("-", "_")


def default_compressed_path(args):
    keep_ratio = 1 - args.ratio
    return (
        Path(args.output_dir)
        / "checkpoints"
        / (
            f"{model_slug(args.model)}_whitening_only_keep{keep_ratio}"
            f"_calib-{args.calibration_dataset}_n{args.whitening_nsamples}_seed{args.seed}.pt"
        )
    )


def cast_model(model, dtype):
    if dtype == "auto":
        return model
    if dtype == "float32":
        return model.float()
    if dtype == "float16":
        return model.half()
    if dtype == "bfloat16":
        return model.to(torch.bfloat16)
    raise ValueError(f"Unknown dtype: {dtype}")


def build_compressed_checkpoint(args, compressed_path):
    if compressed_path.exists() and not args.force_compress:
        print(f"Using existing compressed checkpoint: {compressed_path}")
        return
    compressed_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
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
        args.calibration_dataset,
        "--seed",
        str(args.seed),
        "--model_seq_len",
        str(args.model_seq_len),
        "--save_path",
        str(compressed_path.parent),
        "--DEV",
        args.compress_device,
        "--checkpoint_dtype",
        args.checkpoint_dtype,
    ]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    if not compressed_path.exists():
        raise FileNotFoundError(f"Expected compressed checkpoint was not created: {compressed_path}")


def load_wikitext2_token_ids(tokenizer):
    testdata = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(testdata["text"])
    return tokenizer(text, return_tensors="pt").input_ids[0]


@torch.no_grad()
def compute_ppl_trace(model, tokenizer, args, label):
    model.seqlen = args.model_seq_len
    model = cast_model(model.eval(), args.eval_dtype)
    model = model.to(args.device)
    token_ids = load_wikitext2_token_ids(tokenizer)
    total_windows = token_ids.numel() // args.model_seq_len
    if args.max_windows is not None:
        total_windows = min(total_windows, args.max_windows)

    rows = []
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
    for start_idx in tqdm(range(0, total_windows, args.batch_size), desc=f"{label} ppl trace"):
        window_ids = []
        indices = []
        for idx in range(start_idx, min(start_idx + args.batch_size, total_windows)):
            start_token = idx * args.model_seq_len
            end_token = start_token + args.model_seq_len
            window_ids.append(token_ids[start_token:end_token])
            indices.append((idx, start_token, end_token))
        batch = torch.stack(window_ids).to(args.device)
        outputs = model(batch, use_cache=False)
        logits = outputs.logits
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = batch[:, 1:].contiguous()
        losses = loss_fct(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
        ).view(batch.shape[0], -1)
        mean_losses = losses.float().mean(dim=1).detach().cpu().tolist()
        for (idx, start_token, end_token), mean_loss in zip(indices, mean_losses):
            ppl = math.exp(mean_loss) if mean_loss < 80 else float("inf")
            rows.append(
                {
                    "window_index": idx,
                    "start_token": start_token,
                    "end_token": end_token,
                    "mean_nll": mean_loss,
                    "ppl": ppl,
                }
            )
    return rows


def release_model(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/jeffwan_llama_7b_hf")
    parser.add_argument("--compressed_model_path", type=str, default=None)
    parser.add_argument("--build_compressed", action="store_true")
    parser.add_argument("--force_compress", action="store_true")
    parser.add_argument("--ratio", type=float, default=0.2)
    parser.add_argument("--calibration_dataset", type=str, default="wikitext2")
    parser.add_argument("--whitening_nsamples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--model_seq_len", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_windows", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default="outputs/wikitext2_ppl_trace")
    parser.add_argument("--output_json", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--compress_device", type=str, default="cuda")
    parser.add_argument("--eval_dtype", choices=["auto", "float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--checkpoint_dtype", choices=["auto", "float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--delete_compressed_after_trace", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json = Path(args.output_json) if args.output_json else output_dir / "wikitext2_ppl_trace.json"
    compressed_path = Path(args.compressed_model_path) if args.compressed_model_path else default_compressed_path(args)

    if args.build_compressed or not compressed_path.exists():
        build_compressed_checkpoint(args, compressed_path)

    dense_model, tokenizer = get_model_from_huggingface(args.model)
    dense_trace = compute_ppl_trace(dense_model, tokenizer, args, "dense")
    release_model(dense_model)

    compressed_model, compressed_tokenizer = get_model_from_local(str(compressed_path))
    compressed_trace = compute_ppl_trace(compressed_model, compressed_tokenizer, args, "compressed")
    release_model(compressed_model)

    payload = {
        "config": {
            "model": args.model,
            "compressed_model_path": str(compressed_path),
            "dataset": "wikitext2",
            "ratio": args.ratio,
            "calibration_dataset": args.calibration_dataset,
            "whitening_nsamples": args.whitening_nsamples,
            "seed": args.seed,
            "model_seq_len": args.model_seq_len,
            "batch_size": args.batch_size,
            "max_windows": args.max_windows,
            "eval_dtype": args.eval_dtype,
            "checkpoint_dtype": args.checkpoint_dtype,
        },
        "dense": dense_trace,
        "compressed": compressed_trace,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote trace: {output_json}")

    if args.delete_compressed_after_trace:
        compressed_path.unlink(missing_ok=True)
        print(f"Deleted compressed checkpoint: {compressed_path}")


if __name__ == "__main__":
    main()
