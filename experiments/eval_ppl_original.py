import argparse
import csv
import json
import math
import sys
from pathlib import Path

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from utils.data_utils import canonical_dataset_name, get_test_data
from utils.model_utils import get_model_from_huggingface, get_model_from_local


PPL_DATASETS = ["wikitext2", "ptb", "c4"]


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


@torch.no_grad()
def eval_dataset(model, tokenizer, dataset, args):
    loader = get_test_data(
        dataset,
        tokenizer,
        seq_len=args.model_seq_len,
        batch_size=args.batch_size,
    )
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
    nll_sum = 0.0
    token_count = 0
    sequence_count = 0
    for batch_idx, batch in enumerate(tqdm(loader, desc=f"{dataset} token ppl")):
        if args.limit_batches is not None and batch_idx >= args.limit_batches:
            break
        batch = batch.to(args.device)
        outputs = model(batch, use_cache=False)
        logits = outputs.logits
        if not torch.isfinite(logits).all():
            print(f"Warning: non-finite logits in {dataset} batch {batch_idx}; skipping")
            continue
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = batch[:, 1:].contiguous()
        losses = loss_fct(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
        )
        nll_sum += float(losses.float().sum().item())
        token_count += int(losses.numel())
        sequence_count += int(batch.shape[0])
    if token_count == 0:
        raise RuntimeError(f"No valid tokens evaluated for {dataset}")
    mean_nll = nll_sum / token_count
    return {
        "ppl": math.exp(mean_nll),
        "mean_nll": mean_nll,
        "num_loss_tokens": token_count,
        "num_sequences": sequence_count,
        "seq_len": args.model_seq_len,
    }


def write_csv(path, payload):
    fieldnames = [
        "calibration_dataset",
        "model_path",
        "dataset",
        "harness_task",
        "metric",
        "value",
        "is_primary",
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for dataset, metrics in payload["results"].items():
            for metric, value in metrics.items():
                if not isinstance(value, (int, float)):
                    continue
                writer.writerow(
                    {
                        "calibration_dataset": payload["calibration_dataset"],
                        "model_path": payload["model_path"],
                        "dataset": dataset,
                        "harness_task": dataset,
                        "metric": metric,
                        "value": value,
                        "is_primary": metric == "ppl",
                    }
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help='Checkpoint path, or "original".')
    parser.add_argument("--model", type=str, default="models/jeffwan_llama_7b_hf")
    parser.add_argument("--calibration_dataset", type=str, default=None)
    parser.add_argument("--datasets", type=str, default="wikitext2,ptb,c4")
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--output_csv", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--model_seq_len", type=int, default=2048)
    parser.add_argument("--limit_batches", type=int, default=None)
    args = parser.parse_args()

    datasets = [canonical_dataset_name(item.strip()) for item in args.datasets.split(",") if item.strip()]
    datasets = [dataset for dataset in datasets if dataset in PPL_DATASETS]
    if not datasets:
        raise ValueError("No PPL datasets requested.")

    model, tokenizer = load_model_and_tokenizer(args)
    results = {}
    for dataset in datasets:
        results[dataset] = eval_dataset(model, tokenizer, dataset, args)

    payload = {
        "eval_protocol": "original_token_ppl_v1",
        "model_path": args.model_path,
        "model": args.model,
        "calibration_dataset": args.calibration_dataset,
        "primary_metrics": {dataset: "ppl" for dataset in datasets},
        "results": results,
        "config": {
            "datasets": datasets,
            "dtype": args.dtype,
            "batch_size": args.batch_size,
            "model_seq_len": args.model_seq_len,
            "limit_batches": args.limit_batches,
        },
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    if args.output_csv:
        write_csv(args.output_csv, payload)
    print(f"Wrote original token PPL: {args.output_json}")


if __name__ == "__main__":
    main()

