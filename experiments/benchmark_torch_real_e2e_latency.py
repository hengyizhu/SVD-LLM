from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from utils.model_utils import get_model_from_huggingface, get_model_from_local


def cuda_sync(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def summarize(values: list[float]) -> dict[str, float | int]:
    return {
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "p90_ms": percentile(values, 90),
        "p99_ms": percentile(values, 99),
        "min_ms": min(values),
        "max_ms": max(values),
        "num_iters": len(values),
    }


def cast_model(model: torch.nn.Module, dtype: str) -> torch.nn.Module:
    if dtype == "bfloat16":
        return model.to(torch.bfloat16)
    if dtype == "float16":
        return model.half()
    if dtype == "float32":
        return model.float()
    if dtype == "auto":
        return model
    raise ValueError(f"Unknown dtype: {dtype}")


def load_model(args):
    if args.variant == "native_svd":
        model, tokenizer = get_model_from_local(args.svd_model_path)
    elif args.variant == "torch_dense":
        model, tokenizer = get_model_from_huggingface(args.model)
    else:
        raise ValueError(f"Unsupported variant: {args.variant}")
    model.eval()
    model.config.use_cache = True
    model = cast_model(model, args.dtype).to(args.device)
    return model, tokenizer


def make_inputs(model, tokenizer, batch_size: int, prompt_len: int, device: str):
    vocab_size = getattr(model.config, "vocab_size", None) or len(tokenizer)
    low = 10 if vocab_size > 100 else 0
    input_ids = torch.randint(low, vocab_size, (batch_size, prompt_len), device=device)
    attention_mask = torch.ones_like(input_ids, device=device)
    return input_ids, attention_mask


def backbone_forward(model, input_ids, attention_mask, past_key_values=None):
    return model.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        use_cache=True,
    )


@torch.no_grad()
def run_prefill_plus_decode(model, input_ids, attention_mask, output_len: int):
    outputs = backbone_forward(model, input_ids, attention_mask)
    past_key_values = outputs.past_key_values
    last_hidden = outputs.last_hidden_state[:, -1, :]
    logits = model.lm_head(last_hidden)
    next_token = logits.argmax(dim=-1, keepdim=True)

    current_attention_mask = attention_mask
    for _ in range(1, output_len):
        current_attention_mask = torch.cat(
            [
                current_attention_mask,
                torch.ones(
                    (current_attention_mask.shape[0], 1),
                    dtype=current_attention_mask.dtype,
                    device=current_attention_mask.device,
                ),
            ],
            dim=1,
        )
        outputs = backbone_forward(
            model,
            next_token,
            current_attention_mask,
            past_key_values=past_key_values,
        )
        past_key_values = outputs.past_key_values
        last_hidden = outputs.last_hidden_state[:, -1, :]
        logits = model.lm_head(last_hidden)
        next_token = logits.argmax(dim=-1, keepdim=True)


def benchmark(args):
    model, tokenizer = load_model(args)
    rows = []
    for batch_size in args.batch_sizes:
        input_ids, attention_mask = make_inputs(model, tokenizer, batch_size, args.prompt_len, args.device)
        timings = {}
        for output_len in args.output_lens:
            latencies = []
            for idx in range(args.warmup_iters + args.benchmark_iters):
                cuda_sync(args.device)
                start = time.perf_counter()
                run_prefill_plus_decode(model, input_ids, attention_mask, output_len)
                cuda_sync(args.device)
                if idx >= args.warmup_iters:
                    latencies.append((time.perf_counter() - start) * 1000.0)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            timings[output_len] = summarize(latencies)
            rows.append(
                {
                    "variant": args.variant,
                    "backend": "torch",
                    "batch_size": batch_size,
                    "phase": f"prefill_plus_{output_len}",
                    "prompt_len": args.prompt_len,
                    "output_len": output_len,
                    "dtype": args.dtype,
                    "tokens_per_iter": batch_size * (args.prompt_len + output_len),
                    **timings[output_len],
                }
            )

        if 1 in timings and args.decode_tokens in timings and args.decode_tokens > 1:
            decode_values = []
            # Mean estimate is enough for the CSV row; raw paired samples are not
            # comparable because each output length is benchmarked separately.
            decode_mean = (timings[args.decode_tokens]["mean_ms"] - timings[1]["mean_ms"]) / (args.decode_tokens - 1)
            decode_values.append(decode_mean)
            rows.append(
                {
                    "variant": args.variant,
                    "backend": "torch",
                    "batch_size": batch_size,
                    "phase": "decode_estimated_per_token",
                    "prompt_len": args.prompt_len,
                    "output_len": args.decode_tokens,
                    "dtype": args.dtype,
                    "tokens_per_iter": batch_size,
                    "mean_ms": decode_mean,
                    "median_ms": decode_mean,
                    "p90_ms": decode_mean,
                    "p99_ms": decode_mean,
                    "min_ms": decode_mean,
                    "max_ms": decode_mean,
                    "num_iters": args.benchmark_iters,
                }
            )
        del input_ids, attention_mask
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows


def write_outputs(rows, args):
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump({"config": vars(args), "results": rows}, f, indent=2)
    if args.output_csv:
        Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["native_svd", "torch_dense"], required=True)
    parser.add_argument("--model", default="models/jeffwan_llama_7b_hf")
    parser.add_argument("--svd_model_path", default=None)
    parser.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument("--prompt_len", type=int, default=1024)
    parser.add_argument("--decode_tokens", type=int, default=32)
    parser.add_argument("--output_lens", type=int, nargs="+", default=[1, 32])
    parser.add_argument("--warmup_iters", type=int, default=5)
    parser.add_argument("--benchmark_iters", type=int, default=20)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--output_csv", default=None)
    args = parser.parse_args()
    rows = benchmark(args)
    write_outputs(rows, args)
    print(f"Wrote {args.output_json}")
    if args.output_csv:
        print(f"Wrote {args.output_csv}")


if __name__ == "__main__":
    main()
