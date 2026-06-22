import argparse
import csv
import inspect
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from utils.model_utils import get_model_from_huggingface, get_model_from_local


VARIANTS = [
    "native_svd",
    "torch_dense",
    "vllm_dense",
    "vllm_svd_fused",
    "vllm_svd_unfused",
    "vllm_svd_full_mask",
]

VARIANT_NOTES = {
    "native_svd": "SVD-LLM v1 PyTorch checkpoint from SVDLLM.py.",
    "torch_dense": "Dense HuggingFace/PyTorch model.",
    "vllm_dense": "Dense vLLM model.",
    "vllm_svd_fused": "vLLM SVD v1 plugin with fused U/V kernels.",
    "vllm_svd_unfused": "vLLM SVD v1 plugin ablation without fused U/V kernels.",
    "vllm_svd_full_mask": "vLLM full-rank SVD plus rank mask ablation.",
}


def cast_model(model, dtype):
    if dtype == "auto":
        return model
    if dtype == "float16":
        return model.half()
    if dtype == "bfloat16":
        return model.to(torch.bfloat16)
    if dtype == "float32":
        return model.float()
    raise ValueError(f"Unknown dtype: {dtype}")


def cuda_sync(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def log_cuda_memory(label, args):
    if not args.log_memory or not str(args.device).startswith("cuda") or not torch.cuda.is_available():
        return
    cuda_sync(args.device)
    allocated = torch.cuda.memory_allocated(args.device) / 1024**3
    reserved = torch.cuda.memory_reserved(args.device) / 1024**3
    max_allocated = torch.cuda.max_memory_allocated(args.device) / 1024**3
    print(
        f"[cuda-memory] {label}: allocated={allocated:.2f} GiB "
        f"reserved={reserved:.2f} GiB max_allocated={max_allocated:.2f} GiB",
        flush=True,
    )


def percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def summarize_ms(values):
    return {
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "p90_ms": percentile(values, 90),
        "p99_ms": percentile(values, 99),
        "min_ms": min(values),
        "max_ms": max(values),
        "num_iters": len(values),
    }


def load_torch_model_and_tokenizer(args):
    if args.variant == "native_svd":
        if not args.svd_model_path:
            raise ValueError("--svd_model_path is required for --variant native_svd")
        model, tokenizer = get_model_from_local(args.svd_model_path)
    elif args.variant == "torch_dense":
        model, tokenizer = get_model_from_huggingface(args.model)
    else:
        raise ValueError(f"Variant {args.variant} is not a PyTorch variant")
    model.eval()
    model.config.use_cache = True
    model = cast_model(model, args.dtype)
    if args.torch_target == "backbone":
        model = model.model
        model.eval()
    model = model.to(args.device)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log_cuda_memory("after model load", args)
    return model, tokenizer


def make_prompt_inputs(tokenizer, batch_size, prompt_len, device):
    vocab_size = len(tokenizer)
    if vocab_size <= 0:
        vocab_size = getattr(tokenizer, "vocab_size", 32000)
    low = 10 if vocab_size > 100 else 0
    input_ids = torch.randint(low=low, high=vocab_size, size=(batch_size, prompt_len), device=device)
    attention_mask = torch.ones_like(input_ids, device=device)
    return input_ids, attention_mask


def make_synthetic_past_key_values(model, batch_size, past_len, args):
    config = model.config
    num_layers = config.num_hidden_layers
    num_heads = config.num_attention_heads
    head_dim = config.hidden_size // config.num_attention_heads
    dtype = next(model.parameters()).dtype
    device = args.device
    past = []
    for _ in range(num_layers):
        key = torch.empty((batch_size, num_heads, past_len, head_dim), dtype=dtype, device=device)
        value = torch.empty((batch_size, num_heads, past_len, head_dim), dtype=dtype, device=device)
        key.normal_(mean=0.0, std=0.02)
        value.normal_(mean=0.0, std=0.02)
        past.append((key, value))
    return tuple(past)


@torch.no_grad()
def benchmark_torch_prefill(model, tokenizer, batch_size, args):
    input_ids, attention_mask = make_prompt_inputs(tokenizer, batch_size, args.prompt_len, args.device)
    log_cuda_memory(f"batch={batch_size} prefill before", args)
    latencies = []
    for idx in range(args.warmup_iters + args.benchmark_iters):
        cuda_sync(args.device)
        start = time.perf_counter()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=args.prefill_use_cache)
        cuda_sync(args.device)
        del outputs
        if idx >= args.warmup_iters:
            latencies.append((time.perf_counter() - start) * 1000.0)
    del input_ids, attention_mask
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log_cuda_memory(f"batch={batch_size} prefill after", args)
    return summarize_ms(latencies)


@torch.no_grad()
def benchmark_torch_decode(model, tokenizer, batch_size, args):
    if args.decode_cache_setup == "synthetic":
        next_token, _ = make_prompt_inputs(tokenizer, batch_size, 1, args.device)
        past_key_values = make_synthetic_past_key_values(model, batch_size, args.prompt_len, args)
        decode_attention_mask = torch.ones((batch_size, args.prompt_len), dtype=torch.long, device=args.device)
        log_cuda_memory(f"batch={batch_size} decode after synthetic kv", args)
    else:
        input_ids, attention_mask = make_prompt_inputs(tokenizer, batch_size, args.prompt_len, args.device)
        prefill_outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
        past_key_values = prefill_outputs.past_key_values
        next_token = input_ids[:, -1:]
        decode_attention_mask = attention_mask
        del input_ids, attention_mask, prefill_outputs
        log_cuda_memory(f"batch={batch_size} decode after kv prefill", args)

    latencies = []
    total_steps = args.warmup_iters + args.benchmark_iters
    for idx in range(total_steps):
        current_attention_mask = torch.cat(
            [decode_attention_mask, torch.ones((batch_size, 1), dtype=decode_attention_mask.dtype, device=args.device)],
            dim=1,
        )
        cuda_sync(args.device)
        start = time.perf_counter()
        outputs = model(
            input_ids=next_token,
            attention_mask=current_attention_mask,
            past_key_values=past_key_values,
            use_cache=args.decode_update_cache,
        )
        cuda_sync(args.device)
        if args.decode_update_cache:
            past_key_values = outputs.past_key_values
            decode_attention_mask = current_attention_mask
        next_token = next_token.clone()
        del outputs
        if not args.decode_update_cache:
            del current_attention_mask
        if idx >= args.warmup_iters:
            latencies.append((time.perf_counter() - start) * 1000.0)
    del past_key_values, next_token, decode_attention_mask
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log_cuda_memory(f"batch={batch_size} decode after", args)
    return summarize_ms(latencies)


def benchmark_torch(args):
    model, tokenizer = load_torch_model_and_tokenizer(args)
    rows = []
    for batch_size in args.batch_sizes:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        prefill = benchmark_torch_prefill(model, tokenizer, batch_size, args)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        decode = benchmark_torch_decode(model, tokenizer, batch_size, args)
        rows.append(make_row(args, batch_size, "prefill", prefill, tokens_per_iter=batch_size * args.prompt_len))
        rows.append(make_row(args, batch_size, "decode", decode, tokens_per_iter=batch_size))
    return rows


def parse_vllm_extra_args(extra_args):
    parsed = {}
    for item in extra_args:
        if "=" not in item:
            raise ValueError(f"Expected --vllm_extra_args entries as key=value, got: {item}")
        key, value = item.split("=", 1)
        parsed[key] = json.loads(value)
    return parsed


def benchmark_vllm(args):
    if args.variant.startswith("vllm_svd") and args.vllm_plugin:
        os.environ["VLLM_PLUGINS"] = args.vllm_plugin
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise RuntimeError("vLLM is not installed. Install vllm before running vLLM variants.") from exc

    extra_args = parse_vllm_extra_args(args.vllm_extra_args)
    if args.variant.startswith("vllm_svd"):
        extra_args.setdefault("trust_remote_code", True)
    if args.vllm_load_format:
        extra_args["load_format"] = args.vllm_load_format

    llm = LLM(
        model=args.vllm_model or args.model,
        dtype=args.dtype if args.dtype != "auto" else "auto",
        max_model_len=args.prompt_len + args.decode_tokens + 8,
        gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        **extra_args,
    )

    rows = []
    for batch_size in args.batch_sizes:
        prompts, generate_kwargs = make_vllm_prompts(llm, batch_size, args.prompt_len)
        prefill_sampling = SamplingParams(max_tokens=1, temperature=0.0)
        decode_sampling = SamplingParams(max_tokens=args.decode_tokens, temperature=0.0)

        prefill_e2e = time_vllm_generate(llm, prompts, generate_kwargs, prefill_sampling, args)
        decode_e2e = time_vllm_generate(llm, prompts, generate_kwargs, decode_sampling, args)
        decode_incremental = [
            max(0.0, (full - first) / max(1, args.decode_tokens - 1))
            for first, full in zip(prefill_e2e["raw_ms"], decode_e2e["raw_ms"])
        ]

        rows.append(
            make_row(
                args,
                batch_size,
                "prefill_plus_1_decode_e2e",
                summarize_ms(prefill_e2e["raw_ms"]),
                tokens_per_iter=batch_size * (args.prompt_len + 1),
                note="vLLM public API timing; includes scheduling and one decode token.",
            )
        )
        rows.append(
            make_row(
                args,
                batch_size,
                "decode_estimated_per_token",
                summarize_ms(decode_incremental),
                tokens_per_iter=batch_size,
                note=f"Estimated as (max_tokens={args.decode_tokens} e2e - max_tokens=1 e2e)/(decode_tokens-1).",
            )
        )
    return rows


def make_vllm_prompts(llm, batch_size, prompt_len):
    tokenizer = llm.get_tokenizer()
    vocab_size = len(tokenizer)
    low = 10 if vocab_size > 100 else 0
    prompt_token_ids = torch.randint(low=low, high=vocab_size, size=(batch_size, prompt_len)).tolist()
    signature = inspect.signature(llm.generate)
    if "prompt_token_ids" in signature.parameters:
        return None, {"prompt_token_ids": prompt_token_ids}
    return [{"prompt_token_ids": token_ids} for token_ids in prompt_token_ids], {}


def time_vllm_generate(llm, prompts, generate_kwargs, sampling_params, args):
    raw_ms = []
    for idx in range(args.warmup_iters + args.benchmark_iters):
        start = time.perf_counter()
        llm.generate(prompts, sampling_params, use_tqdm=False, **generate_kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if idx >= args.warmup_iters:
            raw_ms.append(elapsed_ms)
    return {"raw_ms": raw_ms}


def make_row(args, batch_size, phase, stats, tokens_per_iter, note=""):
    row = {
        "variant": args.variant,
        "variant_note": VARIANT_NOTES[args.variant],
        "backend": "vllm" if args.variant.startswith("vllm") else "torch",
        "model": args.model,
        "svd_model_path": args.svd_model_path,
        "vllm_model": args.vllm_model,
        "batch_size": batch_size,
        "phase": phase,
        "prompt_len": args.prompt_len,
        "decode_tokens": args.decode_tokens,
        "dtype": args.dtype,
        "torch_target": args.torch_target,
        "prefill_use_cache": args.prefill_use_cache,
        "decode_cache_setup": args.decode_cache_setup,
        "decode_update_cache": args.decode_update_cache,
        "tokens_per_iter": tokens_per_iter,
        "note": note,
        **stats,
    }
    row["tokens_per_second"] = 1000.0 * tokens_per_iter / row["mean_ms"] if row["mean_ms"] else None
    return row


def write_outputs(rows, args):
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark_protocol": "svdllm_latency_v1",
        "config": vars(args),
        "results": rows,
    }
    with open(output_json, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    if args.output_csv:
        output_csv = Path(args.output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(rows[0].keys()) if rows else []
        with open(output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--model", type=str, default="models/jeffwan_llama_7b_hf")
    parser.add_argument("--svd_model_path", type=str, default=None)
    parser.add_argument("--vllm_model", type=str, default=None, help="Model path/id passed to vLLM. Defaults to --model.")
    parser.add_argument("--vllm_plugin", type=str, default=None, help="Optional VLLM_PLUGINS value for custom SVD variants.")
    parser.add_argument("--vllm_load_format", type=str, default=None)
    parser.add_argument("--vllm_extra_args", action="append", default=[], help="Extra vLLM LLM kwargs as key=json_value.")
    parser.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument("--prompt_len", type=int, default=2048)
    parser.add_argument("--decode_tokens", type=int, default=32)
    parser.add_argument("--warmup_iters", type=int, default=5)
    parser.add_argument("--benchmark_iters", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="float16")
    parser.add_argument(
        "--prefill_use_cache",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use cache during PyTorch prefill timing. Defaults off so prefill latency does not retain the full prompt KV cache.",
    )
    parser.add_argument(
        "--decode_cache_setup",
        choices=["synthetic", "prefill"],
        default="synthetic",
        help="For PyTorch decode timing, either synthesize a prompt-length KV cache or run a real prefill first.",
    )
    parser.add_argument(
        "--decode_update_cache",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Update and return the KV cache during PyTorch decode timing. Defaults off to measure fixed-past one-token latency with lower memory.",
    )
    parser.add_argument(
        "--torch_target",
        choices=["backbone", "causal_lm"],
        default="backbone",
        help="For PyTorch variants, benchmark the transformer backbone by default to avoid materializing full-sequence logits.",
    )
    parser.add_argument("--log_memory", action="store_true", help="Print CUDA allocated/reserved memory around PyTorch benchmark phases.")
    parser.add_argument("--vllm_gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--output_csv", type=str, default=None)
    args = parser.parse_args()

    if args.variant.startswith("vllm"):
        rows = benchmark_vllm(args)
    else:
        rows = benchmark_torch(args)
    write_outputs(rows, args)
    print(f"Wrote latency JSON: {args.output_json}")
    if args.output_csv:
        print(f"Wrote latency CSV: {args.output_csv}")


if __name__ == "__main__":
    main()
