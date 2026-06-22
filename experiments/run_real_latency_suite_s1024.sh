#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/hengyi/SVD-LLM
VLLM_ROOT=/home/hengyi/vllm
OUT_DIR="$ROOT/outputs/latency_real_s1024"
SVDLLM_PYTHON=/home/hengyi/miniconda3/envs/svdllm/bin/python
VLLM_ENV_BIN=/home/hengyi/miniconda3/envs/vllm/bin
VLLM_BIN=/home/hengyi/miniconda3/envs/vllm/bin/vllm

MODEL="$ROOT/models/jeffwan_llama_7b_hf"
NATIVE_SVD_CKPT="$ROOT/outputs/wikitext2_ppl_trace/checkpoints/models_jeffwan_llama_7b_hf_whitening_only_keep0.8_calib-wikitext2_n256_seed3.pt"
VLLM_SVD_MODEL="$ROOT/outputs/svdllm_v1_wikitext2_vllm_rank_align128_up"

PROMPT_LEN=1024
DECODE_TOKENS=32
TORCH_BATCHES=(1 4 16)
VLLM_BATCHES=(1 4 16 64)
WARMUP_ITERS=5
BENCHMARK_ITERS=20
DTYPE=bfloat16

mkdir -p "$OUT_DIR"/{torch_native_svd,torch_dense,vllm_dense,vllm_svd_align128_up_best}

run_torch() {
  local variant=$1
  local out_name=$2
  shift 2
  cd "$ROOT"
  "$SVDLLM_PYTHON" experiments/benchmark_torch_real_e2e_latency.py \
    --variant "$variant" \
    --model "$MODEL" \
    --batch_sizes "${TORCH_BATCHES[@]}" \
    --prompt_len "$PROMPT_LEN" \
    --decode_tokens "$DECODE_TOKENS" \
    --output_lens 1 "$DECODE_TOKENS" \
    --warmup_iters "$WARMUP_ITERS" \
    --benchmark_iters "$BENCHMARK_ITERS" \
    --dtype "$DTYPE" \
    --output_json "$OUT_DIR/$out_name/results.json" \
    --output_csv "$OUT_DIR/$out_name/results.csv" \
    "$@"
}

run_vllm_bench_dir() {
  local model_path=$1
  local out_name=$2
  local plugin=${3:-}
  cd "$VLLM_ROOT"
  export PATH="$VLLM_ENV_BIN:$PATH"
  for b in "${VLLM_BATCHES[@]}"; do
    for out in 1 "$DECODE_TOKENS"; do
      if [[ -n "$plugin" ]]; then
        VLLM_PLUGINS="$plugin" \
        "$VLLM_BIN" bench latency \
          --model "$model_path" \
          --dtype "$DTYPE" \
          --input-len "$PROMPT_LEN" \
          --output-len "$out" \
          --batch-size "$b" \
          --num-iters-warmup "$WARMUP_ITERS" \
          --num-iters "$BENCHMARK_ITERS" \
          --disable-detokenize \
          --skip-tokenizer-init \
          --max-model-len "$((PROMPT_LEN + DECODE_TOKENS))" \
          --output-json "$OUT_DIR/$out_name/batch_${b}_out${out}.json"
      else
        "$VLLM_BIN" bench latency \
          --model "$model_path" \
          --dtype "$DTYPE" \
          --input-len "$PROMPT_LEN" \
          --output-len "$out" \
          --batch-size "$b" \
          --num-iters-warmup "$WARMUP_ITERS" \
          --num-iters "$BENCHMARK_ITERS" \
          --disable-detokenize \
          --skip-tokenizer-init \
          --max-model-len "$((PROMPT_LEN + DECODE_TOKENS))" \
          --output-json "$OUT_DIR/$out_name/batch_${b}_out${out}.json"
      fi
    done
  done
}

summarize() {
  cd "$ROOT"
  "$SVDLLM_PYTHON" - <<'PY'
import csv
import json
from pathlib import Path

root = Path("/home/hengyi/SVD-LLM/outputs/latency_real_s1024")
rows = []

def add_torch_csv(subdir, method):
    with open(root / subdir / "results.csv") as f:
        for r in csv.DictReader(f):
            if r["phase"] in {"prefill_plus_1", "decode_estimated_per_token"}:
                rows.append({
                    "method": method,
                    "batch_size": int(r["batch_size"]),
                    "phase": "prefill+1" if r["phase"] == "prefill_plus_1" else "decode/token",
                    "latency_ms": float(r["mean_ms"]),
                })
    for phase in ["prefill+1", "decode/token"]:
        rows.append({
            "method": method,
            "batch_size": 64,
            "phase": phase,
            "latency_ms": "OOM",
        })

def add_vllm_dir(subdir, method):
    d = root / subdir
    for b in [1, 4, 16, 64]:
        out1 = json.load(open(d / f"batch_{b}_out1.json"))["avg_latency"] * 1000
        out32 = json.load(open(d / f"batch_{b}_out32.json"))["avg_latency"] * 1000
        rows.append({
            "method": method,
            "batch_size": b,
            "phase": "prefill+1",
            "latency_ms": out1,
        })
        rows.append({
            "method": method,
            "batch_size": b,
            "phase": "decode/token",
            "latency_ms": (out32 - out1) / 31,
        })

add_torch_csv("torch_native_svd", "native_pytorch_svd")
add_torch_csv("torch_dense", "pytorch_dense")
add_vllm_dir("vllm_dense", "vllm_dense")
add_vllm_dir("vllm_svd_align128_up_best", "vllm_svd_align128_up_best")

out = root / "summary.csv"
with open(out, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["method", "batch_size", "phase", "latency_ms"])
    writer.writeheader()
    writer.writerows(rows)

print(out)
for r in rows:
    latency = r["latency_ms"]
    if isinstance(latency, str):
        latency_text = latency
    else:
        latency_text = f"{latency:.2f} ms"
    print(f'{r["method"]:28s} b={r["batch_size"]:2d} {r["phase"]:12s} {latency_text:>12s}')
PY
}

if [[ "${SKIP_TORCH:-0}" != "1" ]]; then
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    run_torch native_svd torch_native_svd --svd_model_path "$NATIVE_SVD_CKPT"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    run_torch torch_dense torch_dense
fi
run_vllm_bench_dir "$MODEL" vllm_dense
run_vllm_bench_dir "$VLLM_SVD_MODEL" vllm_svd_align128_up_best svdllm_llama
summarize
