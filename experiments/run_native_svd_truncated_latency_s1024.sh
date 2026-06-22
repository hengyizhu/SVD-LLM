#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/hengyi/SVD-LLM
OUT_DIR="$ROOT/outputs/latency_native_svd_truncated"
PYTHON=/home/hengyi/miniconda3/envs/svdllm/bin/python
MODEL="$ROOT/models/jeffwan_llama_7b_hf"

PROMPT_LEN=1024
DECODE_TOKENS=32
BATCHES=(1 4 16)
WARMUP_ITERS=5
BENCHMARK_ITERS=20
DTYPE=bfloat16

mkdir -p "$OUT_DIR"/keep0.6 "$OUT_DIR"/keep0.4

run_one() {
  local keep=$1
  local ckpt=$2
  local out="$OUT_DIR/keep${keep}"

  cd "$ROOT"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$PYTHON" experiments/benchmark_torch_real_e2e_latency.py \
      --variant native_svd \
      --model "$MODEL" \
      --svd_model_path "$ckpt" \
      --batch_sizes "${BATCHES[@]}" \
      --prompt_len "$PROMPT_LEN" \
      --decode_tokens "$DECODE_TOKENS" \
      --output_lens 1 "$DECODE_TOKENS" \
      --warmup_iters "$WARMUP_ITERS" \
      --benchmark_iters "$BENCHMARK_ITERS" \
      --dtype "$DTYPE" \
      --output_json "$out/results.json" \
      --output_csv "$out/results.csv"
}

run_one 0.6 "$OUT_DIR/checkpoints/models_jeffwan_llama_7b_hf_whitening_only_keep0.6_from_keep0.8.pt"
run_one 0.4 "$OUT_DIR/checkpoints/models_jeffwan_llama_7b_hf_whitening_only_keep0.4_from_keep0.8.pt"

"$PYTHON" - <<'PY'
import csv
from pathlib import Path

root = Path("/home/hengyi/SVD-LLM/outputs/latency_native_svd_truncated")
rows = []
for keep in ["0.6", "0.4"]:
    compression = f"{1.0 - float(keep):.1f}"
    with open(root / f"keep{keep}" / "results.csv") as f:
        for row in csv.DictReader(f):
            if row["phase"] not in {"prefill_plus_1", "decode_estimated_per_token"}:
                continue
            rows.append({
                "compression_ratio": compression,
                "keep_ratio": keep,
                "method": "native_pytorch_svd",
                "batch_size": int(row["batch_size"]),
                "phase": "prefill+1" if row["phase"] == "prefill_plus_1" else "decode/token",
                "latency_ms": float(row["mean_ms"]),
            })

out = root / "summary.csv"
with open(out, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "compression_ratio",
            "keep_ratio",
            "method",
            "batch_size",
            "phase",
            "latency_ms",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)

print(out)
for row in rows:
    print(
        f'comp={row["compression_ratio"]} keep={row["keep_ratio"]} '
        f'b={row["batch_size"]:2d} {row["phase"]:12s} {row["latency_ms"]:.2f} ms'
    )
PY
