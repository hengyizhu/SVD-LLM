#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/hengyi/SVD-LLM
VLLM_ROOT=/home/hengyi/vllm
OUT_DIR="$ROOT/outputs/latency_compression_s1024"
OLD_RATIO_DIR="$ROOT/outputs/latency_ratio_s1024"
REAL_DIR="$ROOT/outputs/latency_real_s1024"
SVDLLM_PYTHON=/home/hengyi/miniconda3/envs/svdllm/bin/python
VLLM_ENV_BIN=/home/hengyi/miniconda3/envs/vllm/bin
VLLM_BIN="$VLLM_ENV_BIN/vllm"

BASE_KEEP08_MODEL="$ROOT/outputs/svdllm_v1_wikitext2_vllm"
KEEP08_BEST_MODEL="$ROOT/outputs/svdllm_v1_wikitext2_vllm_rank_align128_up"
KEEP08_FULLMASK_MODEL="$ROOT/outputs/svdllm_v1_wikitext2_vllm_keep08_fullmask4096"

PROMPT_LEN=1024
DECODE_TOKENS=32
BATCHES=(1 4 16 64)
WARMUP_ITERS=5
BENCHMARK_ITERS=20
DTYPE=bfloat16
GPU_MEMORY_UTILIZATION=0.95

export PATH="$VLLM_ENV_BIN:$PATH"
mkdir -p "$OUT_DIR"

copy_if_missing_dir() {
  local src=$1
  local dst=$2
  mkdir -p "$dst"
  for b in "${BATCHES[@]}"; do
    for out in 1 "$DECODE_TOKENS"; do
      local src_json="$src/batch_${b}_out${out}.json"
      local dst_json="$dst/batch_${b}_out${out}.json"
      if [[ -f "$src_json" && ! -f "$dst_json" ]]; then
        cp "$src_json" "$dst_json"
      fi
    done
  done
}

prepare_keep08_fullmask() {
  if [[ ! -f "$KEEP08_FULLMASK_MODEL/pytorch_model.bin" ]]; then
    "$SVDLLM_PYTHON" experiments/align_v1_svd_vllm_ranks.py \
      --input_dir "$BASE_KEEP08_MODEL" \
      --output_dir "$KEEP08_FULLMASK_MODEL" \
      --attn_rank 4096 \
      --mlp_rank 4096
  fi
}

run_vllm_variant() {
  local model_dir=$1
  local out_name=$2
  local pack_v=${3:-1}
  local out_subdir="$OUT_DIR/$out_name"
  mkdir -p "$out_subdir"
  cd "$VLLM_ROOT"
  for b in "${BATCHES[@]}"; do
    for out in 1 "$DECODE_TOKENS"; do
      local output_json="$out_subdir/batch_${b}_out${out}.json"
      if [[ -f "$output_json" ]]; then
        echo "Skip existing $output_json"
        continue
      fi
      if ! VLLM_PLUGINS=svdllm_llama \
        SVDLLM_VLLM_PACK_V="$pack_v" \
        "$VLLM_BIN" bench latency \
          --model "$model_dir" \
          --dtype "$DTYPE" \
          --input-len "$PROMPT_LEN" \
          --output-len "$out" \
          --batch-size "$b" \
          --num-iters-warmup "$WARMUP_ITERS" \
          --num-iters "$BENCHMARK_ITERS" \
          --disable-detokenize \
          --skip-tokenizer-init \
          --max-model-len "$((PROMPT_LEN + DECODE_TOKENS))" \
          --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
          --output-json "$output_json"; then
        echo "FAILED $out_name batch=$b out=$out" | tee "$output_json.failed"
      fi
    done
  done
}

summarize() {
  cd "$ROOT"
  "$SVDLLM_PYTHON" - "$OUT_DIR" <<'PY'
import csv
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for d in sorted(root.iterdir()):
    if not d.is_dir():
        continue
    match = re.match(r"vllm_svd_comp(?P<comp>\d+)_(?P<variant>.+)", d.name)
    if not match:
        continue
    compression = f"{int(match.group('comp')) / 10:.1f}"
    keep = f"{1.0 - int(match.group('comp')) / 10:.1f}"
    variant = match.group("variant")
    for b in [1, 4, 16, 64]:
        p1 = d / f"batch_{b}_out1.json"
        p32 = d / f"batch_{b}_out32.json"
        if not (p1.exists() and p32.exists()):
            continue
        out1 = json.load(open(p1))["avg_latency"] * 1000
        out32 = json.load(open(p32))["avg_latency"] * 1000
        rows.append({
            "compression_ratio": compression,
            "keep_ratio": keep,
            "variant": variant,
            "batch_size": b,
            "prefill_plus_1_ms": out1,
            "decode_ms_per_token": (out32 - out1) / 31,
            "out32_ms": out32,
        })

out = root / "summary.csv"
with open(out, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "compression_ratio",
            "keep_ratio",
            "variant",
            "batch_size",
            "prefill_plus_1_ms",
            "decode_ms_per_token",
            "out32_ms",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)
print(out)
for r in rows:
    print(
        f'compression={r["compression_ratio"]} keep={r["keep_ratio"]} '
        f'{r["variant"]:18s} b={r["batch_size"]:2d} '
        f'prefill={r["prefill_plus_1_ms"]:.2f} ms '
        f'decode={r["decode_ms_per_token"]:.2f} ms'
    )
PY
}

# Reuse already-completed measurements where the semantics match:
# compression 0.2 == keep 0.8
copy_if_missing_dir "$REAL_DIR/vllm_svd_align128_up_best" "$OUT_DIR/vllm_svd_comp02_best_align128"

# compression 0.4 == keep 0.6
copy_if_missing_dir "$OLD_RATIO_DIR/vllm_svd_keep06_best_align128" "$OUT_DIR/vllm_svd_comp04_best_align128"
copy_if_missing_dir "$OLD_RATIO_DIR/vllm_svd_keep06_nofuse" "$OUT_DIR/vllm_svd_comp04_nofuse"
copy_if_missing_dir "$OLD_RATIO_DIR/vllm_svd_keep06_fullmask4096" "$OUT_DIR/vllm_svd_comp04_fullmask4096"

# compression 0.6 == keep 0.4
copy_if_missing_dir "$OLD_RATIO_DIR/vllm_svd_keep04_best_align128" "$OUT_DIR/vllm_svd_comp06_best_align128"
copy_if_missing_dir "$OLD_RATIO_DIR/vllm_svd_keep04_nofuse" "$OUT_DIR/vllm_svd_comp06_nofuse"
copy_if_missing_dir "$OLD_RATIO_DIR/vllm_svd_keep04_fullmask4096" "$OUT_DIR/vllm_svd_comp06_fullmask4096"

# Missing compression 0.2 ablations.
prepare_keep08_fullmask
run_vllm_variant "$BASE_KEEP08_MODEL" "vllm_svd_comp02_nofuse" 0
run_vllm_variant "$KEEP08_FULLMASK_MODEL" "vllm_svd_comp02_fullmask4096" 1

summarize
