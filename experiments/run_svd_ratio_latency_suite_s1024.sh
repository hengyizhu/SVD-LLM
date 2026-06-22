#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/hengyi/SVD-LLM
VLLM_ROOT=/home/hengyi/vllm
OUT_DIR="$ROOT/outputs/latency_ratio_s1024"
SVDLLM_PYTHON=/home/hengyi/miniconda3/envs/svdllm/bin/python
VLLM_ENV_BIN=/home/hengyi/miniconda3/envs/vllm/bin
VLLM_BIN="$VLLM_ENV_BIN/vllm"

BASE_SVD_MODEL="$ROOT/outputs/svdllm_v1_wikitext2_vllm"
PROMPT_LEN=1024
DECODE_TOKENS=32
BATCHES=(1 4 16 64)
RATIOS=(0.2 0.4 0.6)
WARMUP_ITERS=5
BENCHMARK_ITERS=20
DTYPE=bfloat16
ALIGN=128
GPU_MEMORY_UTILIZATION=0.95

export PATH="$VLLM_ENV_BIN:$PATH"

mkdir -p "$OUT_DIR"

ratio_tag() {
  local ratio=$1
  echo "keep${ratio/./}"
}

ceil_to_align() {
  local value=$1
  local align=$2
  echo $(( ((value + align - 1) / align) * align ))
}

prepare_ratio_models() {
  local ratio=$1
  local tag
  tag=$(ratio_tag "$ratio")
  local trunc_dir="$ROOT/outputs/svdllm_v1_wikitext2_vllm_${tag}_latency_only"
  local best_dir="$ROOT/outputs/svdllm_v1_wikitext2_vllm_${tag}_rank_align128_up"
  local fullmask_dir="$ROOT/outputs/svdllm_v1_wikitext2_vllm_${tag}_fullmask4096"

  if [[ ! -f "$trunc_dir/pytorch_model.bin" ]]; then
    "$SVDLLM_PYTHON" experiments/truncate_v1_svd_vllm_model.py \
      --input_dir "$BASE_SVD_MODEL" \
      --output_dir "$trunc_dir" \
      --target_ratio "$ratio"
  fi

  read -r attn_rank mlp_rank < <("$SVDLLM_PYTHON" - "$trunc_dir" "$ALIGN" <<'PY'
import sys
import torch
from pathlib import Path

model_dir = Path(sys.argv[1])
align = int(sys.argv[2])
state = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
attn = state["model.layers.0.self_attn.q_v_proj.weight"].shape[0]
mlp = state["model.layers.0.mlp.gate_v_proj.weight"].shape[0]

def ceil_to(x, a):
    return ((x + a - 1) // a) * a

print(ceil_to(attn, align), ceil_to(mlp, align))
PY
  )

  if [[ ! -f "$best_dir/pytorch_model.bin" ]]; then
    "$SVDLLM_PYTHON" experiments/align_v1_svd_vllm_ranks.py \
      --input_dir "$trunc_dir" \
      --output_dir "$best_dir" \
      --attn_rank "$attn_rank" \
      --mlp_rank "$mlp_rank"
  fi

  if [[ ! -f "$fullmask_dir/pytorch_model.bin" ]]; then
    "$SVDLLM_PYTHON" experiments/align_v1_svd_vllm_ranks.py \
      --input_dir "$trunc_dir" \
      --output_dir "$fullmask_dir" \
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
    match = re.match(r"vllm_svd_keep(?P<keep>\d+)_(?P<variant>.+)", d.name)
    if not match:
        continue
    keep = f"{int(match.group('keep')) / 10:.1f}"
    variant = match.group("variant")
    for b in [1, 4, 16, 64]:
        p1 = d / f"batch_{b}_out1.json"
        p32 = d / f"batch_{b}_out32.json"
        if not (p1.exists() and p32.exists()):
            continue
        out1 = json.load(open(p1))["avg_latency"] * 1000
        out32 = json.load(open(p32))["avg_latency"] * 1000
        rows.append({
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
        f'keep={r["keep_ratio"]} {r["variant"]:18s} '
        f'b={r["batch_size"]:2d} prefill={r["prefill_plus_1_ms"]:.2f} ms '
        f'decode={r["decode_ms_per_token"]:.2f} ms'
    )
PY
}

for ratio in "${RATIOS[@]}"; do
  prepare_ratio_models "$ratio"
done

for ratio in "${RATIOS[@]}"; do
  tag=$(ratio_tag "$ratio")
  best_dir="$ROOT/outputs/svdllm_v1_wikitext2_vllm_${tag}_rank_align128_up"
  trunc_dir="$ROOT/outputs/svdllm_v1_wikitext2_vllm_${tag}_latency_only"
  fullmask_dir="$ROOT/outputs/svdllm_v1_wikitext2_vllm_${tag}_fullmask4096"

  run_vllm_variant "$best_dir" "vllm_svd_${tag}_best_align128" 1
  run_vllm_variant "$trunc_dir" "vllm_svd_${tag}_nofuse" 0
  run_vllm_variant "$fullmask_dir" "vllm_svd_${tag}_fullmask4096" 1
done

summarize
