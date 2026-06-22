# SVD-LLM V1 Latency Benchmark

This benchmark is for the original SVD-LLM path in `SVDLLM.py`, not the later
v2 `WhitenedSVDLinear` experiments. V1 replaces whole attention and MLP blocks
with modules such as `SVD_LlamaAttention` and `SVD_LlamaMLP`, where each
projection runs as `v_proj -> u_proj`.

This repo currently has the PyTorch/HuggingFace SVD v1 path and no checked-in
vLLM SVD plugin path. The benchmark entry point is therefore split into two
layers:

- exact PyTorch timing for `native_svd` and `torch_dense`;
- public-API vLLM timing for `vllm_dense` and future SVD plugin variants.

## Variants

| Variant | Meaning | Current entry |
| --- | --- | --- |
| `native_svd` | SVD-LLM v1 checkpoint from `SVDLLM.py --step 1/2/3`, loaded with `torch.load`; measures the actual `SVD_LlamaAttention/SVD_LlamaMLP` path. | `--variant native_svd --svd_model_path ...` |
| `torch_dense` | Normal dense model through HuggingFace/PyTorch. | `--variant torch_dense --model ...` |
| `vllm_dense` | Normal dense model through vLLM. | `--variant vllm_dense --model ...` |
| `vllm_svd_fused` | Future vLLM SVD v1 plugin with fused U/V kernels for attention and MLP. | `--variant vllm_svd_fused --vllm_plugin ... --vllm_model ...` |
| `vllm_svd_unfused` | Ablation: vLLM SVD plugin without kernel fusion. | same plugin/model interface |
| `vllm_svd_full_mask` | Ablation: full-rank SVD plus rank mask, for discrete-rank simulation. | same plugin/model interface |

## Measurement

PyTorch variants are split directly:

- `prefill`: one forward pass over `batch_size x prompt_len` with `use_cache=True`;
- `decode`: repeated one-token forwards using the KV cache created by prefill.

In the script defaults, PyTorch prefill uses `--no-prefill_use_cache` and decode
uses `--decode_cache_setup synthetic`. This keeps prefill from retaining the full
prompt KV cache, and avoids running an OOM-prone full prefill just to create the
decode cache. Use `--prefill_use_cache --decode_cache_setup prefill` if you want
to time the exact generation setup path instead.

By default PyTorch variants benchmark the transformer backbone (`model.model`)
instead of `AutoModelForCausalLM` so the run does not materialize full
`batch x prompt_len x vocab` logits. Use `--torch_target causal_lm` only if you
explicitly want to include the LM head and full logits allocation.

vLLM does not expose the same direct forward boundary through the stable public
API, so the script records:

- `prefill_plus_1_decode_e2e`: `generate(max_tokens=1)`;
- `decode_estimated_per_token`: `(generate(max_tokens=N) - generate(max_tokens=1)) / (N - 1)`.

For paper numbers, prefer adding internal vLLM event timing inside the SVD plugin
once that code exists. The output schema can stay the same.

## Existing V1 Native Checkpoint

This workspace already has a V1 whitening-only checkpoint:

```text
outputs/wikitext2_ppl_trace/checkpoints/models_jeffwan_llama_7b_hf_whitening_only_keep0.8_calib-wikitext2_n256_seed3.pt
```

Use that for `native_svd` latency unless you intentionally want to regenerate a
different ratio, seed, sequence length, or calibration dataset.

## Optional: Build A V1 Native Checkpoint

The `--ratio` argument in `SVDLLM.py` is the compression ratio. Internally the
script converts it to the keep ratio used in checkpoint names, so `--ratio 0.2`
produces a `keep0.8` checkpoint.

```bash
python SVDLLM.py \
  --step 1 \
  --model models/jeffwan_llama_7b_hf \
  --ratio 0.2 \
  --whitening_nsamples 256 \
  --dataset wikitext2 \
  --seed 3 \
  --model_seq_len 2048 \
  --checkpoint_dtype bfloat16 \
  --save_path outputs/svdllm_v1_wikitext2 \
  --run_low_resource
```

## Example Commands

Native SVD:

```bash
python experiments/benchmark_latency.py \
  --variant native_svd \
  --model models/jeffwan_llama_7b_hf \
  --svd_model_path outputs/wikitext2_ppl_trace/checkpoints/models_jeffwan_llama_7b_hf_whitening_only_keep0.8_calib-wikitext2_n256_seed3.pt \
  --batch_sizes 1 4 16 64 \
  --prompt_len 2048 \
  --decode_tokens 32 \
  --dtype bfloat16 \
  --output_json outputs/latency/native_svd.json \
  --output_csv outputs/latency/native_svd.csv
```

PyTorch dense:

```bash
python experiments/benchmark_latency.py \
  --variant torch_dense \
  --model models/jeffwan_llama_7b_hf \
  --batch_sizes 1 4 16 64 \
  --prompt_len 2048 \
  --decode_tokens 32 \
  --dtype bfloat16 \
  --output_json outputs/latency/torch_dense.json \
  --output_csv outputs/latency/torch_dense.csv
```

vLLM dense:

```bash
python experiments/benchmark_latency.py \
  --variant vllm_dense \
  --model models/jeffwan_llama_7b_hf \
  --batch_sizes 1 4 16 64 \
  --prompt_len 2048 \
  --decode_tokens 32 \
  --dtype bfloat16 \
  --output_json outputs/latency/vllm_dense.json \
  --output_csv outputs/latency/vllm_dense.csv
```

Future fused plugin:

```bash
python experiments/benchmark_latency.py \
  --variant vllm_svd_fused \
  --model models/jeffwan_llama_7b_hf \
  --vllm_model /path/to/vllm-compatible-svd-model \
  --vllm_plugin svdllm_vllm_plugin \
  --vllm_extra_args 'trust_remote_code=true' \
  --batch_sizes 1 4 16 64 \
  --prompt_len 2048 \
  --decode_tokens 32 \
  --dtype bfloat16 \
  --output_json outputs/latency/vllm_svd_fused.json \
  --output_csv outputs/latency/vllm_svd_fused.csv
```
