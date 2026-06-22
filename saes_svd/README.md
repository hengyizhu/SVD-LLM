# SAES-SVD reproduction

This folder implements the core method from:

Hu et al. 2026, "SAES-SVD: Self-Adaptive Suppression of Accumulated and Local Errors for SVD-Based LLM Compression".

The implementation follows the paper's three algorithm blocks:

- Streaming second-order statistics: collect `H = XX^T` and `Delta = (X_fp - X)X^T` layer by layer without storing all linear inputs.
- CEALC: compress each `nn.Linear` with `G(beta) = W(H + beta Delta)H^{-1/2}` and a rank-constrained SVD.
- ACES: choose `beta` automatically with the fixed-subspace first-order approximation of the retained-energy objective.

## Usage

```bash
python saes_svd/run_saes_svd.py \
  --model jeffwan/llama-7b-hf \
  --dataset wikitext2 \
  --nsamples 128 \
  --model_seq_len 2048 \
  --ratio 0.2 \
  --device cuda:0 \
  --factor_dtype float16 \
  --checkpoint_dtype float16 \
  --output_dir saes_svd_outputs
```

By default `--beta` and `--alpha` are unset, so ACES selects a layer-specific beta. To run the CEALC fixed-weight ablation, pass either `--beta` or `--alpha`.

The saved checkpoint uses the same dictionary style as the original SVD-LLM code:

```python
{"model": model, "tokenizer": tokenizer, "metadata": metadata}
```

You can evaluate the output with the repository's existing evaluator path:

```bash
python SVDLLM.py \
  --step 4 \
  --model jeffwan/llama-7b-hf \
  --model_path saes_svd_outputs/<checkpoint>.pt \
  --DEV cuda:0
```
