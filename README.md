<p align="center">
<img src="figures/logo.png" width="30%"> <br>
</p>

<div align="center">
<h1>SVD-LLM: Singular Value Decomposition for Large Language Model Compression</h1>
  <div align="center">
  <a href="https://opensource.org/licenses/Apache-2.0">
    <img alt="License: Apache 2.0" src="https://img.shields.io/badge/License-Apache%202.0-4E94CE.svg">
  </a>
  <a href="https://pytorch.org/">
    <img src="https://img.shields.io/badge/PyTorch-%3E=v2.0.1-EE4C2C.svg?style=flat-square" alt="PyTorch>=v1.7.1">
  </a>
    <a href="https://huggingface.co/docs/transformers/v4.35.2/en/index">
    <img src="https://img.shields.io/badge/transformers-v4.35.2-0B952C.svg?style=flat-square" alt="transformers==v4.35.2">
  </a>
  <a href="https://github.com/facebookresearch/llama">
    <img src="https://img.shields.io/badge/LLMs-LLaMA-FFB000.svg?style=flat-square" alt="LLaMA">
  </a>
  <a href="https://github.com/facebookresearch/llama">
    <img src="https://img.shields.io/badge/LLMs-Llama2-FAB093.svg?style=flat-square" alt="Llama-2">
  </a>
  <a href="https://huggingface.co/mistralai/Mistral-7B-v0.1">
    <img src="https://img.shields.io/badge/LLMs-Mistral-8A2BE2.svg?style=flat-square" alt="mistral">
  </a>
  <a href="https://huggingface.co/facebook/opt-6.7b">
    <img src="https://img.shields.io/badge/LLMs-OPT-ADD8E6.svg?style=flat-square" alt="opt">
  </a>
</div>
</div>

## Introduction
  
> **[SVD-LLM: Truncation-aware Singular Value Decomposition for Large Language Model Compression](https://openreview.net/forum?id=LNYIUouhdt&referrer=%5BAuthor%20Console%5D(%2Fgroup%3Fid%3DICLR.cc%2F2025%2FConference%2FAuthors%23your-submissions))**
> 
> *Xin Wang<sup>1</sup>, Yu Zheng<sup>2</sup>, Zhongwei Wan<sup>1</sup>, Mi Zhang<sup>1</sup>*   
> *<sup>1</sup>The Ohio State University, <sup>2</sup>Michigan State University*
> 
> International Conference on Learning Representations (ICLR) 2025


> **[SVD-LLM V2: Optimizing Singular Value Truncation for Large Language Model Compression](https://arxiv.org/abs/2503.12340)**
> 
> *Xin Wang, Samiul Alam, Zhongwei Wan, Hui Shen, Mi Zhang*  
> *The Ohio State University*
> 
> Annual Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics (NAACL) 2025


## Quick Start

### Installation
Please keep the version of the transformers package exactly equal to 4.35.2 since the svd-compressed version of LLM has a slight change of model structure (in the `component/.` folder).
Create and set up a conda environment with python version 3.9 (newer versions break some dependencies)
```
conda create -n compress python=3.9
conda activate compress
```
Clone and navigate to the repository
```
git clone https://github.com/AIoT-MLSys-Lab/SVD-LLM.git
```
Install requirements.txt
```
pip install -r requirements.txt
```

For the calibration-transfer experiments in this fork, install PyTorch before
the rest of the requirements. On a machine with a CUDA 13.0 driver/toolkit and
Python 3.9, the official CUDA 13.0 PyTorch wheels are not available, so use the
CUDA 12.8 runtime wheel. The CUDA runtime is bundled in the wheel and works with
a sufficiently new NVIDIA driver:
```
conda activate svdllm
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

If you recreate the environment with Python >= 3.10, you may instead use the
official CUDA 13.0 wheel family:
```
pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 \
  --index-url https://download.pytorch.org/whl/cu130
```

### Quick Example
```
bash compress_llama.sh
```
This script would compress the LLaMA-7B model under 20\% compression ratio and automatically run the evaluation code, including both perplexity and efficiency of the compressed model.

    
## Step-by-Step Instructions of SVD-LLM
    
### 1. Truncation-Aware Data Whitening + SVD Compression
Under the low compression ratio (recommended ratio <= 0.3), we first run the data whitening of the LLM and saved the weight along with the whitening information.
```
python SVDLLM.py \
--step 1  \
--ratio COMPRESSION_RATIO \
--model HUGGINGFACE_MODEL_REPO \
--whitening_nsamples WHITENING_SAMPLE_NUMBER \
--dataset WHITENING_DATASET \
--seed SAMPLING_SEED \
--model_seq_len MODEL_SEQ_LEN \
--save_path WHITENING_INFO_SAVING_PATH
```

<!-- To compress LLM with larger size, or to run the compression under the resource-constraint platform, we can add `--run_low_resource` to the command. -->


### 2. Parameter Update with Sequential Low-rank Approximation
We first update the compressed weight matrix U and then V with LoRA fine-tuning.
```
python LoRA.py \
--prune_model COMPRESSED_MODEL_PATH \
--data_path yahma/alpaca-cleaned \
--output_dir LORA_OUTPUT_PATH  \
--lora_r 8 \
--num_epochs 2 \
--learning_rate 1e-4 \
--batch_size 64
```

### 3. SVD-LLM + GPTQ
SVD-LLM can also be integrated with quantization methods to achieve a better compression. Here is the example of how to integrate SVD-LLM (20% compression ratio) with GPTQ-4bit to compress LLaMA-7B
```
bash svdllm_gptq.sh
```

### 4. Evaluation
- Perplexity Evaluation:
```
python SVDLLM.py \
--step 4 \
--model_path COMPRESSD_MODEL_SAVING_PATH  \
```
We use the same c4 dataset as in [SparseGPT](https://github.com/IST-DASLab/sparsegpt). Since the original dowload link is invalid, please directly download it from this [link](https://drive.google.com/drive/folders/123Id1MkZVsKySGy_sMO4RgiJKrtPcvUp?usp=sharing) and add the two json files under the `utils/.` folder.
- Efficiency Evaluation:
```
python SVDLLM.py \
--step 5 \
--model_path COMPRESSD_MODEL_SAVING_PATH  \
```

### 5. Calibration-Transfer Matrix Experiment

This fork adds a large-scale calibration-transfer workflow. It compresses one
model per calibration dataset, evaluates PPL datasets with the original
SVD-LLM token-level 2048-block perplexity protocol, evaluates accuracy datasets
with `lm-evaluation-harness`, and plots one heatmap where every cell is relative
performance drop in percent.

Calibration datasets:
```
wikitext2,ptb,c4,openbookqa,arc_easy,arc_challenge,winogrande,hellaswag,piqa,mathqa
```

Evaluation protocols:
```
wikitext2 -> original token PPL
ptb -> original token PPL
c4 -> original token PPL
openbookqa -> openbookqa
arc_easy -> arc_easy
arc_challenge -> arc_challenge
winogrande -> winogrande
hellaswag -> hellaswag
piqa -> piqa_parquet
mathqa -> mathqa_parquet
```
With `datasets>=4`, several old dataset scripts are no longer loadable. This
repository uses parquet-compatible local harness tasks for `ptb`, `c4`, `piqa`,
and `mathqa` where needed; PPL reporting itself follows the original project
token PPL code path rather than lm-eval's `word_perplexity`.

Run a small smoke test first:
```
python experiments/run_calib_matrix.py \
  --model facebook/opt-125m \
  --calibration_datasets wikitext2 \
  --eval_datasets wikitext2,openbookqa \
  --whitening_nsamples 2 \
  --model_seq_len 512 \
  --eval_limit 2 \
  --output_dir outputs/debug_matrix
```

Run the full experiment:
```
python experiments/run_calib_matrix.py \
  --model jeffwan/llama-7b-hf \
  --ratio 0.2 \
  --whitening_nsamples 256 \
  --seed 3 \
  --model_seq_len 2048 \
  --checkpoint_dtype bfloat16 \
  --delete_checkpoint_after_eval \
  --output_dir outputs/calib_matrix
```

Plot the paper figure:
```
python plotting/plot_calib_heatmap.py \
  --results_dir outputs/calib_matrix/results \
  --output_dir outputs/calib_matrix/figures
```

C4 calibration first tries the local SparseGPT-style files
`utils/c4-train.json` and `utils/c4-validation.json`; if they are absent, it
streams the first `allenai/c4` English shard through Hugging Face datasets.

### 6. WikiText-2 PPL Spike Trace

This experiment records per-window WikiText-2 PPL for the dense model and the
compressed model, then plots a square local zoom around the window where the
compressed model spikes most relative to dense.

Run a small OPT smoke trace:
```
python experiments/run_wikitext2_ppl_trace.py \
  --model models/facebook_opt_125m \
  --ratio 0.2 \
  --whitening_nsamples 2 \
  --model_seq_len 512 \
  --max_windows 8 \
  --checkpoint_dtype bfloat16 \
  --delete_compressed_after_trace \
  --output_dir outputs/debug_opt125m_ppl_trace

python plotting/plot_ppl_spike.py \
  --trace_json outputs/debug_opt125m_ppl_trace/wikitext2_ppl_trace.json \
  --output_dir outputs/debug_opt125m_ppl_trace/figures \
  --figsize 3.2
```

Run the 7B trace after the model is downloaded:
```
python experiments/run_wikitext2_ppl_trace.py \
  --model models/jeffwan_llama_7b_hf \
  --ratio 0.2 \
  --whitening_nsamples 256 \
  --seed 3 \
  --model_seq_len 2048 \
  --checkpoint_dtype bfloat16 \
  --delete_compressed_after_trace \
  --output_dir outputs/wikitext2_ppl_trace

python plotting/plot_ppl_spike.py \
  --trace_json outputs/wikitext2_ppl_trace/wikitext2_ppl_trace.json \
  --output_dir outputs/wikitext2_ppl_trace/figures \
  --figsize 3.2
```

### 7. Whitened Full-Rank Rank-Gradient Probe

This experiment first builds a WikiText-2 calibrated, whitened SVD model with
full rank kept for every transformer linear layer. It then backpropagates PIQA
and MathQA losses through differentiable rank gates and records every matrix's
`|dL / d rank_gate|`. Plotting can choose any matrix after the sweep finishes.

Run a small OPT smoke build and probe:
```
python experiments/build_whitened_full_rank_svd.py \
  --model models/facebook_opt_125m \
  --calibration_dataset wikitext2 \
  --whitening_nsamples 2 \
  --model_seq_len 512 \
  --output_dir outputs/debug_opt125m_whitened_full_rank

python experiments/run_whitened_rank_gradient_sweep.py \
  --model_path outputs/debug_opt125m_whitened_full_rank/checkpoints/models_facebook_opt_125m_whitened_full_rank_svd_calib-wikitext2_n2_seed3.pt \
  --target_modules model.decoder.layers.6.fc2 \
  --tasks piqa,mathqa \
  --samples_per_task 2 \
  --model_seq_len 512 \
  --output_dir outputs/debug_opt125m_whitened_rank_probe

python plotting/plot_rank_gradient_probe.py \
  --input_json outputs/debug_opt125m_whitened_rank_probe/whitened_rank_gradient_sweep.json \
  --module model.decoder.layers.6.fc2 \
  --output_dir outputs/debug_opt125m_whitened_rank_probe/figures \
  --figsize 3.2
```

Build the 7B full-rank whitened checkpoint:
```
python experiments/build_whitened_full_rank_svd.py \
  --model models/jeffwan_llama_7b_hf \
  --calibration_dataset wikitext2 \
  --whitening_nsamples 256 \
  --seed 3 \
  --model_seq_len 2048 \
  --factor_dtype bfloat16 \
  --output_dir outputs/whitened_full_rank_svd
```

Then sweep gradients for all matrices, or replace `all` with a comma-separated
list of module names/substrings:
```
python experiments/run_whitened_rank_gradient_sweep.py \
  --model_path outputs/whitened_full_rank_svd/checkpoints/models_jeffwan_llama_7b_hf_whitened_full_rank_svd_calib-wikitext2_n256_seed3.pt \
  --target_modules all \
  --tasks piqa,mathqa \
  --samples_per_task 32 \
  --model_seq_len 512 \
  --compression_ratio 0.2 \
  --model_dtype bfloat16 \
  --output_dir outputs/whitened_rank_gradient_sweep

python plotting/plot_rank_gradient_probe.py \
  --input_json outputs/whitened_rank_gradient_sweep/whitened_rank_gradient_sweep.json \
  --module model.layers.16.mlp.down_proj \
  --output_dir outputs/whitened_rank_gradient_sweep/figures \
  --figsize 3.2
```

The older dense-weight probe remains available for quick ablations:
```
python experiments/run_rank_gradient_probe.py \
  --model models/facebook_opt_125m \
  --target_module model.decoder.layers.6.fc2 \
  --tasks piqa,mathqa \
  --samples_per_task 2 \
  --model_seq_len 512 \
  --compression_ratio 0.2 \
  --output_dir outputs/debug_opt125m_rank_probe
```

### 8. Plain SVD Rank-Selection Experiment

This ablation removes calibration whitening entirely. It first rewrites every
transformer linear layer as an ordinary full-rank SVD factorization, then
evaluates two 20% compression settings:

- `plain_static`: keep the leading ranks up to the normal SVD-LLM parameter
  budget, i.e. 80% retained parameters / about 0.4 rank for square matrices.
- `plain_gradtopk_<dataset>`: for each evaluation dataset, keep the same number
  of ranks per matrix, but select ranks by that dataset's average absolute
  rank-gate gradient. By default, each gradient-selected checkpoint is evaluated
  only on its own source dataset; pass `--gradtopk_eval_scope all` to run every
  selected checkpoint on the full evaluation suite.

Run a small smoke test:
```
python experiments/run_plain_svd_rank_experiment.py \
  --model models/facebook_opt_125m \
  --eval_datasets wikitext2,openbookqa \
  --gradient_tasks wikitext2,openbookqa \
  --model_seq_len 512 \
  --gradient_seq_len 512 \
  --samples_per_task 2 \
  --eval_limit 2 \
  --output_dir outputs/debug_plain_svd_rank_experiment
```

Run the LLaMA-7B experiment over the calibration-matrix dataset set:
```
python experiments/run_plain_svd_rank_experiment.py \
  --model models/jeffwan_llama_7b_hf \
  --compression_ratio 0.2 \
  --seed 3 \
  --model_seq_len 2048 \
  --gradient_seq_len 512 \
  --samples_per_task 32 \
  --factor_dtype bfloat16 \
  --gradient_dtype bfloat16 \
  --eval_dtype float32 \
  --delete_checkpoints_after_eval \
  --output_dir outputs/plain_svd_rank_experiment
```

Main outputs:
```
outputs/plain_svd_rank_experiment/gradients/plain_rank_gradient_sweep.json
outputs/plain_svd_rank_experiment/results/eval_plain_static.json
outputs/plain_svd_rank_experiment/results/eval_plain_gradtopk_<dataset>.json
outputs/plain_svd_rank_experiment/manifest.csv
```

### 9. SVD-LLM V2 Loss-Optimized Truncation

This fork also includes a separate V2-style builder so the V1 scripts remain
unchanged. V2 first scans each transformer linear matrix to estimate its
weighted truncation loss, allocates heterogeneous per-matrix compression ratios
within each matrix type group, and then performs loss-optimized truncation using
the covariance SVD route instead of Cholesky. No LoRA or sequential parameter
update is run.

Run a small smoke test:
```
python experiments/run_svdllm_v2_wikitext2_eval.py \
  --model models/facebook_opt_125m \
  --calibration_nsamples 2 \
  --model_seq_len 512 \
  --eval_limit 2 \
  --output_dir outputs/debug_svdllm_v2_wikitext2
```

Run the LLaMA-7B WikiText-2-calibrated V2 experiment:
```
python experiments/run_svdllm_v2_wikitext2_eval.py \
  --model models/jeffwan_llama_7b_hf \
  --compression_ratio 0.2 \
  --calibration_nsamples 256 \
  --seed 3 \
  --model_seq_len 2048 \
  --factor_dtype bfloat16 \
  --checkpoint_dtype bfloat16 \
  --eval_dtype float32 \
  --output_dir outputs/svdllm_v2_wikitext2
```

Main outputs:
```
outputs/svdllm_v2_wikitext2/checkpoints/*_svdllm_v2_keep0.8_calib-wikitext2_n256_seed3.pt
outputs/svdllm_v2_wikitext2/results/eval_svdllm_v2_wikitext2.json
outputs/svdllm_v2_wikitext2/results/eval_svdllm_v2_wikitext2.csv
```
## Citation
If you find this work useful, please cite
```
@inproceedings{wang2025svdllm,
  title={{SVD}-{LLM}: Truncation-aware Singular Value Decomposition for Large Language Model Compression},
  author={Xin Wang and Yu Zheng and Zhongwei Wan and Mi Zhang},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025},
  url={https://openreview.net/forum?id=LNYIUouhdt}
}
```
