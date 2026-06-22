import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from transformers import AutoConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))


TOKENIZER_FILE_PATTERNS = [
    "tokenizer.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "generation_config.json",
]


def infer_svd_ratio(model):
    for module in model.modules():
        ratio = getattr(module, "ratio", None)
        if ratio is not None:
            return float(ratio)
    raise ValueError(
        "Could not infer SVD ratio from checkpoint modules. "
        "Pass --svd_ratio explicitly."
    )


def filter_state_dict(state_dict):
    filtered = {}
    for name, tensor in state_dict.items():
        if "rotary_emb.inv_freq" in name:
            continue
        if "rotary_emb.cos_cached" in name or "rotary_emb.sin_cached" in name:
            continue
        filtered[name] = tensor.detach().cpu().contiguous()
    return filtered


def copy_tokenizer_files(base_model, output_dir):
    base = Path(base_model)
    if not base.exists():
        return
    for pattern in TOKENIZER_FILE_PATTERNS:
        src = base / pattern
        if src.exists():
            shutil.copy2(src, output_dir / src.name)


def save_config(base_model, output_dir, svd_ratio):
    config = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
    config.architectures = ["SVDLlamaForCausalLM"]
    config.svdllm_ratio = float(svd_ratio)
    config.svdllm_format = "v1_whitening_only"
    config.save_pretrained(output_dir)

    # Make the SVD metadata easy to inspect without loading transformers.
    metadata = {
        "architectures": config.architectures,
        "svdllm_ratio": float(svd_ratio),
        "svdllm_format": "v1_whitening_only",
    }
    with open(output_dir / "svdllm_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--base_model", type=str, default="models/jeffwan_llama_7b_hf")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--svd_ratio", type=float, default=None)
    parser.add_argument(
        "--format",
        choices=["bin", "safetensors"],
        default="bin",
        help="Weight file format. Use bin to avoid requiring safetensors in the SVD-LLM env.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = torch.load(args.model_path, map_location="cpu", weights_only=False)
    model = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    tokenizer = payload.get("tokenizer") if isinstance(payload, dict) else None
    svd_ratio = args.svd_ratio if args.svd_ratio is not None else infer_svd_ratio(model)

    save_config(args.base_model, output_dir, svd_ratio)
    copy_tokenizer_files(args.base_model, output_dir)
    if tokenizer is not None:
        try:
            tokenizer.save_pretrained(output_dir)
        except Exception as exc:
            print(f"Warning: tokenizer.save_pretrained failed: {exc}")

    state_dict = filter_state_dict(model.state_dict())
    if args.format == "safetensors":
        from safetensors.torch import save_file

        save_file(state_dict, output_dir / "model.safetensors")
    else:
        torch.save(state_dict, output_dir / "pytorch_model.bin")

    print(f"Wrote vLLM SVD-LLM v1 model directory: {output_dir}")
    print(f"SVD ratio: {svd_ratio}")
    print(f"Num tensors: {len(state_dict)}")


if __name__ == "__main__":
    main()
