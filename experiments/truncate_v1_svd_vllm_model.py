import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import AutoConfig


TOKENIZER_FILE_PATTERNS = [
    "tokenizer.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "generation_config.json",
]


def copy_tokenizer_files(input_dir: Path, output_dir: Path) -> None:
    for pattern in TOKENIZER_FILE_PATTERNS:
        src = input_dir / pattern
        if src.exists():
            shutil.copy2(src, output_dir / src.name)


def infer_current_ratio(state_dict: dict[str, torch.Tensor]) -> float:
    q_v = state_dict["model.layers.0.self_attn.q_v_proj.weight"]
    return 2.0 * q_v.shape[0] / q_v.shape[1]


def truncate_state_dict(
    state_dict: dict[str, torch.Tensor],
    ratio_scale: float,
) -> dict[str, torch.Tensor]:
    out = {}
    for name, tensor in state_dict.items():
        if name.endswith("_u_proj.weight"):
            new_rank = max(1, int(tensor.shape[1] * ratio_scale))
            out[name] = tensor[:, :new_rank].detach().cpu().contiguous()
        elif name.endswith("_v_proj.weight"):
            new_rank = max(1, int(tensor.shape[0] * ratio_scale))
            out[name] = tensor[:new_rank, :].detach().cpu().contiguous()
        else:
            out[name] = tensor.detach().cpu().contiguous()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--target_ratio",
        type=float,
        required=True,
        help="Target SVD ratio used by the SVDLlama vLLM plugin, e.g. 0.6.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    state_dict = torch.load(
        input_dir / "pytorch_model.bin",
        map_location="cpu",
        weights_only=True,
    )
    current_ratio = infer_current_ratio(state_dict)
    ratio_scale = args.target_ratio / current_ratio
    if not (0 < ratio_scale <= 1):
        raise ValueError(
            f"target_ratio must be in (0, current_ratio]. "
            f"Got target={args.target_ratio}, current={current_ratio}."
        )

    truncated = truncate_state_dict(state_dict, ratio_scale)
    torch.save(truncated, output_dir / "pytorch_model.bin")

    config = AutoConfig.from_pretrained(input_dir, trust_remote_code=True)
    config.svdllm_ratio = float(args.target_ratio)
    config.save_pretrained(output_dir)
    copy_tokenizer_files(input_dir, output_dir)

    metadata = {
        "source_dir": str(input_dir),
        "current_ratio": current_ratio,
        "target_ratio": float(args.target_ratio),
        "ratio_scale": ratio_scale,
        "num_tensors": len(truncated),
    }
    with open(output_dir / "truncate_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
