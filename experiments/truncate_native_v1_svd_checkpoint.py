from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from component.svd_llama import SVD_LlamaAttention, SVD_LlamaMLP


def replace_linear(linear: nn.Linear, out_features: int, in_features: int) -> nn.Linear:
    new_linear = nn.Linear(
        in_features,
        out_features,
        bias=linear.bias is not None,
        dtype=linear.weight.dtype,
        device=linear.weight.device,
    )
    with torch.no_grad():
        new_linear.weight.copy_(linear.weight[:out_features, :in_features])
        if linear.bias is not None:
            new_linear.bias.copy_(linear.bias[:out_features])
    return new_linear


def attn_rank(config, target_ratio: float) -> int:
    return int(config.hidden_size * target_ratio / 2)


def mlp_rank(config, target_ratio: float) -> int:
    return int(config.intermediate_size * config.hidden_size * target_ratio / (config.intermediate_size + config.hidden_size))


def truncate_model(model: nn.Module, target_ratio: float) -> dict[str, int]:
    config = model.config
    target_attn_rank = attn_rank(config, target_ratio)
    target_mlp_rank = mlp_rank(config, target_ratio)
    num_attn = 0
    num_mlp = 0

    for module in model.modules():
        if isinstance(module, SVD_LlamaAttention):
            current_rank = module.q_v_proj.weight.shape[0]
            if target_attn_rank > current_rank:
                raise ValueError(
                    f"target attention rank {target_attn_rank} exceeds current rank {current_rank}"
                )
            module.ratio = target_ratio
            for prefix in ("q", "k", "v", "o"):
                u_name = f"{prefix}_u_proj"
                v_name = f"{prefix}_v_proj"
                u_proj = getattr(module, u_name)
                v_proj = getattr(module, v_name)
                setattr(
                    module,
                    u_name,
                    replace_linear(u_proj, u_proj.out_features, target_attn_rank),
                )
                setattr(
                    module,
                    v_name,
                    replace_linear(v_proj, target_attn_rank, v_proj.in_features),
                )
            num_attn += 1
        elif isinstance(module, SVD_LlamaMLP):
            current_rank = module.gate_v_proj.weight.shape[0]
            if target_mlp_rank > current_rank:
                raise ValueError(
                    f"target MLP rank {target_mlp_rank} exceeds current rank {current_rank}"
                )
            module.ratio = target_ratio
            for prefix in ("gate", "down", "up"):
                u_name = f"{prefix}_u_proj"
                v_name = f"{prefix}_v_proj"
                u_proj = getattr(module, u_name)
                v_proj = getattr(module, v_name)
                setattr(
                    module,
                    u_name,
                    replace_linear(u_proj, u_proj.out_features, target_mlp_rank),
                )
                setattr(
                    module,
                    v_name,
                    replace_linear(v_proj, target_mlp_rank, v_proj.in_features),
                )
            num_mlp += 1

    return {
        "target_attn_rank": target_attn_rank,
        "target_mlp_rank": target_mlp_rank,
        "num_attention_modules": num_attn,
        "num_mlp_modules": num_mlp,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_checkpoint", required=True)
    parser.add_argument("--output_checkpoint", required=True)
    parser.add_argument("--target_keep_ratio", type=float, required=True)
    args = parser.parse_args()

    payload = torch.load(args.input_checkpoint, weights_only=False, map_location="cpu")
    model = payload["model"]
    metadata = truncate_model(model, args.target_keep_ratio)
    metadata.update(
        {
            "input_checkpoint": args.input_checkpoint,
            "output_checkpoint": args.output_checkpoint,
            "target_keep_ratio": args.target_keep_ratio,
        }
    )

    output_path = Path(args.output_checkpoint)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    with open(output_path.with_suffix(".metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
