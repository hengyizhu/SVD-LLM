from __future__ import annotations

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


ATTN_SUFFIXES = (
    ".q_v_proj.weight",
    ".k_v_proj.weight",
    ".v_v_proj.weight",
    ".o_v_proj.weight",
    ".q_u_proj.weight",
    ".k_u_proj.weight",
    ".v_u_proj.weight",
    ".o_u_proj.weight",
)
MLP_SUFFIXES = (
    ".gate_v_proj.weight",
    ".up_v_proj.weight",
    ".down_v_proj.weight",
    ".gate_u_proj.weight",
    ".up_u_proj.weight",
    ".down_u_proj.weight",
)


def copy_tokenizer_files(input_dir: Path, output_dir: Path) -> None:
    for pattern in TOKENIZER_FILE_PATTERNS:
        src = input_dir / pattern
        if src.exists():
            shutil.copy2(src, output_dir / src.name)


def resize_rank(tensor: torch.Tensor, new_rank: int, rank_dim: int) -> torch.Tensor:
    old_rank = tensor.shape[rank_dim]
    if old_rank == new_rank:
        return tensor.detach().cpu().contiguous()
    if old_rank > new_rank:
        index = [slice(None)] * tensor.ndim
        index[rank_dim] = slice(0, new_rank)
        return tensor[tuple(index)].detach().cpu().contiguous()

    shape = list(tensor.shape)
    shape[rank_dim] = new_rank
    out = torch.zeros(shape, dtype=tensor.dtype)
    index = [slice(None)] * tensor.ndim
    index[rank_dim] = slice(0, old_rank)
    out[tuple(index)].copy_(tensor.detach().cpu())
    return out.contiguous()


def rank_dim_for_name(name: str) -> int | None:
    if name.endswith("_v_proj.weight"):
        return 0
    if name.endswith("_u_proj.weight"):
        return 1
    return None


def align_state_dict(
    state_dict: dict[str, torch.Tensor],
    attn_rank: int,
    mlp_rank: int,
) -> dict[str, torch.Tensor]:
    out = {}
    for name, tensor in state_dict.items():
        rank_dim = rank_dim_for_name(name)
        if rank_dim is None:
            out[name] = tensor.detach().cpu().contiguous()
        elif name.endswith(ATTN_SUFFIXES):
            out[name] = resize_rank(tensor, attn_rank, rank_dim)
        elif name.endswith(MLP_SUFFIXES):
            out[name] = resize_rank(tensor, mlp_rank, rank_dim)
        else:
            out[name] = tensor.detach().cpu().contiguous()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--attn_rank", type=int, required=True)
    parser.add_argument("--mlp_rank", type=int, required=True)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    state_dict = torch.load(
        input_dir / "pytorch_model.bin",
        map_location="cpu",
        weights_only=True,
    )
    aligned = align_state_dict(state_dict, args.attn_rank, args.mlp_rank)
    torch.save(aligned, output_dir / "pytorch_model.bin")

    config = AutoConfig.from_pretrained(input_dir, trust_remote_code=True)
    config.svdllm_attn_rank = int(args.attn_rank)
    config.svdllm_mlp_rank = int(args.mlp_rank)
    config.save_pretrained(output_dir)
    copy_tokenizer_files(input_dir, output_dir)

    metadata = {
        "source_dir": str(input_dir),
        "attn_rank": int(args.attn_rank),
        "mlp_rank": int(args.mlp_rank),
        "num_tensors": len(aligned),
    }
    with open(output_dir / "rank_alignment_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
