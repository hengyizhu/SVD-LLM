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


def densify_single_projections(
    state_dict: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    skipped: set[str] = set()

    for name in list(state_dict):
        if name.endswith(".self_attn.o_u_proj.weight"):
            prefix = name.removesuffix(".o_u_proj.weight")
            u_name = f"{prefix}.o_u_proj.weight"
            v_name = f"{prefix}.o_v_proj.weight"
            dense_name = f"{prefix}.o_proj.weight"
            u = state_dict[u_name].to(device=device, non_blocking=True)
            v = state_dict[v_name].to(device=device, non_blocking=True)
            out[dense_name] = (u @ v).detach().cpu()
            del u, v
            skipped.update({u_name, v_name})
        elif name.endswith(".mlp.down_u_proj.weight"):
            prefix = name.removesuffix(".down_u_proj.weight")
            u_name = f"{prefix}.down_u_proj.weight"
            v_name = f"{prefix}.down_v_proj.weight"
            dense_name = f"{prefix}.down_proj.weight"
            u = state_dict[u_name].to(device=device, non_blocking=True)
            v = state_dict[v_name].to(device=device, non_blocking=True)
            out[dense_name] = (u @ v).detach().cpu()
            del u, v
            skipped.update({u_name, v_name})

    for name, tensor in state_dict.items():
        if name not in skipped:
            out[name] = tensor.detach().cpu()

    return {name: tensor.contiguous() for name, tensor in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    state_dict = torch.load(
        input_dir / "pytorch_model.bin",
        map_location="cpu",
        weights_only=True,
    )
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    densified = densify_single_projections(state_dict, device=device)
    torch.save(densified, output_dir / "pytorch_model.bin")

    config = AutoConfig.from_pretrained(input_dir, trust_remote_code=True)
    config.svdllm_dense_single_projections = True
    config.save_pretrained(output_dir)
    copy_tokenizer_files(input_dir, output_dir)

    metadata = {
        "source_dir": str(input_dir),
        "num_input_tensors": len(state_dict),
        "num_output_tensors": len(densified),
        "dense_single_projections": True,
    }
    with open(output_dir / "densify_single_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
