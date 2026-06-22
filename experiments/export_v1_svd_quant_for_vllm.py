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


def copy_tokenizer_files(base_model: str, output_dir: Path) -> None:
    base = Path(base_model)
    if not base.exists():
        return
    for pattern in TOKENIZER_FILE_PATTERNS:
        src = base / pattern
        if src.exists():
            shutil.copy2(src, output_dir / src.name)


def blockdiag_u(*weights: torch.Tensor) -> torch.Tensor:
    out_size = sum(w.shape[0] for w in weights)
    rank_size = sum(w.shape[1] for w in weights)
    out = weights[0].new_zeros((out_size, rank_size))
    out_offset = 0
    rank_offset = 0
    for weight in weights:
        out_next = out_offset + weight.shape[0]
        rank_next = rank_offset + weight.shape[1]
        out[out_offset:out_next, rank_offset:rank_next].copy_(weight)
        out_offset = out_next
        rank_offset = rank_next
    return out


def export_quant_state_dict(svd_state_dict: dict[str, torch.Tensor]):
    out: dict[str, torch.Tensor] = {}
    rank_map: dict[str, int] = {}

    for name, tensor in svd_state_dict.items():
        if "rotary_emb.inv_freq" in name:
            continue
        if "rotary_emb.cos_cached" in name or "rotary_emb.sin_cached" in name:
            continue
        if any(
            part in name
            for part in (
                "_u_proj.weight",
                "_v_proj.weight",
                "gate_u_proj.weight",
                "gate_v_proj.weight",
                "up_u_proj.weight",
                "up_v_proj.weight",
                "down_u_proj.weight",
                "down_v_proj.weight",
            )
        ):
            continue
        out[name] = tensor.detach().cpu().contiguous()

    layer_ids = sorted(
        {
            int(name.split(".")[2])
            for name in svd_state_dict
            if name.startswith("model.layers.")
        }
    )

    for layer_id in layer_ids:
        prefix = f"model.layers.{layer_id}"
        attn = f"{prefix}.self_attn"
        mlp = f"{prefix}.mlp"

        q_u = svd_state_dict[f"{attn}.q_u_proj.weight"].detach().cpu().contiguous()
        q_v = svd_state_dict[f"{attn}.q_v_proj.weight"].detach().cpu().contiguous()
        k_u = svd_state_dict[f"{attn}.k_u_proj.weight"].detach().cpu().contiguous()
        k_v = svd_state_dict[f"{attn}.k_v_proj.weight"].detach().cpu().contiguous()
        v_u = svd_state_dict[f"{attn}.v_u_proj.weight"].detach().cpu().contiguous()
        v_v = svd_state_dict[f"{attn}.v_v_proj.weight"].detach().cpu().contiguous()

        out[f"{attn}.qkv_proj.svd_v"] = torch.cat([q_v, k_v, v_v], dim=0)
        out[f"{attn}.qkv_proj.svd_u"] = blockdiag_u(q_u, k_u, v_u)
        rank_map[f"{attn}.qkv_proj"] = out[f"{attn}.qkv_proj.svd_v"].shape[0]

        o_u = svd_state_dict[f"{attn}.o_u_proj.weight"].detach().cpu().contiguous()
        o_v = svd_state_dict[f"{attn}.o_v_proj.weight"].detach().cpu().contiguous()
        out[f"{attn}.o_proj.svd_v"] = o_v
        out[f"{attn}.o_proj.svd_u"] = o_u
        rank_map[f"{attn}.o_proj"] = o_v.shape[0]

        gate_u = svd_state_dict[f"{mlp}.gate_u_proj.weight"].detach().cpu().contiguous()
        gate_v = svd_state_dict[f"{mlp}.gate_v_proj.weight"].detach().cpu().contiguous()
        up_u = svd_state_dict[f"{mlp}.up_u_proj.weight"].detach().cpu().contiguous()
        up_v = svd_state_dict[f"{mlp}.up_v_proj.weight"].detach().cpu().contiguous()
        out[f"{mlp}.gate_up_proj.svd_v"] = torch.cat([gate_v, up_v], dim=0)
        out[f"{mlp}.gate_up_proj.svd_u"] = blockdiag_u(gate_u, up_u)
        rank_map[f"{mlp}.gate_up_proj"] = out[f"{mlp}.gate_up_proj.svd_v"].shape[0]

        down_u = svd_state_dict[f"{mlp}.down_u_proj.weight"].detach().cpu().contiguous()
        down_v = svd_state_dict[f"{mlp}.down_v_proj.weight"].detach().cpu().contiguous()
        out[f"{mlp}.down_proj.svd_v"] = down_v
        out[f"{mlp}.down_proj.svd_u"] = down_u
        rank_map[f"{mlp}.down_proj"] = down_v.shape[0]

    return out, rank_map


def save_config(
    base_model: str,
    output_dir: Path,
    quant_config: dict | None = None,
) -> None:
    config = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
    config.architectures = ["LlamaForCausalLM"]
    config.quantization_config = quant_config or {"quant_method": "svd"}
    config.save_pretrained(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_model_dir", type=str, required=True)
    parser.add_argument("--base_model", type=str, default="models/jeffwan_llama_7b_hf")
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    input_model_dir = Path(args.input_model_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    svd_state_dict = torch.load(
        input_model_dir / "pytorch_model.bin",
        map_location="cpu",
        weights_only=True,
    )
    state_dict, rank_map = export_quant_state_dict(svd_state_dict)
    torch.save(state_dict, output_dir / "pytorch_model.bin")

    quant_config = {
        "quant_method": "svd",
        "rank_map": rank_map,
        "modules_to_not_convert": [],
    }
    save_config(args.base_model, output_dir, quant_config=quant_config)
    copy_tokenizer_files(args.base_model, output_dir)

    with open(output_dir / "svd_config.json", "w") as f:
        json.dump(quant_config, f, indent=2, sort_keys=True)

    print(f"Wrote vLLM SVD quant-method model directory: {output_dir}")
    print(f"Num tensors: {len(state_dict)}")
    print(f"Num rank_map entries: {len(rank_map)}")


if __name__ == "__main__":
    main()
