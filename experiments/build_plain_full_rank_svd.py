import argparse
import gc
import json
import sys
from pathlib import Path

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from component.whitened_svd import WhitenedSVDLinear
from utils.model_utils import find_layers, get_model_from_huggingface


def model_slug(model_name):
    return model_name.replace("/", "_").replace("-", "_")


def default_output_path(args):
    return (
        Path(args.output_dir)
        / "checkpoints"
        / f"{model_slug(args.model)}_plain_full_rank_svd_seed{args.seed}.pt"
    )


def get_layers(model_name, model):
    if "opt" in model_name:
        return model.model.decoder.layers
    return model.model.layers


def get_submodule(root, name):
    module = root
    for part in name.split("."):
        module = getattr(module, part)
    return module


def set_submodule(root, name, value):
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], value)


@torch.no_grad()
def make_plain_full_rank_svd_linear(linear, device, factor_dtype):
    in_features = linear.in_features
    out_features = linear.out_features
    rank = min(in_features, out_features)
    weight = linear.weight.detach().float().to(device)
    u, s, vh = torch.linalg.svd(weight, full_matrices=False)
    sqrt_s = torch.sqrt(s[:rank])

    u_weight = u[:, :rank] * sqrt_s.unsqueeze(0)
    v_weight = sqrt_s.unsqueeze(1) * vh[:rank, :]

    svd_linear = WhitenedSVDLinear(
        in_features=in_features,
        out_features=out_features,
        rank=rank,
        bias=linear.bias is not None,
    )
    svd_linear.u_proj.weight.data = u_weight.detach().cpu().to(factor_dtype)
    svd_linear.v_proj.weight.data = v_weight.detach().cpu().to(factor_dtype)
    if linear.bias is not None:
        svd_linear.u_proj.bias.data = linear.bias.detach().cpu().to(factor_dtype)
    svd_linear.alpha.data = torch.ones(rank, dtype=torch.float32)
    svd_linear.alpha.requires_grad_(False)

    del weight, u, s, vh, sqrt_s, u_weight, v_weight
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return svd_linear


@torch.no_grad()
def build_plain_full_rank_model(model_name, model, args):
    device = args.device
    factor_dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.factor_dtype]
    layers = get_layers(model_name, model)
    converted_modules = []

    print("Start layer-wise plain full-rank SVD replacement...")
    for layer_idx in tqdm(range(len(layers))):
        layer = layers[layer_idx].to(device)
        subset = find_layers(layer)
        for name in list(subset.keys()):
            linear = get_submodule(layer, name)
            svd_linear = make_plain_full_rank_svd_linear(
                linear=linear,
                device=device,
                factor_dtype=factor_dtype,
            )
            set_submodule(layer, name, svd_linear)
            if "opt" in model_name:
                module_name = f"model.decoder.layers.{layer_idx}.{name}"
            else:
                module_name = f"model.layers.{layer_idx}.{name}"
            converted_modules.append(
                {
                    "module": module_name,
                    "in_features": linear.in_features,
                    "out_features": linear.out_features,
                    "full_rank": min(linear.in_features, linear.out_features),
                }
            )
            del linear, svd_linear
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        layers[layer_idx] = layer.cpu()
        del subset, layer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return converted_modules


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/jeffwan_llama_7b_hf")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--model_seq_len", type=int, default=2048)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--factor_dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--output_dir", type=str, default="outputs/plain_svd_rank_experiment")
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output_path = Path(args.output_path) if args.output_path else default_output_path(args)
    if output_path.exists() and not args.force:
        print(f"Using existing plain full-rank SVD checkpoint: {output_path}")
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    model, tokenizer = get_model_from_huggingface(args.model)
    model.seqlen = args.model_seq_len
    model.config.use_cache = False
    model.eval()
    converted_modules = build_plain_full_rank_model(args.model, model, args)
    metadata = {
        "model": args.model,
        "svd_type": "plain_full_rank",
        "seed": args.seed,
        "model_seq_len": args.model_seq_len,
        "factor_dtype": args.factor_dtype,
        "converted_modules": converted_modules,
    }
    model = model.cpu()
    torch.save({"model": model, "tokenizer": tokenizer, "metadata": metadata}, output_path)
    metadata_path = output_path.with_suffix(".metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Wrote plain full-rank SVD checkpoint: {output_path}")
    print(f"Wrote metadata: {metadata_path}")


if __name__ == "__main__":
    main()
