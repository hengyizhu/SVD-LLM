import argparse
import gc
import json
import os
import sys
from pathlib import Path

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from component.whitened_svd import WhitenedSVDLinear
from utils.data_utils import get_calib_train_data
from utils.model_utils import find_layers, get_model_from_huggingface


def model_slug(model_name):
    return model_name.replace("/", "_").replace("-", "_")


def default_output_path(args):
    return (
        Path(args.output_dir)
        / "checkpoints"
        / (
            f"{model_slug(args.model)}_whitened_full_rank_svd"
            f"_calib-{args.calibration_dataset}_n{args.whitening_nsamples}_seed{args.seed}.pt"
        )
    )


def get_layers(model_name, model):
    if "opt" in model_name:
        return model.model.decoder.layers
    return model.model.layers


def move_embeddings_to_device(model_name, model, device):
    if "opt" in model_name:
        model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.to(device)
        model.model.decoder.final_layer_norm = model.model.decoder.final_layer_norm.to(device)
        model.model.decoder.embed_positions = model.model.decoder.embed_positions.to(device)
    else:
        model.model.embed_tokens = model.model.embed_tokens.to(device)
        model.model.norm = model.model.norm.to(device)


def move_embeddings_to_cpu(model_name, model):
    if "opt" in model_name:
        model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.cpu()
        model.model.decoder.final_layer_norm = model.model.decoder.final_layer_norm.cpu()
        model.model.decoder.embed_positions = model.model.decoder.embed_positions.cpu()
    else:
        model.model.embed_tokens = model.model.embed_tokens.cpu()
        model.model.norm = model.model.norm.cpu()


def get_submodule(root, name):
    module = root
    if not name:
        return module
    for part in name.split("."):
        module = getattr(module, part)
    return module


def set_submodule(root, name, value):
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], value)


def compute_cholesky(raw_scaling_diag_matrix, device):
    raw_scaling_diag_matrix = raw_scaling_diag_matrix.double().to(device)
    try:
        scaling_diag_matrix = torch.linalg.cholesky(raw_scaling_diag_matrix)
    except Exception:
        print("Warning: eigen scaling_diag_matrix is not positive!")
        eigenvalues = torch.linalg.eigvalsh(raw_scaling_diag_matrix)
        raw_scaling_diag_matrix += (-eigenvalues[0] + 1e-6) * torch.eye(
            raw_scaling_diag_matrix.shape[0], device=device
        )
        scaling_diag_matrix = torch.linalg.cholesky(raw_scaling_diag_matrix)
        del eigenvalues
    return scaling_diag_matrix


@torch.no_grad()
def make_full_rank_svd_linear(linear, scaling_diag_matrix, device, factor_dtype):
    in_features = linear.in_features
    out_features = linear.out_features
    rank = min(in_features, out_features)
    weight = linear.weight.detach().float().to(device)
    scaling_diag_matrix = scaling_diag_matrix.to(device)
    try:
        scaling_matrix_inv = torch.linalg.inv(scaling_diag_matrix)
    except Exception:
        print("Warning: scaling_diag_matrix is not full rank!")
        scaling_diag_matrix += 1e-6 * torch.eye(scaling_diag_matrix.shape[0], device=device)
        scaling_matrix_inv = torch.linalg.inv(scaling_diag_matrix)
    scaling_diag_matrix = scaling_diag_matrix.float()
    scaling_matrix_inv = scaling_matrix_inv.float()
    scaled_weight = torch.matmul(weight, scaling_diag_matrix)
    u, s, vh = torch.linalg.svd(scaled_weight, full_matrices=False)
    sqrt_s = torch.sqrt(s[:rank])
    u_weight = u[:, :rank] * sqrt_s.unsqueeze(0)
    v_weight = sqrt_s.unsqueeze(1) * torch.matmul(vh[:rank, :], scaling_matrix_inv)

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

    del weight, scaling_diag_matrix, scaling_matrix_inv, scaled_weight, u, s, vh, sqrt_s, u_weight, v_weight
    torch.cuda.empty_cache()
    return svd_linear


@torch.no_grad()
def build_whitened_full_rank_model(model_name, model, calib_loader, args):
    device = args.device
    factor_dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[args.factor_dtype]
    layers = get_layers(model_name, model)
    move_embeddings_to_device(model_name, model, device)
    layers[0] = layers[0].to(device)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (len(calib_loader), model.seqlen, model.config.hidden_size),
        dtype=dtype,
        device=device,
    )
    cache = {"i": 0, "attention_mask": None, "position_ids": None}

    class Catcher(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            if cache["attention_mask"] is None:
                cache["attention_mask"] = kwargs["attention_mask"].cpu()
                if "opt" not in model_name:
                    cache["position_ids"] = kwargs["position_ids"].cpu()
            else:
                cache["attention_mask"] = torch.cat(
                    (cache["attention_mask"], kwargs["attention_mask"].cpu()), dim=0
                )
                if "opt" not in model_name:
                    cache["position_ids"] = torch.cat(
                        (cache["position_ids"], kwargs["position_ids"].cpu()), dim=0
                    )
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in calib_loader:
        try:
            batch = {k: v.to(device) for k, v in batch.items()}
            model(**batch)
        except ValueError:
            pass
    layers[0] = layers[0].module
    layers[0] = layers[0].cpu()
    move_embeddings_to_cpu(model_name, model)
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    attention_masks = cache["attention_mask"]
    position_ids = cache["position_ids"] if "opt" not in model_name else None
    converted_modules = []

    print("Start layer-wise whitening and full-rank SVD replacement...")
    for layer_idx in tqdm(range(len(layers))):
        layer = layers[layer_idx].to(device)
        subset = find_layers(layer)

        def hook(module, input, output):
            inp = input[0].detach().float()
            if inp.dim() == 2:
                inp = inp.unsqueeze(0)
            adds = torch.matmul(inp.transpose(1, 2), inp)
            module.scaling_diag_matrix += torch.sum(adds, dim=0)
            del inp, adds, output
            torch.cuda.empty_cache()

        handles = []
        for name in subset:
            subset[name].scaling_diag_matrix = 0
            handles.append(subset[name].register_forward_hook(hook))
        for sample_idx in range(inps.shape[0]):
            if "opt" in model_name:
                outs[sample_idx] = layer(
                    inps[sample_idx].unsqueeze(0),
                    attention_mask=attention_masks[sample_idx].unsqueeze(0).to(device),
                )[0]
            else:
                outs[sample_idx] = layer(
                    inps[sample_idx].unsqueeze(0),
                    attention_mask=attention_masks[sample_idx].unsqueeze(0).to(device),
                    position_ids=position_ids[sample_idx].unsqueeze(0).to(device),
                )[0]
        for handle in handles:
            handle.remove()

        for name in list(subset.keys()):
            linear = get_submodule(layer, name)
            raw_scaling_diag_matrix = linear.scaling_diag_matrix
            scaling_diag_matrix = compute_cholesky(raw_scaling_diag_matrix, device)
            svd_linear = make_full_rank_svd_linear(
                linear=linear,
                scaling_diag_matrix=scaling_diag_matrix,
                device=device,
                factor_dtype=factor_dtype,
            )
            set_submodule(layer, name, svd_linear)
            module_name = f"model.layers.{layer_idx}.{name}" if "opt" not in model_name else f"model.decoder.layers.{layer_idx}.{name}"
            converted_modules.append(
                {
                    "module": module_name,
                    "in_features": linear.in_features,
                    "out_features": linear.out_features,
                    "full_rank": min(linear.in_features, linear.out_features),
                }
            )
            del raw_scaling_diag_matrix, scaling_diag_matrix, linear, svd_linear
            torch.cuda.empty_cache()

        layers[layer_idx] = layer.cpu()
        inps = outs
        del handles, subset, layer
        gc.collect()
        torch.cuda.empty_cache()
    return converted_modules


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/jeffwan_llama_7b_hf")
    parser.add_argument("--calibration_dataset", type=str, default="wikitext2")
    parser.add_argument("--whitening_nsamples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--model_seq_len", type=int, default=2048)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--factor_dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--output_dir", type=str, default="outputs/whitened_full_rank_svd")
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output_path = Path(args.output_path) if args.output_path else default_output_path(args)
    if output_path.exists() and not args.force:
        print(f"Using existing full-rank whitened checkpoint: {output_path}")
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model, tokenizer = get_model_from_huggingface(args.model)
    model.seqlen = args.model_seq_len
    model.config.use_cache = False
    model.eval()
    calib_loader = get_calib_train_data(
        args.calibration_dataset,
        tokenizer,
        args.whitening_nsamples,
        seqlen=args.model_seq_len,
        seed=args.seed,
    )
    converted_modules = build_whitened_full_rank_model(args.model, model, calib_loader, args)
    metadata = {
        "model": args.model,
        "calibration_dataset": args.calibration_dataset,
        "whitening_nsamples": args.whitening_nsamples,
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
    print(f"Wrote full-rank whitened SVD checkpoint: {output_path}")
    print(f"Wrote metadata: {metadata_path}")


if __name__ == "__main__":
    main()

