import argparse
import gc
import json
import math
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
            f"{model_slug(args.model)}_svdllm_v2_keep{1 - args.compression_ratio}"
            f"_calib-{args.calibration_dataset}_n{args.calibration_nsamples}_seed{args.seed}.pt"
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
    for part in name.split("."):
        module = getattr(module, part)
    return module


def set_submodule(root, name, value):
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], value)


def module_group(name):
    return name.split(".")[-1]


def module_global_name(model_name, layer_idx, name):
    if "opt" in model_name:
        return f"model.decoder.layers.{layer_idx}.{name}"
    return f"model.layers.{layer_idx}.{name}"


def base_rank(in_features, out_features, compression_ratio):
    keep_ratio = 1.0 - compression_ratio
    rank = int(out_features * in_features * keep_ratio / (out_features + in_features))
    return max(1, min(min(in_features, out_features), rank))


def allocated_rank(in_features, out_features, module_compression_ratio):
    keep_ratio = 1.0 - module_compression_ratio
    rank = int(out_features * in_features * keep_ratio / (out_features + in_features))
    return max(1, min(min(in_features, out_features), rank))


def covariance_from_input(inp):
    inp = inp.detach().float()
    if inp.dim() == 2:
        inp = inp.unsqueeze(0)
    return torch.sum(torch.matmul(inp.transpose(1, 2), inp), dim=0)


def stable_covariance_svd(covariance, eps, relative_eps):
    covariance = 0.5 * (covariance + covariance.transpose(0, 1))
    u_s, s_s, _ = torch.linalg.svd(covariance.float(), full_matrices=False)
    threshold = max(float(s_s.max().item()) * relative_eps, eps)
    s_s = torch.clamp(s_s, min=threshold)
    return u_s, s_s, threshold


@torch.no_grad()
def weighted_singular_values(linear, covariance, device, eps, relative_eps):
    weight = linear.weight.detach().float().to(device)
    u_s, s_s, threshold = stable_covariance_svd(covariance.to(device), eps, relative_eps)
    d_matrix = weight.matmul(u_s * torch.sqrt(s_s).unsqueeze(0))
    _, s_ws, _ = torch.linalg.svd(d_matrix, full_matrices=False)
    return s_ws.detach(), threshold


def theoretical_loss(singular_values, rank):
    if rank >= singular_values.numel():
        return 0.0
    tail = singular_values[rank:].double()
    return float(torch.sum(tail * tail).item())


def redundancy_score(loss, eps):
    # V2 uses an inverse log transform so lower theoretical loss gets a larger
    # compression score. Clamp above one to avoid unstable or negative logs.
    return 1.0 / max(math.log(max(loss, 1.0 + eps)), eps)


def allocate_heterogeneous_ranks(module_infos, compression_ratio, eps, min_compression, max_compression):
    by_group = {}
    for info in module_infos:
        by_group.setdefault(info["group"], []).append(info)

    for group_infos in by_group.values():
        scores = [redundancy_score(info["theoretical_loss"], eps) for info in group_infos]
        score_sum = sum(scores)
        if score_sum <= 0:
            scores = [1.0 for _ in group_infos]
            score_sum = float(len(group_infos))
        for info, score in zip(group_infos, scores):
            module_compression = len(group_infos) * compression_ratio * score / score_sum
            module_compression = min(max(module_compression, min_compression), max_compression)
            info["allocation_score"] = score
            info["allocated_compression_ratio"] = module_compression
            info["allocated_rank"] = allocated_rank(
                info["in_features"],
                info["out_features"],
                module_compression,
            )
    return module_infos


@torch.no_grad()
def make_v2_svd_linear(linear, covariance, rank, device, eps, relative_eps, diagnose=False):
    in_features = linear.in_features
    out_features = linear.out_features
    rank = max(1, min(rank, min(in_features, out_features)))

    target_dtype = linear.weight.dtype
    weight = linear.weight.detach().float().to(device)
    u_s, s_s, threshold = stable_covariance_svd(covariance.to(device), eps, relative_eps)
    sqrt_s = torch.sqrt(s_s)
    inv_sqrt_s = torch.rsqrt(s_s)

    d_matrix = weight.matmul(u_s * sqrt_s.unsqueeze(0))
    u_ws, s_ws, vh_ws = torch.linalg.svd(d_matrix, full_matrices=False)

    kept_s = s_ws[:rank]
    sqrt_kept_s = torch.sqrt(torch.clamp(kept_s, min=eps))
    u_weight = u_ws[:, :rank] * sqrt_kept_s.unsqueeze(0)
    right_transform = (vh_ws[:rank, :] * inv_sqrt_s.unsqueeze(0)).matmul(u_s.transpose(0, 1))
    v_weight = sqrt_kept_s.unsqueeze(1) * right_transform

    svd_linear = WhitenedSVDLinear(
        in_features=in_features,
        out_features=out_features,
        rank=rank,
        bias=linear.bias is not None,
    )
    # Keep the replacement module in the original layer dtype while building.
    # The whole checkpoint is cast once at save time via --checkpoint_dtype.
    svd_linear.u_proj.weight.data = u_weight.detach().cpu().to(target_dtype)
    svd_linear.v_proj.weight.data = v_weight.detach().cpu().to(target_dtype)
    if linear.bias is not None:
        svd_linear.u_proj.bias.data = linear.bias.detach().cpu().to(target_dtype)
    svd_linear.alpha.data = torch.ones(rank, dtype=torch.float32)
    svd_linear.alpha.requires_grad_(False)

    diagnostics = {
        "covariance_singular_threshold": threshold,
    }
    if diagnose:
        w_prime = u_weight.matmul(v_weight)
        original_norm = torch.linalg.norm(weight).item()
        reconstructed_norm = torch.linalg.norm(w_prime).item()
        diagnostics.update(
            {
                "original_weight_norm": original_norm,
                "reconstructed_weight_norm": reconstructed_norm,
                "norm_ratio": reconstructed_norm / max(original_norm, eps),
                "relative_weight_error": (
                    torch.linalg.norm(weight - w_prime).item() / max(original_norm, eps)
                ),
            }
        )
        del w_prime

    del weight, u_s, s_s, sqrt_s, inv_sqrt_s, d_matrix, u_ws, s_ws, vh_ws
    del kept_s, sqrt_kept_s, u_weight, right_transform, v_weight
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return svd_linear, diagnostics


@torch.no_grad()
def capture_layer_inputs(model_name, model, calib_loader, device):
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
                cache["attention_mask"] = torch.cat((cache["attention_mask"], kwargs["attention_mask"].cpu()), dim=0)
                if "opt" not in model_name:
                    cache["position_ids"] = torch.cat((cache["position_ids"], kwargs["position_ids"].cpu()), dim=0)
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
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return inps, cache["attention_mask"], cache["position_ids"]


@torch.no_grad()
def collect_v2_module_losses(model_name, model, inps, attention_masks, position_ids, args):
    layers = get_layers(model_name, model)
    outs = torch.zeros_like(inps)
    module_infos = []

    print("Start V2 loss scan for heterogeneous rank allocation...")
    for layer_idx in tqdm(range(len(layers))):
        layer = layers[layer_idx].to(args.device)
        subset = find_layers(layer)
        covariances = {name: torch.zeros((mod.in_features, mod.in_features), dtype=torch.float32, device=args.device) for name, mod in subset.items()}

        def make_hook(name):
            def hook(module, inputs, output):
                covariances[name] += covariance_from_input(inputs[0]).to(args.device)
                del output
            return hook

        handles = [subset[name].register_forward_hook(make_hook(name)) for name in subset]
        for sample_idx in range(inps.shape[0]):
            if "opt" in model_name:
                outs[sample_idx] = layer(
                    inps[sample_idx].unsqueeze(0),
                    attention_mask=attention_masks[sample_idx].unsqueeze(0).to(args.device),
                )[0]
            else:
                outs[sample_idx] = layer(
                    inps[sample_idx].unsqueeze(0),
                    attention_mask=attention_masks[sample_idx].unsqueeze(0).to(args.device),
                    position_ids=position_ids[sample_idx].unsqueeze(0).to(args.device),
                )[0]
        for handle in handles:
            handle.remove()

        for name, linear in subset.items():
            singular_values, covariance_threshold = weighted_singular_values(
                linear,
                covariances[name],
                args.device,
                args.eps,
                args.relative_eps,
            )
            base = base_rank(linear.in_features, linear.out_features, args.compression_ratio)
            loss = theoretical_loss(singular_values, base)
            module_infos.append(
                {
                    "module": module_global_name(model_name, layer_idx, name),
                    "local_name": name,
                    "layer_idx": layer_idx,
                    "group": module_group(name),
                    "in_features": linear.in_features,
                    "out_features": linear.out_features,
                    "full_rank": min(linear.in_features, linear.out_features),
                    "base_rank": base,
                    "base_compression_ratio": args.compression_ratio,
                    "theoretical_loss": loss,
                    "covariance_singular_threshold": covariance_threshold,
                }
            )
            del singular_values
        layers[layer_idx] = layer.cpu()
        inps, outs = outs, inps
        del layer, subset, covariances, handles
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return module_infos


@torch.no_grad()
def apply_v2_truncation(model_name, model, inps, attention_masks, position_ids, rank_map, args):
    layers = get_layers(model_name, model)
    outs = torch.zeros_like(inps)
    converted_modules = []

    print("Start V2 loss-optimized truncation without Cholesky...")
    for layer_idx in tqdm(range(len(layers))):
        layer = layers[layer_idx].to(args.device)
        subset = find_layers(layer)
        covariances = {name: torch.zeros((mod.in_features, mod.in_features), dtype=torch.float32, device=args.device) for name, mod in subset.items()}

        def make_hook(name):
            def hook(module, inputs, output):
                covariances[name] += covariance_from_input(inputs[0]).to(args.device)
                del output
            return hook

        handles = [subset[name].register_forward_hook(make_hook(name)) for name in subset]
        for sample_idx in range(inps.shape[0]):
            if "opt" in model_name:
                outs[sample_idx] = layer(
                    inps[sample_idx].unsqueeze(0),
                    attention_mask=attention_masks[sample_idx].unsqueeze(0).to(args.device),
                )[0]
            else:
                outs[sample_idx] = layer(
                    inps[sample_idx].unsqueeze(0),
                    attention_mask=attention_masks[sample_idx].unsqueeze(0).to(args.device),
                    position_ids=position_ids[sample_idx].unsqueeze(0).to(args.device),
                )[0]
        for handle in handles:
            handle.remove()

        for name in list(subset.keys()):
            linear = get_submodule(layer, name)
            global_name = module_global_name(model_name, layer_idx, name)
            rank = rank_map[global_name]["allocated_rank"]
            diagnose = len(converted_modules) < args.diagnostic_modules
            svd_linear, diagnostics = make_v2_svd_linear(
                linear=linear,
                covariance=covariances[name],
                rank=rank,
                device=args.device,
                eps=args.eps,
                relative_eps=args.relative_eps,
                diagnose=diagnose,
            )
            set_submodule(layer, name, svd_linear)
            converted_modules.append(
                {
                    "module": global_name,
                    "in_features": linear.in_features,
                    "out_features": linear.out_features,
                    "full_rank": min(linear.in_features, linear.out_features),
                    "rank": rank,
                    "allocated_compression_ratio": rank_map[global_name]["allocated_compression_ratio"],
                    "group": rank_map[global_name]["group"],
                    "diagnostics": diagnostics,
                }
            )
            del linear, svd_linear
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        layers[layer_idx] = layer.cpu()
        # Propagate the next layer inputs through the compressed layer, as V1's
        # low-resource pipeline does, so downstream covariances match the actual
        # partially compressed model.
        compressed_layer = layers[layer_idx].to(args.device)
        for sample_idx in range(inps.shape[0]):
            if "opt" in model_name:
                outs[sample_idx] = compressed_layer(
                    inps[sample_idx].unsqueeze(0),
                    attention_mask=attention_masks[sample_idx].unsqueeze(0).to(args.device),
                )[0]
            else:
                outs[sample_idx] = compressed_layer(
                    inps[sample_idx].unsqueeze(0),
                    attention_mask=attention_masks[sample_idx].unsqueeze(0).to(args.device),
                    position_ids=position_ids[sample_idx].unsqueeze(0).to(args.device),
                )[0]
        layers[layer_idx] = compressed_layer.cpu()
        inps, outs = outs, inps
        del compressed_layer, layer, subset, covariances, handles
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return converted_modules


def cast_model(model, dtype):
    if dtype == "auto":
        return model
    if dtype == "float32":
        return model.float()
    if dtype == "float16":
        return model.half()
    if dtype == "bfloat16":
        return model.to(torch.bfloat16)
    raise ValueError(f"Unknown dtype: {dtype}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/jeffwan_llama_7b_hf")
    parser.add_argument("--calibration_dataset", type=str, default="wikitext2")
    parser.add_argument("--calibration_nsamples", type=int, default=256)
    parser.add_argument("--compression_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--model_seq_len", type=int, default=2048)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--factor_dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16", help="Kept for run metadata; build-time factors follow the source layer dtype.")
    parser.add_argument("--checkpoint_dtype", choices=["auto", "float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--min_compression", type=float, default=0.0)
    parser.add_argument("--max_compression", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument(
        "--relative_eps",
        type=float,
        default=1e-7,
        help="Relative floor for covariance singular values before rsqrt: max(eps, max_singular_value * relative_eps).",
    )
    parser.add_argument(
        "--diagnostic_modules",
        type=int,
        default=8,
        help="Store W'/W norm diagnostics for the first N truncated matrices.",
    )
    parser.add_argument("--output_dir", type=str, default="outputs/svdllm_v2")
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output_path = Path(args.output_path) if args.output_path else default_output_path(args)
    if output_path.exists() and not args.force:
        print(f"Using existing SVD-LLM V2 checkpoint: {output_path}")
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model, tokenizer = get_model_from_huggingface(args.model)
    model.seqlen = args.model_seq_len
    model.config.use_cache = False
    model.eval()
    calib_loader = get_calib_train_data(
        args.calibration_dataset,
        tokenizer,
        args.calibration_nsamples,
        seqlen=args.model_seq_len,
        seed=args.seed,
    )

    first_inps, attention_masks, position_ids = capture_layer_inputs(args.model, model, calib_loader, args.device)
    module_infos = collect_v2_module_losses(
        args.model,
        model,
        first_inps.clone(),
        attention_masks,
        position_ids,
        args,
    )
    module_infos = allocate_heterogeneous_ranks(
        module_infos,
        args.compression_ratio,
        args.eps,
        args.min_compression,
        args.max_compression,
    )
    rank_map = {info["module"]: info for info in module_infos}
    converted_modules = apply_v2_truncation(
        args.model,
        model,
        first_inps,
        attention_masks,
        position_ids,
        rank_map,
        args,
    )

    metadata = {
        "model": args.model,
        "svd_type": "svdllm_v2_loss_optimized",
        "calibration_dataset": args.calibration_dataset,
        "calibration_nsamples": args.calibration_nsamples,
        "compression_ratio": args.compression_ratio,
        "keep_ratio": 1.0 - args.compression_ratio,
        "seed": args.seed,
        "model_seq_len": args.model_seq_len,
        "factor_dtype": args.factor_dtype,
        "checkpoint_dtype": args.checkpoint_dtype,
        "eps": args.eps,
        "relative_eps": args.relative_eps,
        "diagnostic_modules": args.diagnostic_modules,
        "allocation": module_infos,
        "converted_modules": converted_modules,
        "pipeline": "loss_scan_then_direct_truncation_no_lora",
    }
    model = cast_model(model.cpu(), args.checkpoint_dtype)
    torch.save({"model": model, "tokenizer": tokenizer, "metadata": metadata}, output_path)
    metadata_path = output_path.with_suffix(".metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Wrote SVD-LLM V2 checkpoint: {output_path}")
    print(f"Wrote metadata: {metadata_path}")


if __name__ == "__main__":
    main()
