import gc
import math
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import torch
from torch import nn
from tqdm import tqdm

from utils.model_utils import find_layers

from .layers import SAESSVDLinear


@dataclass
class SAESConfig:
    ratio: float = 0.2
    ridge: float = 1e-5
    beta: Optional[float] = None
    alpha: Optional[float] = None
    beta_min: float = 0.0
    beta_max: float = 1.0
    beta_cap: float = 0.99
    beta_shrink: float = 1.0
    aces_objective: str = "ratio"
    factor_dtype: torch.dtype = torch.float16
    verbose: bool = True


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


def low_rank_from_ratio(linear: nn.Linear, ratio: float) -> int:
    rank = int(linear.in_features * linear.out_features * ratio / (linear.in_features + linear.out_features))
    return max(1, min(rank, linear.in_features, linear.out_features))


def _flatten_linear_input(inp: torch.Tensor) -> torch.Tensor:
    if inp.dim() == 2:
        return inp.float()
    return inp.reshape(-1, inp.shape[-1]).float()


def _stable_cholesky(matrix: torch.Tensor, ridge: float) -> torch.Tensor:
    eye = torch.eye(matrix.shape[0], device=matrix.device, dtype=matrix.dtype)
    damped = matrix + ridge * eye
    try:
        return torch.linalg.cholesky(damped)
    except RuntimeError:
        eig_min = torch.linalg.eigvalsh(damped)[0]
        jitter = (-eig_min + ridge).clamp_min(ridge)
        return torch.linalg.cholesky(damped + jitter * eye)


def _project_complement(x: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    left = u @ (u.transpose(0, 1) @ x)
    right = (x @ v) @ v.transpose(0, 1)
    both = u @ ((u.transpose(0, 1) @ x @ v) @ v.transpose(0, 1))
    return x - left - right + both


def _inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.sum(a * b)


def _real_quadratic_roots(a: float, b: float, c: float):
    eps = 1e-12
    if abs(a) < eps:
        if abs(b) < eps:
            return []
        return [-c / b]
    disc = b * b - 4.0 * a * c
    if disc < -eps:
        return []
    disc = max(0.0, disc)
    root = math.sqrt(disc)
    return [(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)]


@torch.no_grad()
def aces_beta_select(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    delta: torch.Tensor,
    rank: int,
    ridge: float = 1e-5,
    beta_min: float = 0.0,
    beta_max: float = 1.0,
    beta_cap: float = 0.99,
    shrink: float = 1.0,
    objective: str = "ratio",
) -> float:
    """Algorithm 3 from SAES-SVD: closed-form beta selection with one SVD of S."""

    if objective not in {"ratio", "energy"}:
        raise ValueError(f"Unknown ACES objective: {objective}")

    weight = weight.float()
    hessian = hessian.float()
    delta = delta.float()
    chol = _stable_cholesky(hessian, ridge)
    chol_inv_t = torch.linalg.inv(chol).transpose(0, 1)
    s_mat = weight @ hessian @ chol_inv_t
    d_mat = weight @ delta @ chol_inv_t

    u, _, vh = torch.linalg.svd(s_mat, full_matrices=False)
    u_r = u[:, :rank]
    v_r = vh[:rank, :].transpose(0, 1)
    s_perp = _project_complement(s_mat, u_r, v_r)
    d_perp = _project_complement(d_mat, u_r, v_r)

    a = float(_inner(s_perp, s_perp).item())
    b = float(_inner(s_perp, d_perp).item())
    c = float(_inner(d_perp, d_perp).item())
    total_a = float(_inner(s_mat, s_mat).item())
    total_b = float(_inner(s_mat, d_mat).item())
    total_c = float(_inner(d_mat, d_mat).item())

    candidates = [beta_min, beta_max]
    if objective == "ratio":
        candidates.extend(
            _real_quadratic_roots(
                c * total_b - b * total_c,
                c * total_a - a * total_c,
                b * total_a - a * total_b,
            )
        )
    else:
        if abs(c) > 1e-12:
            candidates.append(-b / c)

    scored = []
    for beta in candidates:
        if not math.isfinite(beta):
            continue
        beta = min(max(beta, beta_min), beta_max)
        beta = shrink * min(beta, beta_cap)
        numerator = a + 2.0 * b * beta + c * beta * beta
        if objective == "ratio":
            denominator = total_a + 2.0 * total_b * beta + total_c * beta * beta
            score = numerator / max(denominator, 1e-12)
        else:
            score = numerator
        scored.append((score, beta))

    if not scored:
        return 0.0
    return min(scored, key=lambda item: item[0])[1]


@torch.no_grad()
def compress_linear_cealc(
    linear: nn.Linear,
    hessian: torch.Tensor,
    delta: torch.Tensor,
    config: SAESConfig,
    device,
) -> Tuple[SAESSVDLinear, float]:
    """Algorithm 2 from SAES-SVD for one nn.Linear."""

    rank = low_rank_from_ratio(linear, config.ratio)
    weight = linear.weight.detach().float().to(device)
    hessian = hessian.float().to(device)
    delta = delta.float().to(device)

    if config.beta is not None:
        beta = config.beta
    elif config.alpha is not None:
        beta = config.alpha / (1.0 + config.alpha)
    else:
        beta = aces_beta_select(
            weight=weight,
            hessian=hessian,
            delta=delta,
            rank=rank,
            ridge=config.ridge,
            beta_min=config.beta_min,
            beta_max=config.beta_max,
            beta_cap=config.beta_cap,
            shrink=config.beta_shrink,
            objective=config.aces_objective,
        )

    chol = _stable_cholesky(hessian, config.ridge)
    chol_inv = torch.linalg.inv(chol).float()
    chol_inv_t = chol_inv.transpose(0, 1)
    target = weight @ (hessian + beta * delta) @ chol_inv_t

    u, s, vh = torch.linalg.svd(target, full_matrices=False)
    sqrt_s = torch.sqrt(s[:rank])
    u_weight = u[:, :rank] * sqrt_s.unsqueeze(0)
    v_weight = sqrt_s.unsqueeze(1) * (vh[:rank, :] @ chol_inv)

    svd_linear = SAESSVDLinear(
        in_features=linear.in_features,
        out_features=linear.out_features,
        rank=rank,
        bias=linear.bias is not None,
    )
    svd_linear.u_proj.weight.data = u_weight.detach().cpu().to(config.factor_dtype)
    svd_linear.v_proj.weight.data = v_weight.detach().cpu().to(config.factor_dtype)
    if linear.bias is not None:
        svd_linear.u_proj.bias.data = linear.bias.detach().cpu().to(config.factor_dtype)

    del weight, hessian, delta, chol, chol_inv, chol_inv_t, target, u, s, vh, sqrt_s, u_weight, v_weight
    torch.cuda.empty_cache()
    return svd_linear, float(beta)


def _run_layer(layer, hidden_states, attention_mask, position_ids, model_name, device):
    if "opt" in model_name:
        return layer(hidden_states, attention_mask=attention_mask.to(device))[0]
    return layer(
        hidden_states,
        attention_mask=attention_mask.to(device),
        position_ids=position_ids.to(device),
    )[0]


@torch.no_grad()
def _capture_first_layer_inputs(model_name, model, calib_loader, device):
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

    class Catcher(nn.Module):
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
    layers[0] = layers[0].module.cpu()
    move_embeddings_to_cpu(model_name, model)
    torch.cuda.empty_cache()
    return inps, cache["attention_mask"], cache["position_ids"]


def _make_input_capture_hook(cache: Dict[str, torch.Tensor], name: str):
    def hook(_, inputs, __):
        cache[name] = _flatten_linear_input(inputs[0].detach())

    return hook


def _update_stats(stats, compressed_inputs, fp_inputs):
    for name, x in compressed_inputs.items():
        x_fp = fp_inputs[name]
        if name not in stats:
            din = x.shape[1]
            stats[name] = {
                "hessian": torch.zeros((din, din), dtype=torch.float32, device=x.device),
                "delta": torch.zeros((din, din), dtype=torch.float32, device=x.device),
                "count": 0,
            }
        item = stats[name]
        x_t = x.transpose(0, 1).contiguous()
        x_fp_t = x_fp.transpose(0, 1).contiguous()
        old_count = item["count"]
        new_count = old_count + x_t.shape[1]
        gamma = old_count / new_count if new_count else 0.0
        scale = math.sqrt(2.0 / new_count)
        item["hessian"].mul_(gamma).add_((scale * x_t) @ (scale * x_t).transpose(0, 1))
        item["delta"].mul_(gamma).add_(((scale * x_fp_t) - (scale * x_t)) @ (scale * x_t).transpose(0, 1))
        item["count"] = new_count


@torch.no_grad()
def compress_model_saes_svd(model_name, model, calib_loader: Iterable, config: SAESConfig, device):
    """Layer-wise SAES-SVD compression for decoder-only HF models."""

    use_cache = getattr(model.config, "use_cache", False)
    model.config.use_cache = False
    layers = get_layers(model_name, model)
    inps, attention_masks, position_ids = _capture_first_layer_inputs(model_name, model, calib_loader, device)
    fp_inps = inps.clone()
    compressed_modules = []

    iterator = tqdm(range(len(layers)), desc="SAES-SVD layers") if config.verbose else range(len(layers))
    for layer_idx in iterator:
        layer = layers[layer_idx].to(device)
        subset = find_layers(layer)
        names = list(subset.keys())
        stats = {}
        fp_outs = torch.zeros_like(fp_inps)

        handles = []
        current_cache = {}
        for name in names:
            handles.append(get_submodule(layer, name).register_forward_hook(_make_input_capture_hook(current_cache, name)))
        for sample_idx in range(inps.shape[0]):
            current_cache.clear()
            _run_layer(
                layer,
                inps[sample_idx].unsqueeze(0),
                attention_masks[sample_idx].unsqueeze(0),
                None if position_ids is None else position_ids[sample_idx].unsqueeze(0),
                model_name,
                device,
            )
            compressed_inputs = dict(current_cache)
            current_cache.clear()
            fp_outs[sample_idx] = _run_layer(
                layer,
                fp_inps[sample_idx].unsqueeze(0),
                attention_masks[sample_idx].unsqueeze(0),
                None if position_ids is None else position_ids[sample_idx].unsqueeze(0),
                model_name,
                device,
            )
            _update_stats(stats, compressed_inputs, dict(current_cache))
        for handle in handles:
            handle.remove()

        layer_metadata = []
        for name in names:
            linear = get_submodule(layer, name)
            svd_linear, beta = compress_linear_cealc(
                linear=linear,
                hessian=stats[name]["hessian"],
                delta=stats[name]["delta"],
                config=config,
                device=device,
            )
            set_submodule(layer, name, svd_linear.to(device))
            layer_metadata.append(
                {
                    "name": name,
                    "rank": svd_linear.rank,
                    "beta": beta,
                    "alpha": beta / max(1.0 - beta, 1e-12),
                    "in_features": svd_linear.in_features,
                    "out_features": svd_linear.out_features,
                    "samples": stats[name]["count"],
                }
            )

        compressed_outs = torch.zeros_like(inps)
        for sample_idx in range(inps.shape[0]):
            compressed_outs[sample_idx] = _run_layer(
                layer,
                inps[sample_idx].unsqueeze(0),
                attention_masks[sample_idx].unsqueeze(0),
                None if position_ids is None else position_ids[sample_idx].unsqueeze(0),
                model_name,
                device,
            )

        layers[layer_idx] = layer.cpu()
        inps = compressed_outs
        fp_inps = fp_outs
        compressed_modules.append({"layer": layer_idx, "modules": layer_metadata})
        del layer, subset, stats, compressed_outs, fp_outs
        gc.collect()
        torch.cuda.empty_cache()

    model.config.use_cache = use_cache
    return compressed_modules
