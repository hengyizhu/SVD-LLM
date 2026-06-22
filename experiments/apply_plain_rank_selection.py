import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from component.whitened_svd import WhitenedSVDLinear


def model_slug(model_name):
    return model_name.replace("/", "_").replace("-", "_")


def select_modules(model, target_modules):
    modules = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, WhitenedSVDLinear)
    }
    if target_modules == "all":
        return modules
    patterns = [pattern.strip() for pattern in target_modules.split(",") if pattern.strip()]
    return {
        name: module
        for name, module in modules.items()
        if any(pattern in name for pattern in patterns)
    }


def set_submodule(root, name, value):
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], value)


def rank_cutoff(module, compression_ratio):
    keep_ratio = 1.0 - compression_ratio
    cutoff = int(module.out_features * module.in_features * keep_ratio / (module.out_features + module.in_features))
    return max(0, min(module.rank, cutoff))


def load_task_gradients(path, task):
    with open(path) as f:
        payload = json.load(f)
    for result in payload.get("results", []):
        if result.get("task") == task:
            return result.get("modules", {})
    raise ValueError(f"Task {task} not found in gradient JSON: {path}")


@torch.no_grad()
def make_truncated_module(module, keep_indices):
    rank = len(keep_indices)
    truncated = WhitenedSVDLinear(
        in_features=module.in_features,
        out_features=module.out_features,
        rank=rank,
        bias=module.u_proj.bias is not None,
    )
    if rank > 0:
        idx = torch.tensor(keep_indices, dtype=torch.long)
        truncated.u_proj.weight.data = module.u_proj.weight.detach().cpu()[:, idx].clone()
        truncated.v_proj.weight.data = module.v_proj.weight.detach().cpu()[idx, :].clone()
    else:
        truncated.u_proj.weight.data = module.u_proj.weight.detach().cpu()[:, :0].clone()
        truncated.v_proj.weight.data = module.v_proj.weight.detach().cpu()[:0, :].clone()
    if module.u_proj.bias is not None:
        truncated.u_proj.bias.data = module.u_proj.bias.detach().cpu().clone()
    truncated.alpha.data = torch.ones(rank, dtype=torch.float32)
    truncated.alpha.requires_grad_(False)
    return truncated


@torch.no_grad()
def apply_rank_selection(model, modules, args):
    gradient_by_module = None
    if args.selection == "gradient":
        if not args.gradient_json or not args.gradient_task:
            raise ValueError("--selection gradient requires --gradient_json and --gradient_task")
        gradient_by_module = load_task_gradients(args.gradient_json, args.gradient_task)

    manifest = []
    for name, module in modules.items():
        cutoff = rank_cutoff(module, args.compression_ratio)
        if args.selection == "static":
            keep_indices = list(range(cutoff))
        else:
            grads = gradient_by_module.get(name)
            if grads is None:
                raise ValueError(f"No gradients for module {name} in task {args.gradient_task}")
            grad_tensor = torch.tensor(grads, dtype=torch.float64)
            keep_indices = torch.topk(grad_tensor, k=cutoff).indices.tolist() if cutoff > 0 else []
            keep_indices = sorted(keep_indices)
        set_submodule(model, name, make_truncated_module(module, keep_indices))
        manifest.append(
            {
                "module": name,
                "rank": module.rank,
                "rank_cutoff": cutoff,
                "selection": args.selection,
                "gradient_task": args.gradient_task if args.selection == "gradient" else None,
                "kept_ranks": keep_indices,
            }
        )
    return manifest


def default_output_path(args, checkpoint_metadata):
    model_name = checkpoint_metadata.get("model", "model")
    if args.selection == "static":
        stem = f"{model_slug(model_name)}_plain_svd_static_keep{1 - args.compression_ratio}_seed{args.seed}.pt"
    else:
        stem = (
            f"{model_slug(model_name)}_plain_svd_gradtopk-{args.gradient_task}"
            f"_keep{1 - args.compression_ratio}_seed{args.seed}.pt"
        )
    return Path(args.output_dir) / "checkpoints" / stem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--selection", choices=["static", "gradient"], required=True)
    parser.add_argument("--gradient_json", type=str, default=None)
    parser.add_argument("--gradient_task", type=str, default=None)
    parser.add_argument("--target_modules", type=str, default="all")
    parser.add_argument("--compression_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--output_dir", type=str, default="outputs/plain_svd_rank_experiment")
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    payload = torch.load(args.model_path, weights_only=False, map_location="cpu")
    model = payload["model"]
    tokenizer = payload["tokenizer"]
    checkpoint_metadata = payload.get("metadata", {})
    output_path = Path(args.output_path) if args.output_path else default_output_path(args, checkpoint_metadata)
    if output_path.exists() and not args.force:
        print(f"Using existing selected-rank checkpoint: {output_path}")
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)

    modules = select_modules(model, args.target_modules)
    if not modules:
        raise ValueError(f"No SVD modules matched: {args.target_modules}")
    rank_manifest = apply_rank_selection(model, modules, args)
    metadata = {
        **checkpoint_metadata,
        "svd_type": "plain_selected_rank",
        "source_model_path": args.model_path,
        "selection": args.selection,
        "gradient_json": args.gradient_json,
        "gradient_task": args.gradient_task,
        "target_modules": args.target_modules,
        "compression_ratio": args.compression_ratio,
        "keep_ratio": 1.0 - args.compression_ratio,
        "seed": args.seed,
        "rank_selection": rank_manifest,
    }
    torch.save({"model": model.cpu(), "tokenizer": tokenizer, "metadata": metadata}, output_path)
    metadata_path = output_path.with_suffix(".metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Wrote selected-rank checkpoint: {output_path}")
    print(f"Wrote metadata: {metadata_path}")


if __name__ == "__main__":
    main()
