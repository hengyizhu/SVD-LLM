import argparse
import csv
import gc
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from component.whitened_svd import WhitenedSVDLinear


TASK_DISPLAY = {
    "wikitext2": "WikiText-2",
    "piqa": "PIQA",
    "mathqa": "MathQA",
}

TASK_DEFAULT_SPLIT = {
    "wikitext2": "test",
    "piqa": "validation",
    "mathqa": "test",
}


def parse_mathqa_choices(doc):
    return [
        choice[4:].rstrip(" ,")
        for choice in re.findall(r"[abcd] \) .*?, |e \) .*?$", doc["options"])
    ]


def resolve_split(task, split):
    if split != "auto":
        return split
    if task not in TASK_DEFAULT_SPLIT:
        raise ValueError(f"No default split configured for task: {task}")
    return TASK_DEFAULT_SPLIT[task]


def load_wikitext2_examples(tokenizer, split, max_samples, max_length, seed):
    data = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(line for line in data["text"] if line and line.strip())
    token_ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    if token_ids.numel() < max_length:
        return [{"input_ids": token_ids.tolist()}]
    starts = list(range(0, token_ids.numel() - max_length + 1, max_length))
    if len(starts) > max_samples:
        generator = torch.Generator()
        generator.manual_seed(seed)
        perm = torch.randperm(len(starts), generator=generator).tolist()
        starts = sorted(starts[idx] for idx in perm[:max_samples])
    examples = []
    for start in starts[:max_samples]:
        chunk = token_ids[start : start + max_length]
        if chunk.numel() == max_length:
            examples.append({"input_ids": chunk.tolist()})
    return examples


def load_task_examples(task, split, max_samples, seed):
    split = resolve_split(task, split)
    if task == "wikitext2":
        raise ValueError(
            "wikitext2 requires tokenizer/max_length-aware loading; "
            "call load_task_examples_with_tokenizer instead."
        )
    if task == "piqa":
        data = load_dataset("baber/piqa", split=split)
        data = data.shuffle(seed=seed)
        examples = []
        for doc in data.select(range(min(max_samples, len(data)))):
            choices = [doc["sol1"], doc["sol2"]]
            label = int(doc["label"])
            examples.append(
                {
                    "context": f"Question: {doc['goal']}\nAnswer:",
                    "answer": choices[label],
                }
            )
        return examples
    if task == "mathqa":
        data = load_dataset("swiss-ai/math_qa", split=split)
        data = data.shuffle(seed=seed)
        label_to_idx = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4}
        examples = []
        idx = 0
        while len(examples) < max_samples and idx < len(data):
            doc = data[idx]
            idx += 1
            choices = parse_mathqa_choices(doc)
            target = label_to_idx.get(doc["correct"])
            if target is None or target >= len(choices):
                continue
            examples.append(
                {
                    "context": f"Question: {doc['Problem']}\nAnswer:",
                    "answer": choices[target],
                }
            )
        return examples
    raise ValueError(f"Unsupported task: {task}")


def load_task_examples_with_tokenizer(task, split, max_samples, seed, tokenizer, max_length):
    split = resolve_split(task, split)
    if task == "wikitext2":
        return load_wikitext2_examples(
            tokenizer=tokenizer,
            split=split,
            max_samples=max_samples,
            max_length=max_length,
            seed=seed,
        )
    return load_task_examples(task, split, max_samples, seed)


def encode_example(tokenizer, context, answer, max_length, device):
    context_ids = tokenizer(context, return_tensors="pt").input_ids[0]
    answer_ids = tokenizer(
        " " + answer.strip(),
        add_special_tokens=False,
        return_tensors="pt",
    ).input_ids[0]
    if answer_ids.numel() == 0:
        return None, None
    if answer_ids.numel() + 1 > max_length:
        answer_ids = answer_ids[-(max_length - 1) :]
    available_context = max_length - answer_ids.numel()
    context_ids = context_ids[-available_context:]
    input_ids = torch.cat([context_ids, answer_ids], dim=0).unsqueeze(0).to(device)
    labels = input_ids.clone()
    labels[:, : context_ids.numel()] = -100
    return input_ids, labels


def continuation_loss(model, input_ids, labels):
    logits = model(input_ids, use_cache=False).logits
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="mean",
    )


def select_modules(model, target_modules):
    modules = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, WhitenedSVDLinear)
    }
    if target_modules == "all":
        return modules

    selected = {}
    patterns = [pattern.strip() for pattern in target_modules.split(",") if pattern.strip()]
    for name, module in modules.items():
        if any(pattern in name or re.fullmatch(pattern, name) for pattern in patterns):
            selected[name] = module
    if not selected:
        raise ValueError(f"No WhitenedSVDLinear modules matched: {target_modules}")
    return selected


def prepare_alpha_parameters(model, selected_modules):
    model.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, WhitenedSVDLinear):
            module.alpha.data = module.alpha.detach().float()
            module.alpha.requires_grad_(False)
    for module in selected_modules.values():
        module.alpha.requires_grad_(True)


def collect_task_gradients(model, tokenizer, selected_modules, task, args):
    split = resolve_split(task, args.split)
    examples = load_task_examples_with_tokenizer(
        task,
        split,
        args.samples_per_task,
        args.seed,
        tokenizer,
        args.model_seq_len,
    )
    grad_sums = {
        name: torch.zeros(module.rank, dtype=torch.float64)
        for name, module in selected_modules.items()
    }
    losses = []
    used = 0
    for example in tqdm(examples, desc=f"{task} whitened rank gradients"):
        if task == "wikitext2":
            input_ids = torch.tensor(example["input_ids"], dtype=torch.long, device=args.device).unsqueeze(0)
            labels = input_ids.clone()
        else:
            input_ids, labels = encode_example(
                tokenizer,
                example["context"],
                example["answer"],
                args.model_seq_len,
                args.device,
            )
            if input_ids is None:
                continue
        model.zero_grad(set_to_none=True)
        loss = continuation_loss(model, input_ids, labels)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        for name, module in selected_modules.items():
            if module.alpha.grad is None:
                continue
            grad_sums[name] += module.alpha.grad.detach().abs().double().cpu()
        losses.append(float(loss.detach().cpu()))
        used += 1
        del input_ids, labels, loss
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if used == 0:
        raise RuntimeError(f"No usable examples for task {task}")
    return {
        "task": task,
        "display_name": TASK_DISPLAY.get(task, task),
        "split": split,
        "num_examples": used,
        "mean_loss": sum(losses) / len(losses),
        "modules": {
            name: (grad_sum / used).tolist()
            for name, grad_sum in grad_sums.items()
        },
    }


def module_summary(name, grads_by_task, selected_modules, rank_cutoff):
    summaries = []
    for result in grads_by_task:
        grads = torch.tensor(result["modules"][name], dtype=torch.float64)
        total = grads.sum().item()
        outside = grads[rank_cutoff:].sum().item()
        topk = min(20, grads.numel())
        top_indices = torch.topk(grads, k=topk).indices.tolist()
        summaries.append(
            {
                "task": result["task"],
                "split": result.get("split"),
                "num_examples": result["num_examples"],
                "mean_loss": result["mean_loss"],
                "outside_cutoff_grad_mass_pct": 100.0 * outside / max(total, 1e-12),
                "top20_ranks": top_indices,
                "top20_outside_cutoff_ranks": [idx for idx in top_indices if idx >= rank_cutoff],
            }
        )
    module = selected_modules[name]
    return {
        "module": name,
        "in_features": module.in_features,
        "out_features": module.out_features,
        "full_rank": module.rank,
        "rank_cutoff": rank_cutoff,
        "tasks": summaries,
    }


def write_long_csv(path, results, selected_modules, rank_cutoffs):
    fieldnames = [
        "task",
        "split",
        "module",
        "rank",
        "grad_abs_mean",
        "rank_cutoff",
        "is_kept_by_static_cutoff",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            task = result["task"]
            for name, grads in result["modules"].items():
                rank_cutoff = rank_cutoffs[name]
                for rank, value in enumerate(grads):
                    writer.writerow(
                        {
                            "task": task,
                            "split": result.get("split"),
                            "module": name,
                            "rank": rank,
                            "grad_abs_mean": value,
                            "rank_cutoff": rank_cutoff,
                            "is_kept_by_static_cutoff": rank < rank_cutoff,
                        }
                    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="outputs/whitened_full_rank_svd/checkpoints/models_jeffwan_llama_7b_hf_whitened_full_rank_svd_calib-wikitext2_n256_seed3.pt")
    parser.add_argument("--tasks", type=str, default="piqa,mathqa")
    parser.add_argument("--target_modules", type=str, default="all")
    parser.add_argument("--split", type=str, default="auto")
    parser.add_argument("--samples_per_task", type=int, default=32)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--model_seq_len", type=int, default=512)
    parser.add_argument("--compression_ratio", type=float, default=0.2)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--model_dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--output_dir", type=str, default="outputs/whitened_rank_gradient_sweep")
    args = parser.parse_args()

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = torch.load(args.model_path, weights_only=False, map_location="cpu")
    model = payload["model"]
    tokenizer = payload["tokenizer"]
    checkpoint_metadata = payload.get("metadata", {})
    model.seqlen = args.model_seq_len
    model.config.use_cache = False
    model.eval()
    selected_modules = select_modules(model, args.target_modules)
    model = model.to(dtype_map[args.model_dtype]).to(args.device)
    selected_modules = select_modules(model, args.target_modules)
    prepare_alpha_parameters(model, selected_modules)

    keep_ratio = 1.0 - args.compression_ratio
    rank_cutoffs = {}
    for name, module in selected_modules.items():
        cutoff = int(module.out_features * module.in_features * keep_ratio / (module.out_features + module.in_features))
        rank_cutoffs[name] = max(0, min(module.rank, cutoff))

    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    results = []
    for task in tasks:
        results.append(collect_task_gradients(model, tokenizer, selected_modules, task, args))
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summaries = [
        module_summary(name, results, selected_modules, rank_cutoffs[name])
        for name in selected_modules
    ]
    output = {
        "config": {
            "model_path": args.model_path,
            "checkpoint_metadata": checkpoint_metadata,
            "target_modules": args.target_modules,
            "num_modules": len(selected_modules),
            "tasks": tasks,
            "split": args.split,
            "samples_per_task": args.samples_per_task,
            "seed": args.seed,
            "model_seq_len": args.model_seq_len,
            "compression_ratio": args.compression_ratio,
            "keep_ratio": keep_ratio,
            "model_dtype": args.model_dtype,
        },
        "module_summaries": summaries,
        "results": results,
    }
    json_path = output_dir / "whitened_rank_gradient_sweep.json"
    csv_path = output_dir / "whitened_rank_gradient_sweep.csv"
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)
    write_long_csv(csv_path, results, selected_modules, rank_cutoffs)
    print(f"Wrote whitened rank gradient sweep: {json_path}")
    print(f"Wrote long CSV: {csv_path}")


if __name__ == "__main__":
    main()
