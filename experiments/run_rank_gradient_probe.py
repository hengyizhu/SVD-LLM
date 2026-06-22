import argparse
import csv
import gc
import json
import math
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from utils.model_utils import get_model_from_huggingface


TASK_DISPLAY = {
    "piqa": "PIQA",
    "mathqa": "MathQA",
}


class SVDProbeLinear(torch.nn.Module):
    def __init__(self, linear, svd_device="cuda", buffer_dtype=torch.bfloat16):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.bias = linear.bias

        weight = linear.weight.detach().float().to(svd_device)
        u, s, vh = torch.linalg.svd(weight, full_matrices=False)
        self.rank = s.numel()
        self.alpha = torch.nn.Parameter(torch.ones(self.rank, dtype=torch.float32))
        self.register_buffer("u", u.to(buffer_dtype).cpu())
        self.register_buffer("s", s.to(torch.float32).cpu())
        self.register_buffer("vh", vh.to(buffer_dtype).cpu())

    def forward(self, x):
        u = self.u.to(device=x.device, dtype=x.dtype)
        vh = self.vh.to(device=x.device, dtype=x.dtype)
        scale = (self.s.to(x.device) * self.alpha).to(x.dtype)
        projected = torch.matmul(x, vh.transpose(0, 1))
        out = torch.matmul(projected * scale, u.transpose(0, 1))
        if self.bias is not None:
            out = out + self.bias.to(device=x.device, dtype=x.dtype)
        return out


def get_parent_module(model, module_name):
    parts = module_name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def replace_with_probe(model, module_name, svd_device, buffer_dtype):
    parent, child_name = get_parent_module(model, module_name)
    linear = getattr(parent, child_name)
    if not isinstance(linear, torch.nn.Linear):
        raise TypeError(f"{module_name} is {type(linear)}, not torch.nn.Linear")
    probe = SVDProbeLinear(linear, svd_device=svd_device, buffer_dtype=buffer_dtype)
    setattr(parent, child_name, probe)
    return probe, linear.weight.shape


def parse_mathqa_choices(doc):
    return [
        choice[4:].rstrip(" ,")
        for choice in re.findall(r"[abcd] \) .*?, |e \) .*?$", doc["options"])
    ]


def load_task_examples(task, split, max_samples, seed):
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


def encode_example(tokenizer, context, answer, max_length, device):
    context_ids = tokenizer(context, return_tensors="pt").input_ids[0]
    answer_ids = tokenizer(" " + answer.strip(), add_special_tokens=False, return_tensors="pt").input_ids[0]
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
    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="mean",
    )
    return loss


def collect_gradients(model, tokenizer, probe, task, args):
    examples = load_task_examples(task, args.split, args.samples_per_task, args.seed)
    grad_sum = torch.zeros(probe.rank, dtype=torch.float64)
    losses = []
    used = 0
    for example in tqdm(examples, desc=f"{task} rank gradients"):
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
        if probe.alpha.grad is not None:
            probe.alpha.grad = None
        loss = continuation_loss(model, input_ids, labels)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        grad = probe.alpha.grad.detach().abs().double().cpu()
        grad_sum += grad
        losses.append(float(loss.detach().cpu()))
        used += 1
    if used == 0:
        raise RuntimeError(f"No usable examples for task {task}")
    grad_mean = grad_sum / used
    return {
        "task": task,
        "display_name": TASK_DISPLAY.get(task, task),
        "num_examples": used,
        "mean_loss": sum(losses) / len(losses),
        "grad_abs_mean": grad_mean.tolist(),
    }


def write_csv(path, task_results, rank_cutoff):
    fieldnames = ["rank", "is_kept_by_static_cutoff"]
    for result in task_results:
        fieldnames.append(f"{result['task']}_grad_abs_mean")
    rank = len(task_results[0]["grad_abs_mean"])
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx in range(rank):
            row = {
                "rank": idx,
                "is_kept_by_static_cutoff": idx < rank_cutoff,
            }
            for result in task_results:
                row[f"{result['task']}_grad_abs_mean"] = result["grad_abs_mean"][idx]
            writer.writerow(row)


def summarize_task(result, rank_cutoff):
    grads = torch.tensor(result["grad_abs_mean"], dtype=torch.float64)
    total = grads.sum().item()
    outside = grads[rank_cutoff:].sum().item()
    topk = min(20, grads.numel())
    top_indices = torch.topk(grads, k=topk).indices.tolist()
    outside_top = [idx for idx in top_indices if idx >= rank_cutoff]
    return {
        "task": result["task"],
        "num_examples": result["num_examples"],
        "mean_loss": result["mean_loss"],
        "outside_cutoff_grad_mass_pct": 100.0 * outside / max(total, 1e-12),
        "top20_ranks": top_indices,
        "top20_outside_cutoff_ranks": outside_top,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/jeffwan_llama_7b_hf")
    parser.add_argument("--target_module", type=str, default="model.layers.16.mlp.down_proj")
    parser.add_argument("--tasks", type=str, default="piqa,mathqa")
    parser.add_argument("--split", type=str, default="validation")
    parser.add_argument("--samples_per_task", type=int, default=32)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--model_seq_len", type=int, default=512)
    parser.add_argument("--compression_ratio", type=float, default=0.2)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--svd_device", type=str, default="cuda:0")
    parser.add_argument("--model_dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--svd_buffer_dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--output_dir", type=str, default="outputs/rank_gradient_probe")
    args = parser.parse_args()

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = get_model_from_huggingface(args.model)
    model.seqlen = args.model_seq_len
    model.config.use_cache = False
    model.eval()
    model.requires_grad_(False)
    model = model.to(dtype_map[args.model_dtype]).to(args.device)

    probe, weight_shape = replace_with_probe(
        model,
        args.target_module,
        svd_device=args.svd_device,
        buffer_dtype=dtype_map[args.svd_buffer_dtype],
    )
    probe = probe.to(args.device)
    rank = probe.rank
    out_features, in_features = weight_shape
    keep_ratio = 1.0 - args.compression_ratio
    rank_cutoff = int(out_features * in_features * keep_ratio / (out_features + in_features))
    rank_cutoff = max(0, min(rank_cutoff, rank))

    task_results = []
    for task in tasks:
        result = collect_gradients(model, tokenizer, probe, task, args)
        task_results.append(result)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summaries = [summarize_task(result, rank_cutoff) for result in task_results]
    payload = {
        "config": {
            "model": args.model,
            "target_module": args.target_module,
            "weight_shape": list(weight_shape),
            "full_rank": rank,
            "compression_ratio": args.compression_ratio,
            "keep_ratio": keep_ratio,
            "rank_cutoff": rank_cutoff,
            "tasks": tasks,
            "split": args.split,
            "samples_per_task": args.samples_per_task,
            "seed": args.seed,
            "model_seq_len": args.model_seq_len,
            "model_dtype": args.model_dtype,
            "svd_buffer_dtype": args.svd_buffer_dtype,
        },
        "summaries": summaries,
        "results": task_results,
    }
    json_path = output_dir / "rank_gradient_probe.json"
    csv_path = output_dir / "rank_gradient_probe.csv"
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    write_csv(csv_path, task_results, rank_cutoff)
    print(f"Wrote rank gradient probe: {json_path}")
    print(f"Wrote rank gradient CSV: {csv_path}")


if __name__ == "__main__":
    main()
