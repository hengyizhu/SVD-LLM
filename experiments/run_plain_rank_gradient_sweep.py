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
from utils.data_utils import ACCURACY_TASKS, canonical_dataset_name


TASK_DEFAULT_SPLIT = {
    "wikitext2": "test",
    "ptb": "test",
    "c4": "validation",
    "openbookqa": "validation",
    "arc_easy": "validation",
    "arc_challenge": "validation",
    "winogrande": "validation",
    "hellaswag": "validation",
    "piqa": "validation",
    "mathqa": "test",
}


def resolve_split(task, split):
    if split != "auto":
        return split
    return TASK_DEFAULT_SPLIT[task]


def parse_mathqa_choices(doc):
    return [
        choice[4:].rstrip(" ,")
        for choice in re.findall(r"[abcd] \) .*?, |e \) .*?$", doc["options"])
    ]


def load_text_chunks(tokenizer, texts, max_samples, max_length, seed):
    text = "\n\n".join(item for item in texts if item and item.strip())
    token_ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    if token_ids.numel() < max_length:
        return [{"input_ids": token_ids.tolist()}]
    starts = list(range(0, token_ids.numel() - max_length + 1, max_length))
    if len(starts) > max_samples:
        generator = torch.Generator()
        generator.manual_seed(seed)
        perm = torch.randperm(len(starts), generator=generator).tolist()
        starts = sorted(starts[idx] for idx in perm[:max_samples])
    return [
        {"input_ids": token_ids[start : start + max_length].tolist()}
        for start in starts[:max_samples]
    ]


def load_ppl_examples(task, tokenizer, split, max_samples, max_length, seed):
    if task == "wikitext2":
        data = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
        return load_text_chunks(tokenizer, data["text"], max_samples, max_length, seed)
    if task == "ptb":
        data = load_dataset(
            "parquet",
            data_files={
                split: f"hf://datasets/FALcon6/ptb_text_only/penn_treebank/{split}/0000.parquet"
            },
            split=split,
        )
        return load_text_chunks(tokenizer, data["sentence"], max_samples, max_length, seed)
    if task == "c4":
        from utils.data_utils import _load_c4_validation_texts

        texts = _load_c4_validation_texts(max_streamed_docs=max(2000, max_samples * 8))
        return load_text_chunks(tokenizer, texts, max_samples, max_length, seed)
    raise ValueError(f"Unsupported PPL task: {task}")


def load_accuracy_examples(task, split, max_samples, seed):
    if task == "openbookqa":
        data = load_dataset("allenai/openbookqa", "main", split=split).shuffle(seed=seed)
        return [
            {"context": f"Question: {doc['question_stem']}\nAnswer:", "answer": doc["answerKey"]}
            for doc in data.select(range(min(max_samples, len(data))))
        ]
    if task in {"arc_easy", "arc_challenge"}:
        subset = "ARC-Easy" if task == "arc_easy" else "ARC-Challenge"
        data = load_dataset("allenai/ai2_arc", subset, split=split).shuffle(seed=seed)
        return [
            {"context": f"Question: {doc['question']}\nAnswer:", "answer": doc["answerKey"]}
            for doc in data.select(range(min(max_samples, len(data))))
        ]
    if task == "winogrande":
        data = load_dataset("allenai/winogrande", "winogrande_xl", split=split).shuffle(seed=seed)
        examples = []
        for doc in data.select(range(min(max_samples, len(data)))):
            answer = doc["option1"] if str(doc["answer"]) == "1" else doc["option2"]
            examples.append({"context": f"Sentence: {doc['sentence']}\nAnswer:", "answer": answer})
        return examples
    if task == "hellaswag":
        data = load_dataset("Rowan/hellaswag", split=split).shuffle(seed=seed)
        labels = ["A", "B", "C", "D"]
        examples = []
        for doc in data.select(range(min(max_samples, len(data)))):
            examples.append({"context": f"Context: {doc['ctx']}\nAnswer:", "answer": labels[int(doc["label"])]})
        return examples
    if task == "piqa":
        data = load_dataset("baber/piqa", split=split).shuffle(seed=seed)
        examples = []
        for doc in data.select(range(min(max_samples, len(data)))):
            choices = [doc["sol1"], doc["sol2"]]
            examples.append({"context": f"Question: {doc['goal']}\nAnswer:", "answer": choices[int(doc["label"])]})
        return examples
    if task == "mathqa":
        data = load_dataset("swiss-ai/math_qa", split=split).shuffle(seed=seed)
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
            examples.append({"context": f"Question: {doc['Problem']}\nAnswer:", "answer": choices[target]})
        return examples
    raise ValueError(f"Unsupported accuracy task: {task}")


def load_task_examples(task, tokenizer, args):
    task = canonical_dataset_name(task)
    split = resolve_split(task, args.split)
    if task in {"wikitext2", "ptb", "c4"}:
        return split, load_ppl_examples(task, tokenizer, split, args.samples_per_task, args.model_seq_len, args.seed)
    return split, load_accuracy_examples(task, split, args.samples_per_task, args.seed)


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
    patterns = [pattern.strip() for pattern in target_modules.split(",") if pattern.strip()]
    selected = {
        name: module
        for name, module in modules.items()
        if any(pattern in name or re.fullmatch(pattern, name) for pattern in patterns)
    }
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
    task = canonical_dataset_name(task)
    split, examples = load_task_examples(task, tokenizer, args)
    grad_sums = {
        name: torch.zeros(module.rank, dtype=torch.float64)
        for name, module in selected_modules.items()
    }
    losses = []
    used = 0
    for example in tqdm(examples, desc=f"{task} plain rank gradients"):
        if "input_ids" in example:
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
            if module.alpha.grad is not None:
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
        "split": split,
        "num_examples": used,
        "mean_loss": sum(losses) / len(losses),
        "modules": {
            name: (grad_sum / used).tolist()
            for name, grad_sum in grad_sums.items()
        },
    }


def write_long_csv(path, results, selected_modules, rank_cutoffs):
    fieldnames = ["task", "split", "module", "rank", "grad_abs_mean", "rank_cutoff", "is_kept_by_static_cutoff"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            for name, grads in result["modules"].items():
                rank_cutoff = rank_cutoffs[name]
                for rank, value in enumerate(grads):
                    writer.writerow(
                        {
                            "task": result["task"],
                            "split": result["split"],
                            "module": name,
                            "rank": rank,
                            "grad_abs_mean": value,
                            "rank_cutoff": rank_cutoff,
                            "is_kept_by_static_cutoff": rank < rank_cutoff,
                        }
                    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--tasks", type=str, default="wikitext2,ptb,c4," + ",".join(ACCURACY_TASKS))
    parser.add_argument("--target_modules", type=str, default="all")
    parser.add_argument("--split", type=str, default="auto")
    parser.add_argument("--samples_per_task", type=int, default=32)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--model_seq_len", type=int, default=512)
    parser.add_argument("--compression_ratio", type=float, default=0.2)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--model_dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--output_dir", type=str, default="outputs/plain_svd_rank_experiment/gradients")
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

    tasks = [canonical_dataset_name(task.strip()) for task in args.tasks.split(",") if task.strip()]
    results = []
    for task in tasks:
        results.append(collect_task_gradients(model, tokenizer, selected_modules, task, args))
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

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
        "results": results,
    }
    json_path = output_dir / "plain_rank_gradient_sweep.json"
    csv_path = output_dir / "plain_rank_gradient_sweep.csv"
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)
    write_long_csv(csv_path, results, selected_modules, rank_cutoffs)
    print(f"Wrote plain rank gradient sweep: {json_path}")
    print(f"Wrote long CSV: {csv_path}")


if __name__ == "__main__":
    main()
