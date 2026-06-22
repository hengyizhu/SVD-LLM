import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from component.whitened_svd import WhitenedSVDLinear
from experiments.run_rank_gradient_probe import replace_with_probe
from utils.data_utils import _load_c4_validation_texts


def load_model_and_tokenizer(model_id):
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    # Some old local LLaMA tokenizer configs in this repo point AutoTokenizer to
    # LlamaTokenizerFast in a way that returns False under newer transformers.
    if not callable(tokenizer):
        tokenizer = LlamaTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="cpu",
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    model.seqlen = 2048
    return model, tokenizer


def load_whitened_checkpoint(model_path):
    # Older checkpoints in this workspace were pickled with a transformers
    # activation class name that newer transformers no longer exports.
    import transformers.activations as hf_activations

    if not hasattr(hf_activations, "SiLUActivation"):
        hf_activations.SiLUActivation = torch.nn.SiLU
    payload = torch.load(model_path, weights_only=False, map_location="cpu")
    model = payload["model"]
    tokenizer = payload["tokenizer"]
    metadata = payload.get("metadata", {})
    return model, tokenizer, metadata


def get_module_by_name(model, module_name):
    module = model
    for part in module_name.split("."):
        module = getattr(module, part)
    return module


def prepare_whitened_probe(model, module_name):
    model.requires_grad_(False)
    for module in model.modules():
        if isinstance(module, WhitenedSVDLinear):
            module.alpha.data = module.alpha.detach().float()
            module.alpha.requires_grad_(False)
    probe = get_module_by_name(model, module_name)
    if not isinstance(probe, WhitenedSVDLinear):
        raise TypeError(f"{module_name} is {type(probe)}, not WhitenedSVDLinear")
    probe.alpha.requires_grad_(True)
    return probe, (probe.out_features, probe.in_features)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Relate C4 prompt semantic similarity to gradient-selected SVD-rank overlap, "
        "and probe rank-set stability during autoregressive decoding."
    )
    parser.add_argument("--model", type=str, default="models/jeffwan_llama_7b_hf")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--target_module", type=str, default="model.layers.16.mlp.down_proj")
    parser.add_argument("--dataset", choices=["c4", "wikitext2", "acc_mix"], default="c4")
    parser.add_argument(
        "--acc_tasks",
        type=str,
        default="openbookqa,arc_easy,arc_challenge,winogrande,hellaswag,piqa,mathqa",
    )
    parser.add_argument("--num_prompts", type=int, default=32)
    parser.add_argument("--prompt_len", type=int, default=256)
    parser.add_argument("--max_streamed_docs", type=int, default=512)
    parser.add_argument("--top_k", type=int, default=256)
    parser.add_argument("--decode_top_k", type=int, default=None)
    parser.add_argument("--pair_limit", type=int, default=496)
    parser.add_argument("--decode_prompts", type=int, default=4)
    parser.add_argument("--decode_steps", type=int, default=32)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--svd_device", type=str, default="cuda:0")
    parser.add_argument("--model_dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--svd_buffer_dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--output_dir", type=str, default="outputs/c4_rank_similarity_decode")
    return parser.parse_args()


def dtype_from_name(name):
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def trim_text(text):
    return " ".join(text.strip().split())


def load_source_texts(args):
    if args.dataset == "c4":
        return _load_c4_validation_texts(max_streamed_docs=args.max_streamed_docs)
    if args.dataset == "wikitext2":
        from datasets import load_dataset

        data = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        return data["text"]
    raise ValueError(f"Unsupported dataset: {args.dataset}")


def parse_mathqa_choices(doc):
    import re

    return [
        choice[4:].rstrip(" ,")
        for choice in re.findall(r"[abcd] \) .*?, |e \) .*?$", doc["options"])
    ]


def load_acc_task_texts(task, max_samples, seed):
    from datasets import load_dataset

    rng = random.Random(seed)
    texts = []
    if task == "openbookqa":
        data = load_dataset("allenai/openbookqa", "main", split="validation")
        indices = list(range(len(data)))
        rng.shuffle(indices)
        for idx in indices[:max_samples]:
            doc = data[idx]
            choices = doc["choices"]
            labels = choices["label"]
            choice_texts = choices["text"]
            options = "\n".join(f"{label}. {text}" for label, text in zip(labels, choice_texts))
            texts.append(f"Question: {doc['question_stem']}\n{options}\nAnswer:")
        return texts
    if task in {"arc_easy", "arc_challenge"}:
        subset = "ARC-Easy" if task == "arc_easy" else "ARC-Challenge"
        data = load_dataset("allenai/ai2_arc", subset, split="validation")
        indices = list(range(len(data)))
        rng.shuffle(indices)
        for idx in indices[:max_samples]:
            doc = data[idx]
            choices = doc["choices"]
            labels = choices["label"]
            choice_texts = choices["text"]
            options = "\n".join(f"{label}. {text}" for label, text in zip(labels, choice_texts))
            texts.append(f"Question: {doc['question']}\n{options}\nAnswer:")
        return texts
    if task == "winogrande":
        data = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
        indices = list(range(len(data)))
        rng.shuffle(indices)
        for idx in indices[:max_samples]:
            doc = data[idx]
            texts.append(f"Sentence: {doc['sentence']}\n1. {doc['option1']}\n2. {doc['option2']}\nAnswer:")
        return texts
    if task == "hellaswag":
        data = load_dataset("Rowan/hellaswag", split="validation")
        indices = list(range(len(data)))
        rng.shuffle(indices)
        for idx in indices[:max_samples]:
            doc = data[idx]
            options = "\n".join(f"{chr(65 + i)}. {ending}" for i, ending in enumerate(doc["endings"]))
            texts.append(f"Context: {doc['ctx']}\n{options}\nAnswer:")
        return texts
    if task == "piqa":
        data = load_dataset("baber/piqa", split="validation")
        indices = list(range(len(data)))
        rng.shuffle(indices)
        for idx in indices[:max_samples]:
            doc = data[idx]
            texts.append(f"Question: {doc['goal']}\n1. {doc['sol1']}\n2. {doc['sol2']}\nAnswer:")
        return texts
    if task == "mathqa":
        data = load_dataset("swiss-ai/math_qa", split="test")
        indices = list(range(len(data)))
        rng.shuffle(indices)
        for idx in indices:
            doc = data[idx]
            choices = parse_mathqa_choices(doc)
            if not choices:
                continue
            options = "\n".join(f"{chr(65 + i)}. {choice}" for i, choice in enumerate(choices))
            texts.append(f"Question: {doc['Problem']}\n{options}\nAnswer:")
            if len(texts) >= max_samples:
                break
        return texts
    raise ValueError(f"Unsupported ACC task: {task}")


def load_acc_mix_prompts(tokenizer, args):
    tasks = [task.strip() for task in args.acc_tasks.split(",") if task.strip()]
    if not tasks:
        raise ValueError("--acc_tasks must contain at least one task")
    per_task = math.ceil(args.num_prompts / len(tasks))
    items = []
    for task in tasks:
        for text in load_acc_task_texts(task, per_task * 2, args.seed + len(items)):
            ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
            if ids.numel() == 0:
                continue
            ids = ids[: args.prompt_len]
            items.append({"task": task, "text": text[:512], "input_ids": ids})
            if sum(1 for item in items if item["task"] == task) >= per_task:
                break
    rng = random.Random(args.seed)
    rng.shuffle(items)
    prompts = items[: args.num_prompts]
    if len(prompts) < args.num_prompts:
        raise RuntimeError(f"Only collected {len(prompts)} ACC prompts; requested {args.num_prompts}")
    return prompts


def load_prompt_windows(tokenizer, args):
    if args.dataset == "acc_mix":
        return load_acc_mix_prompts(tokenizer, args)
    texts = [trim_text(text) for text in load_source_texts(args)]
    texts = [text for text in texts if text]
    if args.dataset == "wikitext2":
        token_ids = tokenizer("\n\n".join(texts), add_special_tokens=False, return_tensors="pt").input_ids[0]
        prompts = []
        max_start = token_ids.numel() - args.prompt_len
        if max_start < 0:
            raise RuntimeError(f"WikiText-2 has only {token_ids.numel()} tokens, shorter than prompt_len={args.prompt_len}")
        starts = list(range(0, max_start + 1, args.prompt_len))
        if len(starts) < args.num_prompts:
            raise RuntimeError(f"Only collected {len(starts)} WikiText-2 windows; requested {args.num_prompts}")
        for idx, start in enumerate(starts[: args.num_prompts]):
            ids = token_ids[start : start + args.prompt_len]
            prompts.append(
                {
                    "text": tokenizer.decode(ids[:128], skip_special_tokens=True),
                    "input_ids": ids,
                }
            )
        return prompts

    rng = random.Random(args.seed)
    rng.shuffle(texts)
    prompts = []
    seen = set()
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
        if ids.numel() < max(32, args.prompt_len // 2):
            continue
        ids = ids[: args.prompt_len]
        key = tuple(ids.tolist())
        if key in seen:
            continue
        seen.add(key)
        prompts.append({"text": text[:512], "input_ids": ids})
        if len(prompts) >= args.num_prompts:
            break
    if len(prompts) < args.num_prompts:
        raise RuntimeError(f"Only collected {len(prompts)} usable {args.dataset} prompts; requested {args.num_prompts}")
    return prompts


def lm_prompt_loss(model, input_ids):
    logits = model(input_ids, use_cache=False).logits
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="mean",
    )


def final_token_loss(model, input_ids, target_token):
    logits = model(input_ids, use_cache=False).logits[:, -1, :]
    target = torch.tensor([target_token], dtype=torch.long, device=input_ids.device)
    return F.cross_entropy(logits.float(), target, reduction="mean")


def top_rank_set_from_loss(model, probe, loss, top_k):
    model.zero_grad(set_to_none=True)
    if probe.alpha.grad is not None:
        probe.alpha.grad = None
    loss.backward()
    grads = probe.alpha.grad.detach().abs().float().cpu()
    k = min(top_k, grads.numel())
    top_idx = torch.topk(grads, k=k).indices.tolist()
    return set(top_idx), grads


def collect_prompt_rank_sets_and_embeddings(model, tokenizer, probe, prompts, args):
    rows = []
    rank_sets = []
    embeddings = []
    device = torch.device(args.device)
    for idx, prompt in enumerate(tqdm(prompts, desc="C4 prompt rank gradients")):
        input_ids = prompt["input_ids"].unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(input_ids, use_cache=False, output_hidden_states=True)
            hidden = output.hidden_states[-1].float()[0]
            embedding = F.normalize(hidden.mean(dim=0), dim=0).cpu()
        loss = lm_prompt_loss(model, input_ids)
        rank_set, grads = top_rank_set_from_loss(model, probe, loss, args.top_k)
        rank_sets.append(rank_set)
        embeddings.append(embedding)
        rows.append(
            {
                "prompt_id": idx,
                "num_tokens": int(input_ids.numel()),
                "loss": float(loss.detach().cpu()),
                "top_ranks": sorted(rank_set),
                "text_preview": prompt["text"],
                "grad_l1": float(grads.sum().item()),
            }
        )
        del input_ids, output, hidden, embedding, loss, grads
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows, rank_sets, torch.stack(embeddings, dim=0)


def jaccard(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / max(len(a | b), 1)


def build_pair_rows(rank_sets, embeddings, pair_limit, seed):
    all_pairs = [(i, j) for i in range(len(rank_sets)) for j in range(i + 1, len(rank_sets))]
    rng = random.Random(seed)
    if pair_limit > 0 and len(all_pairs) > pair_limit:
        rng.shuffle(all_pairs)
        all_pairs = sorted(all_pairs[:pair_limit])
    rows = []
    for i, j in all_pairs:
        semantic_similarity = float(torch.dot(embeddings[i], embeddings[j]).item())
        overlap = jaccard(rank_sets[i], rank_sets[j])
        rows.append(
            {
                "prompt_i": i,
                "prompt_j": j,
                "semantic_similarity": semantic_similarity,
                "rank_overlap_jaccard": overlap,
            }
        )
    return rows


def fit_line(xs, ys):
    x = torch.tensor(xs, dtype=torch.float64)
    y = torch.tensor(ys, dtype=torch.float64)
    x_mean = x.mean()
    y_mean = y.mean()
    denom = ((x - x_mean) ** 2).sum().item()
    if denom <= 0:
        return 0.0, float(y_mean), 0.0
    slope = float(((x - x_mean) * (y - y_mean)).sum().item() / denom)
    intercept = float(y_mean - slope * x_mean)
    corr = float(torch.corrcoef(torch.stack([x, y]))[0, 1].item()) if x.numel() > 1 else 0.0
    return slope, intercept, corr


def plot_similarity(pair_rows, out_path):
    xs = [row["semantic_similarity"] for row in pair_rows]
    ys = [row["rank_overlap_jaccard"] for row in pair_rows]
    slope, intercept, corr = fit_line(xs, ys)
    x_min, x_max = min(xs), max(xs)
    line_x = [x_min, x_max]
    line_y = [slope * x_min + intercept, slope * x_max + intercept]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(xs, ys, s=22, alpha=0.65, color="#2f6f9f", edgecolors="none")
    ax.plot(line_x, line_y, color="#c43c2f", linewidth=2.0, label=f"fit, r={corr:.3f}")
    ax.set_xlabel("Prompt Semantic Similarity")
    ax.set_ylabel("Rank Overlap (Jaccard)")
    ax.set_title("Prompt Similarity vs Gradient-Selected Rank Overlap")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return {"slope": slope, "intercept": intercept, "pearson_r": corr}


def decode_rank_stability(model, tokenizer, probe, prompts, args):
    device = torch.device(args.device)
    all_rows = []
    pad_token_id = tokenizer.eos_token_id
    for prompt_idx, prompt in enumerate(tqdm(prompts[: args.decode_prompts], desc="Decode rank stability")):
        context = prompt["input_ids"].unsqueeze(0).to(device)
        prefill_loss = lm_prompt_loss(model, context)
        prefill_set, prefill_grads = top_rank_set_from_loss(model, probe, prefill_loss, args.decode_top_k)
        previous_set = None
        step0_set = None
        generated = []
        for step in range(args.decode_steps):
            with torch.no_grad():
                logits = model(context, use_cache=False).logits[:, -1, :]
                next_token = int(torch.argmax(logits, dim=-1).item())
            if next_token == pad_token_id and pad_token_id is None:
                next_token = int(torch.argmax(logits, dim=-1).item())
            loss = final_token_loss(model, context, next_token)
            rank_set, grads = top_rank_set_from_loss(model, probe, loss, args.decode_top_k)
            if step0_set is None:
                step0_set = set(rank_set)
            overlap_to_step0 = jaccard(rank_set, step0_set)
            overlap_to_prev = 1.0 if previous_set is None else jaccard(rank_set, previous_set)
            overlap_to_prefill = jaccard(rank_set, prefill_set)
            all_rows.append(
                {
                    "prompt_id": prompt_idx,
                    "decode_step": step,
                    "next_token_id": next_token,
                    "next_token": tokenizer.decode([next_token], skip_special_tokens=False),
                    "rank_overlap_to_step0": overlap_to_step0,
                    "rank_overlap_to_prefill": overlap_to_prefill,
                    "rank_overlap_to_prev": overlap_to_prev,
                    "grad_l1": float(grads.sum().item()),
                    "top_ranks": sorted(rank_set),
                }
            )
            previous_set = set(rank_set)
            generated.append(next_token)
            next_tensor = torch.tensor([[next_token]], dtype=torch.long, device=device)
            context = torch.cat([context, next_tensor], dim=1)
            del loss, grads, next_tensor
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        del prefill_loss, prefill_grads
    return all_rows


def plot_decode_stability(rows, out_path):
    by_step = {}
    for row in rows:
        by_step.setdefault(row["decode_step"], []).append(row["rank_overlap_to_prefill"])
    steps = sorted(by_step)
    means = [sum(by_step[step]) / len(by_step[step]) for step in steps]
    stds = []
    for step in steps:
        vals = torch.tensor(by_step[step], dtype=torch.float32)
        stds.append(float(vals.std(unbiased=False).item()))

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(steps, means, color="#2f6f9f", linewidth=2.2)
    lower = [m - s for m, s in zip(means, stds)]
    upper = [m + s for m, s in zip(means, stds)]
    ax.fill_between(steps, lower, upper, color="#2f6f9f", alpha=0.18, linewidth=0)
    ax.set_xlabel("Decode Step")
    ax.set_ylabel("Rank Overlap to Prefill (Jaccard)")
    ax.set_title("Decode-Time Rank-Set Stability vs Prefill")
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out = dict(row)
            for key, value in list(out.items()):
                if isinstance(value, list):
                    out[key] = " ".join(str(item) for item in value)
            writer.writerow(out)


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_dtype = dtype_from_name(args.model_dtype)
    svd_buffer_dtype = dtype_from_name(args.svd_buffer_dtype)

    checkpoint_metadata = {}
    if args.model_path:
        model, tokenizer, checkpoint_metadata = load_whitened_checkpoint(args.model_path)
    else:
        model, tokenizer = load_model_and_tokenizer(args.model)
    model.config.use_cache = False
    model.eval()
    model.requires_grad_(False)
    model = model.to(model_dtype).to(args.device)

    if args.model_path:
        probe, weight_shape = prepare_whitened_probe(model, args.target_module)
    else:
        probe, weight_shape = replace_with_probe(
            model,
            args.target_module,
            svd_device=args.svd_device,
            buffer_dtype=svd_buffer_dtype,
        )
    probe = probe.to(args.device)
    args.top_k = max(1, min(args.top_k, probe.rank))
    if args.decode_top_k is None:
        args.decode_top_k = args.top_k
    args.decode_top_k = max(1, min(args.decode_top_k, probe.rank))

    prompts = load_prompt_windows(tokenizer, args)
    prompt_rows, rank_sets, embeddings = collect_prompt_rank_sets_and_embeddings(model, tokenizer, probe, prompts, args)
    pair_rows = build_pair_rows(rank_sets, embeddings, args.pair_limit, args.seed)
    fit = plot_similarity(pair_rows, output_dir / "c4_similarity_rank_overlap.png")

    decode_rows = decode_rank_stability(model, tokenizer, probe, prompts, args)
    plot_decode_stability(decode_rows, output_dir / "decode_rank_stability.png")

    write_csv(
        output_dir / "c4_prompt_rank_sets.csv",
        prompt_rows,
        ["prompt_id", "num_tokens", "loss", "grad_l1", "top_ranks", "text_preview"],
    )
    write_csv(
        output_dir / "c4_similarity_rank_overlap_pairs.csv",
        pair_rows,
        ["prompt_i", "prompt_j", "semantic_similarity", "rank_overlap_jaccard"],
    )
    write_csv(
        output_dir / "decode_rank_stability.csv",
        decode_rows,
        [
            "prompt_id",
            "decode_step",
            "next_token_id",
            "next_token",
            "rank_overlap_to_step0",
            "rank_overlap_to_prefill",
            "rank_overlap_to_prev",
            "grad_l1",
            "top_ranks",
        ],
    )

    summary = {
        "config": vars(args) | {
            "checkpoint_metadata": checkpoint_metadata,
            "target_module": args.target_module,
            "weight_shape": list(weight_shape),
            "full_rank": probe.rank,
        },
        "similarity_fit": fit,
        "num_pairs": len(pair_rows),
        "num_prompts": len(prompt_rows),
        "decode_rows": len(decode_rows),
        "artifacts": {
            "similarity_plot": str(output_dir / "c4_similarity_rank_overlap.png"),
            "decode_plot": str(output_dir / "decode_rank_stability.png"),
            "prompt_csv": str(output_dir / "c4_prompt_rank_sets.csv"),
            "pair_csv": str(output_dir / "c4_similarity_rank_overlap_pairs.csv"),
            "decode_csv": str(output_dir / "decode_rank_stability.csv"),
        },
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
