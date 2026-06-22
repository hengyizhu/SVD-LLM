import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from saes_svd import SAESConfig, compress_model_saes_svd
from utils.data_utils import get_calib_train_data
from utils.model_utils import get_model_from_huggingface


def model_slug(model_name):
    return model_name.replace("/", "_").replace("-", "_")


def dtype_from_name(name):
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def default_output_path(args):
    return (
        Path(args.output_dir)
        / (
            f"{model_slug(args.model)}_saes_svd_keep{args.ratio}"
            f"_calib-{args.dataset}_n{args.nsamples}_seed{args.seed}.pt"
        )
    )


def main():
    parser = argparse.ArgumentParser(description="Reproduce Hu et al. 2026 SAES-SVD compression.")
    parser.add_argument("--model", type=str, default="jeffwan/llama-7b-hf")
    parser.add_argument("--dataset", type=str, default="wikitext2")
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--model_seq_len", type=int, default=2048)
    parser.add_argument("--ratio", type=float, default=0.2, help="Kept parameter ratio for each linear layer.")
    parser.add_argument("--ridge", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=None, help="Fixed beta. Omit to enable ACES.")
    parser.add_argument("--alpha", type=float, default=None, help="Fixed alpha. Converted to beta=alpha/(1+alpha).")
    parser.add_argument("--beta_cap", type=float, default=0.99)
    parser.add_argument("--beta_shrink", type=float, default=1.0)
    parser.add_argument("--aces_objective", choices=["ratio", "energy"], default="ratio")
    parser.add_argument("--factor_dtype", choices=["float32", "float16", "bfloat16"], default="float16")
    parser.add_argument("--checkpoint_dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="saes_svd_outputs")
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output_path = Path(args.output_path) if args.output_path else default_output_path(args)
    if output_path.exists() and not args.force:
        print(f"Using existing checkpoint: {output_path}")
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    model, tokenizer = get_model_from_huggingface(args.model)
    model.seqlen = args.model_seq_len
    model.eval()

    calib_loader = get_calib_train_data(
        args.dataset,
        tokenizer,
        args.nsamples,
        seqlen=args.model_seq_len,
        seed=args.seed,
    )
    config = SAESConfig(
        ratio=args.ratio,
        ridge=args.ridge,
        beta=args.beta,
        alpha=args.alpha,
        beta_cap=args.beta_cap,
        beta_shrink=args.beta_shrink,
        aces_objective=args.aces_objective,
        factor_dtype=dtype_from_name(args.factor_dtype),
    )
    metadata = {
        "model": args.model,
        "method": "saes_svd",
        "paper": "Hu et al. 2026 SAES-SVD",
        "dataset": args.dataset,
        "nsamples": args.nsamples,
        "model_seq_len": args.model_seq_len,
        "seed": args.seed,
        "ratio": args.ratio,
        "ridge": args.ridge,
        "beta": args.beta,
        "alpha": args.alpha,
        "beta_cap": args.beta_cap,
        "beta_shrink": args.beta_shrink,
        "aces_objective": args.aces_objective,
        "factor_dtype": args.factor_dtype,
    }
    metadata["compressed_modules"] = compress_model_saes_svd(
        args.model,
        model,
        calib_loader,
        config,
        args.device,
    )

    if args.checkpoint_dtype != "auto":
        model = model.to(dtype_from_name(args.checkpoint_dtype))
    model = model.cpu()
    torch.save({"model": model, "tokenizer": tokenizer, "metadata": metadata}, output_path)
    metadata_path = output_path.with_suffix(".metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Wrote SAES-SVD checkpoint: {output_path}")
    print(f"Wrote metadata: {metadata_path}")


if __name__ == "__main__":
    main()
