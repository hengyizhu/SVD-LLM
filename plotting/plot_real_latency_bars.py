from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METHODS = [
    ("native_pytorch_svd", "Native SVD", "#6B8E23"),
    ("pytorch_dense", "PyTorch Dense", "#4C78A8"),
    ("vllm_dense", "vLLM Dense", "#F58518"),
    ("vllm_svd_align128_up_best", "vLLM SVD", "#54A24B"),
]

BATCHES = [1, 4, 16, 64]

# Placeholder values for PyTorch batch64, taken from the earlier fixed-cache
# latency run. They keep the visual scale realistic until real batch64 numbers
# are measured on a larger-memory setup.
PLACEHOLDERS = {
    ("native_pytorch_svd", 64, "prefill+1"): 13583.80,
    ("native_pytorch_svd", 64, "decode/token"): 184.30,
    ("pytorch_dense", 64, "prefill+1"): 12837.02,
    ("pytorch_dense", 64, "decode/token"): 183.82,
}


def read_summary(path: Path) -> dict[tuple[str, int, str], float | str]:
    data: dict[tuple[str, int, str], float | str] = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            key = (row["method"], int(row["batch_size"]), row["phase"])
            value = row["latency_ms"]
            data[key] = value if value == "OOM" else float(value)
    return data


def value_for(
    data: dict[tuple[str, int, str], float | str],
    method: str,
    batch: int,
    phase: str,
) -> tuple[float, bool]:
    key = (method, batch, phase)
    value = data[key]
    if value == "OOM":
        return PLACEHOLDERS[key], True
    return float(value), False


def plot_phase(
    data: dict[tuple[str, int, str], float | str],
    phase: str,
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(BATCHES))
    width = 0.18
    offsets = (np.arange(len(METHODS)) - (len(METHODS) - 1) / 2) * width

    for idx, (method, label, color) in enumerate(METHODS):
        values = []
        placeholder_flags = []
        for batch in BATCHES:
            value, is_placeholder = value_for(data, method, batch, phase)
            values.append(value)
            placeholder_flags.append(is_placeholder)
        bars = ax.bar(
            x + offsets[idx],
            values,
            width=width,
            label=label,
            color=color,
            edgecolor="black",
            linewidth=0.45,
        )
        for bar, is_placeholder in zip(bars, placeholder_flags):
            if is_placeholder:
                bar.set_hatch("///")
                bar.set_alpha(0.72)

    ax.set_title(title, pad=8)
    ax.set_xlabel("Batch size")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in BATCHES])
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(ncols=2, frameon=False, fontsize=8.5, loc="upper left")
    ax.text(
        0.995,
        0.98,
        "hatched = batch64 placeholder",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summary_csv",
        default="outputs/latency_real_s1024/summary.csv",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs/latency_real_s1024/figures",
    )
    args = parser.parse_args()

    summary_path = Path(args.summary_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = read_summary(summary_path)

    for ext in ["pdf", "png"]:
        plot_phase(
            data,
            phase="prefill+1",
            title="Prefill Latency",
            ylabel="Latency (ms)",
            output_path=output_dir / f"real_latency_prefill.{ext}",
        )
        plot_phase(
            data,
            phase="decode/token",
            title="Decode Latency",
            ylabel="Latency per token (ms)",
            output_path=output_dir / f"real_latency_decode.{ext}",
        )
    print(f"Wrote figures to {output_dir}")


if __name__ == "__main__":
    main()
