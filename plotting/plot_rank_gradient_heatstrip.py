import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


TASK_LABELS = {
    "wikitext2": "WikiText-2",
    "piqa": "PIQA",
    "mathqa": "MathQA",
}


def moving_average(values, width):
    values = np.asarray(values, dtype=np.float64)
    if width <= 1:
        return values
    kernel = np.ones(width, dtype=np.float64) / width
    return np.convolve(values, kernel, mode="same")


def normalize(values):
    values = np.asarray(values, dtype=np.float64)
    denom = values.max()
    if denom <= 0:
        return values
    return values / denom


def percentile_stretch(values, lower=5.0, upper=99.0):
    values = np.asarray(values, dtype=np.float64)
    lo = np.percentile(values, lower)
    hi = np.percentile(values, upper)
    if hi <= lo:
        return normalize(values)
    stretched = np.clip((values - lo) / (hi - lo), 0.0, 1.0)
    return stretched


def select_module(payload, module_name):
    if module_name is None:
        return max(
            payload["module_summaries"],
            key=lambda item: max(task["outside_cutoff_grad_mass_pct"] for task in item["tasks"]),
        )
    matches = [item for item in payload["module_summaries"] if item["module"] == module_name]
    if not matches:
        raise ValueError(f"Module not found in sweep output: {module_name}")
    return matches[0]


def maybe_bin(values, bin_size):
    values = np.asarray(values, dtype=np.float64)
    if bin_size <= 1:
        return values
    usable = (values.size // bin_size) * bin_size
    if usable == 0:
        return values
    trimmed = values[:usable].reshape(-1, bin_size).mean(axis=1)
    if usable < values.size:
        tail = values[usable:].mean()
        trimmed = np.concatenate([trimmed, np.asarray([tail], dtype=np.float64)])
    return trimmed


def write_plot_csv(path, task_rows, x_values):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "x_index", "normalized_grad_importance"])
        for task, values in task_rows.items():
            for x_idx, value in zip(x_values, values):
                writer.writerow([task, x_idx, f"{value:.10f}"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_json",
        type=str,
        default="outputs/whitened_rank_gradient_sweep/whitened_rank_gradient_sweep.json",
    )
    parser.add_argument("--module", type=str, default=None)
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/whitened_rank_gradient_sweep/figures",
    )
    parser.add_argument("--output_name", type=str, default="rank_gradient_heatstrip")
    parser.add_argument("--smooth", type=int, default=31)
    parser.add_argument("--bin_size", type=int, default=16)
    parser.add_argument(
        "--contrast",
        choices=["global", "percentile"],
        default="percentile",
    )
    parser.add_argument("--lower_percentile", type=float, default=5.0)
    parser.add_argument("--upper_percentile", type=float, default=99.0)
    parser.add_argument("--figwidth", type=float, default=4.2)
    parser.add_argument("--figheight", type=float, default=1.4)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    with open(args.input_json) as f:
        payload = json.load(f)

    selected_summary = select_module(payload, args.module)
    selected_module = selected_summary["module"]
    full_rank = selected_summary["full_rank"]
    rank_cutoff = selected_summary["rank_cutoff"]

    task_rows = {}
    y_labels = []
    summaries = {}
    for result in payload["results"]:
        task = result["task"]
        if selected_module not in result["modules"]:
            continue
        values = result["modules"][selected_module]
        values = moving_average(values, args.smooth)
        if args.contrast == "percentile":
            values = percentile_stretch(
                values,
                lower=args.lower_percentile,
                upper=args.upper_percentile,
            )
        else:
            values = normalize(values)
        values = maybe_bin(values, args.bin_size)
        task_rows[task] = values
        y_labels.append(TASK_LABELS.get(task, task))
    for task_summary in selected_summary["tasks"]:
        summaries[task_summary["task"]] = task_summary

    if not task_rows:
        raise ValueError(f"No task rows found for module: {selected_module}")

    ordered_tasks = [result["task"] for result in payload["results"] if result["task"] in task_rows]
    matrix = np.vstack([task_rows[task] for task in ordered_tasks])
    x_values = np.arange(matrix.shape[1]) * max(args.bin_size, 1)
    cutoff_x = rank_cutoff / max(args.bin_size, 1)

    cmap = LinearSegmentedColormap.from_list(
        "rank_gradient_heatstrip",
        ["#ffffff", "#f3d9be", "#cd4432"],
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(args.figwidth, args.figheight))
    im = ax.imshow(
        matrix,
        cmap=cmap,
        aspect="auto",
        interpolation="nearest",
        vmin=0.0,
        vmax=1.0,
    )
    ax.axvline(cutoff_x - 0.5, color="#4d4d4d", linewidth=1.0, alpha=0.9)
    ax.set_yticks(np.arange(len(ordered_tasks)))
    ax.set_yticklabels([TASK_LABELS.get(task, task) for task in ordered_tasks])
    ax.set_xlabel("SVD rank")
    xticks = [0, cutoff_x, matrix.shape[1] - 1]
    xticklabels = ["0", str(rank_cutoff), str(full_rank - 1)]
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels)
    ax.tick_params(axis="both", length=0, labelsize=10)

    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Importance", rotation=90)
    cbar.ax.tick_params(labelsize=9)

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout()

    png_path = output_dir / f"{args.output_name}.png"
    pdf_path = output_dir / f"{args.output_name}.pdf"
    csv_path = output_dir / f"{args.output_name}_plot.csv"
    meta_path = output_dir / f"{args.output_name}_metadata.json"

    fig.savefig(png_path, dpi=args.dpi)
    fig.savefig(pdf_path)
    write_plot_csv(csv_path, task_rows, x_values)

    metadata = {
        "input_json": args.input_json,
        "module": selected_module,
        "rank_cutoff": rank_cutoff,
        "full_rank": full_rank,
        "smooth": args.smooth,
        "bin_size": args.bin_size,
        "contrast": args.contrast,
        "lower_percentile": args.lower_percentile,
        "upper_percentile": args.upper_percentile,
        "tasks": [
            {
                "task": task,
                "label": TASK_LABELS.get(task, task),
                "outside_cutoff_grad_mass_pct": summaries[task]["outside_cutoff_grad_mass_pct"],
            }
            for task in ordered_tasks
        ],
        "figure_png": str(png_path),
        "figure_pdf": str(pdf_path),
        "plot_csv": str(csv_path),
    }
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Wrote figure: {pdf_path}")
    print(f"Wrote plot CSV: {csv_path}")
    print(f"Selected module: {selected_module}")


if __name__ == "__main__":
    main()
