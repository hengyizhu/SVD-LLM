import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt


COLORS = {
    "piqa": "#2f6f9f",
    "mathqa": "#c43c2f",
}


def moving_average(values, width):
    if width <= 1:
        return np.asarray(values, dtype=np.float64)
    kernel = np.ones(width, dtype=np.float64) / width
    return np.convolve(np.asarray(values, dtype=np.float64), kernel, mode="same")


def normalize(values):
    values = np.asarray(values, dtype=np.float64)
    denom = values.max()
    if denom <= 0:
        return values
    return values / denom


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_json", type=str, default="outputs/rank_gradient_probe/rank_gradient_probe.json")
    parser.add_argument("--module", type=str, default=None, help="Module name to plot for whitened sweep outputs.")
    parser.add_argument("--output_dir", type=str, default="outputs/rank_gradient_probe/figures")
    parser.add_argument("--output_name", type=str, default="rank_gradient_probe")
    parser.add_argument("--smooth", type=int, default=31)
    parser.add_argument("--figsize", type=float, default=3.2)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    with open(args.input_json) as f:
        payload = json.load(f)
    config = payload["config"]

    selected_module = None
    if "module_summaries" in payload:
        if args.module is None:
            selected_summary = max(
                payload["module_summaries"],
                key=lambda item: max(task["outside_cutoff_grad_mass_pct"] for task in item["tasks"]),
            )
        else:
            matches = [
                item for item in payload["module_summaries"] if item["module"] == args.module
            ]
            if not matches:
                raise ValueError(f"Module not found in sweep output: {args.module}")
            selected_summary = matches[0]
        selected_module = selected_summary["module"]
        rank_cutoff = selected_summary["rank_cutoff"]
        full_rank = selected_summary["full_rank"]
        plot_results = [
            {
                "task": result["task"],
                "display_name": result.get("display_name", result["task"]),
                "grad_abs_mean": result["modules"][selected_module],
            }
            for result in payload["results"]
        ]
        summary_source = selected_summary["tasks"]
    else:
        rank_cutoff = config["rank_cutoff"]
        full_rank = config["full_rank"]
        plot_results = payload["results"]
        summary_source = payload["summaries"]
    x = np.arange(full_rank)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(args.figsize, args.figsize))
    ax.axvspan(rank_cutoff, full_rank - 1, color="#d7d7d7", alpha=0.45, label="Truncated ranks")
    ax.axvline(rank_cutoff, color="black", linewidth=1.0, alpha=0.75)

    summary_lines = []
    for result in plot_results:
        task = result["task"]
        y = normalize(moving_average(result["grad_abs_mean"], args.smooth))
        ax.plot(
            x,
            y,
            label=result.get("display_name", task),
            color=COLORS.get(task),
            linewidth=1.8,
        )
    for summary in summary_source:
        summary_lines.append(
            f"{summary['task']}: {summary['outside_cutoff_grad_mass_pct']:.1f}% outside"
        )

    ax.set_xlim(0, full_rank - 1)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("SVD rank")
    ax.set_ylabel("Normalized |dL/d rank gate|")
    ax.set_title("Task Rank Sensitivity")
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.text(
        0.02,
        0.98,
        f"cutoff={rank_cutoff}\n" + "\n".join(summary_lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.5,
    )
    fig.tight_layout()

    png_path = output_dir / f"{args.output_name}.png"
    pdf_path = output_dir / f"{args.output_name}.pdf"
    fig.savefig(png_path, dpi=args.dpi)
    fig.savefig(pdf_path)

    metadata = {
        "input_json": args.input_json,
        "module": selected_module,
        "figure_png": str(png_path),
        "figure_pdf": str(pdf_path),
        "smooth": args.smooth,
        "config": config,
        "summaries": summary_source,
    }
    with open(output_dir / f"{args.output_name}_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Wrote figure: {pdf_path}")


if __name__ == "__main__":
    main()
