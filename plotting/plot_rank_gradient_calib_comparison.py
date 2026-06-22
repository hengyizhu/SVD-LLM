import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.transforms import blended_transform_factory
from matplotlib.patches import Rectangle

from plot_fonts import use_times_new_roman


TASK_LABELS = {
    "wikitext2": "WikiText-2",
    "mathqa": "MathQA",
}

CALIB_LABELS = {
    "wikitext2": "WikiText-2 Calibration",
    "mathqa": "MathQA Calibration",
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


def percentile_stretch(values, lower=10.0, upper=99.5):
    values = np.asarray(values, dtype=np.float64)
    lo = np.percentile(values, lower)
    hi = np.percentile(values, upper)
    if hi <= lo:
        return normalize(values)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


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


def load_payload(path):
    with open(path) as f:
        return json.load(f)


def module_diff_map(payload):
    out = {}
    for item in payload["module_summaries"]:
        task_map = {t["task"]: t["outside_cutoff_grad_mass_pct"] for t in item["tasks"]}
        if "wikitext2" not in task_map or "mathqa" not in task_map:
            continue
        wt = task_map["wikitext2"]
        mq = task_map["mathqa"]
        out[item["module"]] = {
            "wikitext2": wt,
            "mathqa": mq,
            "diff": abs(mq - wt),
            "rank_cutoff": item["rank_cutoff"],
            "full_rank": item["full_rank"],
        }
    return out


def select_balanced_module(payload_left, payload_right, requested_module=None):
    left = module_diff_map(payload_left)
    right = module_diff_map(payload_right)
    common = set(left) & set(right)
    if requested_module is not None:
        if requested_module not in common:
            raise ValueError(f"Module not found in both payloads: {requested_module}")
        return requested_module
    ranked = sorted(
        common,
        key=lambda module: (
            min(left[module]["diff"], right[module]["diff"]),
            left[module]["diff"] + right[module]["diff"],
        ),
        reverse=True,
    )
    if not ranked:
        raise ValueError("No common modules with both WikiText-2 and MathQA summaries.")
    return ranked[0]


def prepare_rows(payload, module, smooth, bin_size, lower_percentile, upper_percentile):
    rows = {}
    rank_cutoff = None
    full_rank = None
    summary_lookup = {}
    for item in payload["module_summaries"]:
        if item["module"] == module:
            rank_cutoff = item["rank_cutoff"]
            full_rank = item["full_rank"]
            summary_lookup = {task["task"]: task for task in item["tasks"]}
            break
    if rank_cutoff is None:
        raise ValueError(f"Module not found in payload: {module}")

    ordered_tasks = []
    for result in payload["results"]:
        task = result["task"]
        if task not in {"wikitext2", "mathqa"}:
            continue
        values = result["modules"][module]
        values = moving_average(values, smooth)
        values = percentile_stretch(values, lower=lower_percentile, upper=upper_percentile)
        values = maybe_bin(values, bin_size)
        rows[task] = values
        ordered_tasks.append(task)
    matrix = np.vstack([rows[task] for task in ordered_tasks])
    x_values = np.arange(matrix.shape[1]) * max(bin_size, 1)
    cutoff_x = rank_cutoff / max(bin_size, 1)
    return {
        "matrix": matrix,
        "rows": rows,
        "ordered_tasks": ordered_tasks,
        "x_values": x_values,
        "rank_cutoff": rank_cutoff,
        "cutoff_x": cutoff_x,
        "full_rank": full_rank,
        "summary_lookup": summary_lookup,
    }


def write_plot_csv(path, left_data, right_data):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["calibration", "task", "x_index", "normalized_grad_importance"])
        for calib_name, payload in left_data, right_data:
            for task, values in payload["rows"].items():
                for x_idx, value in zip(payload["x_values"], values):
                    writer.writerow([calib_name, task, x_idx, f"{value:.10f}"])


def main():
    use_times_new_roman()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--left_json",
        type=str,
        default="outputs/whitened_rank_gradient_sweep_wikitext2_mathqa/whitened_rank_gradient_sweep.json",
    )
    parser.add_argument(
        "--right_json",
        type=str,
        default="outputs/whitened_rank_gradient_sweep_mathqa_calib/whitened_rank_gradient_sweep.json",
    )
    parser.add_argument("--left_calibration", type=str, default="wikitext2")
    parser.add_argument("--right_calibration", type=str, default="mathqa")
    parser.add_argument("--module", type=str, default=None)
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/whitened_rank_gradient_comparison/figures",
    )
    parser.add_argument("--output_name", type=str, default="rank_gradient_calib_comparison")
    parser.add_argument("--smooth", type=int, default=9)
    parser.add_argument("--bin_size", type=int, default=8)
    parser.add_argument("--lower_percentile", type=float, default=10.0)
    parser.add_argument("--upper_percentile", type=float, default=99.5)
    parser.add_argument("--gamma", type=float, default=0.55)
    parser.add_argument(
        "--floor",
        type=float,
        default=0.0,
        help="After normalization/contrast, set values below this threshold to 0.",
    )
    parser.add_argument("--figsize", type=float, default=3.4)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    payload_left = load_payload(args.left_json)
    payload_right = load_payload(args.right_json)
    module = select_balanced_module(payload_left, payload_right, args.module)

    left_data = prepare_rows(
        payload_left,
        module,
        args.smooth,
        args.bin_size,
        args.lower_percentile,
        args.upper_percentile,
    )
    right_data = prepare_rows(
        payload_right,
        module,
        args.smooth,
        args.bin_size,
        args.lower_percentile,
        args.upper_percentile,
    )

    cmap = LinearSegmentedColormap.from_list(
        "rank_gradient_comparison",
        [
            (0.00, "#ffffff"),
            (0.50, "#f3d9be"),
            (0.72, "#e08f78"),
            (0.86, "#cd4432"),
            (1.00, "#cd4432"),
        ],
    )
    norm = PowerNorm(gamma=args.gamma, vmin=0.0, vmax=1.0)

    for panel in (left_data, right_data):
        for task, values in panel["rows"].items():
            panel["rows"][task] = np.where(values >= args.floor, values, 0.0)

    # Rescale once more after flooring/binning so the strongest surviving signal
    # reaches the same terminal red as the calibration heatmap.
    global_peak = max(
        float(values.max())
        for panel in (left_data, right_data)
        for values in panel["rows"].values()
    )
    if global_peak > 0:
        for panel in (left_data, right_data):
            for task, values in panel["rows"].items():
                panel["rows"][task] = values / global_peak

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig_width = args.figsize * 1.28
    fig_height = args.figsize * 0.82
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)

    row_data = [
        (args.left_calibration, "wikitext2", left_data),
        (args.left_calibration, "mathqa", left_data),
        (args.right_calibration, "wikitext2", right_data),
        (args.right_calibration, "mathqa", right_data),
    ]
    row_height = 0.14
    row_gap = 0.11
    group_gap = 0.18
    y_bottoms = [
        0.0,
        row_height + row_gap,
        2 * (row_height + row_gap) + group_gap,
        3 * (row_height + row_gap) + group_gap,
    ]
    y_centers = [bottom + row_height / 2 for bottom in y_bottoms]

    images = []
    for idx, (calibration, task, panel) in enumerate(row_data):
        row = panel["rows"][task][np.newaxis, :]
        y0 = y_bottoms[idx]
        y1 = y0 + row_height
        im = ax.imshow(
            row,
            cmap=cmap,
            norm=norm,
            aspect="auto",
            interpolation="nearest",
            extent=(-0.5, row.shape[1] - 0.5, y1, y0),
        )
        images.append(im)
        ax.plot(
            [panel["cutoff_x"] - 0.5, panel["cutoff_x"] - 0.5],
            [y0, y1],
            color="#4d4d4d",
            linewidth=1.0,
            alpha=0.9,
        )
        ax.add_patch(
            Rectangle(
                (-0.5, y0),
                row.shape[1],
                row_height,
                facecolor="none",
                edgecolor="#1f1f1f",
                linewidth=0.85,
                zorder=5,
            )
        )

    ax.set_yticks(y_centers)
    ax.set_yticklabels(
        [TASK_LABELS["wikitext2"], TASK_LABELS["mathqa"], TASK_LABELS["wikitext2"], TASK_LABELS["mathqa"]],
        fontsize=12.5,
        fontweight="bold",
    )
    num_bins = len(left_data["rows"]["wikitext2"])
    xticks = [0, left_data["cutoff_x"], num_bins - 1]
    xticklabels = ["0", "Compression Ratio 0.2", str(left_data["full_rank"] - 1)]
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels, fontsize=11.5, fontweight="bold")
    ax.tick_params(axis="both", length=0)
    ax.tick_params(axis="x", pad=4)
    ax.set_xlabel("SVD rank", fontsize=13, fontweight="bold", labelpad=9)
    ax.set_xlim(-0.5, num_bins - 0.5)
    ax.set_ylim(y_bottoms[-1] + row_height + 0.02, -0.08)
    for spine in ax.spines.values():
        spine.set_visible(False)

    label_transform = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(
        0.5,
        y_bottoms[0] - 0.07,
        CALIB_LABELS.get(args.left_calibration, args.left_calibration),
        transform=label_transform,
        ha="center",
        va="center",
        fontsize=13.0,
        fontweight="bold",
        color="#444444",
    )
    ax.text(
        0.5,
        y_bottoms[2] - 0.07,
        CALIB_LABELS.get(args.right_calibration, args.right_calibration),
        transform=label_transform,
        ha="center",
        va="center",
        fontsize=13.0,
        fontweight="bold",
        color="#444444",
    )

    cbar = fig.colorbar(images[-1], ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label("Connection sensitivity", fontsize=12.0, fontweight="bold")
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["low", "high"])
    cbar.ax.tick_params(labelsize=11.5)
    plt.setp(cbar.ax.get_yticklabels(), fontweight="bold")

    png_path = output_dir / f"{args.output_name}.png"
    pdf_path = output_dir / f"{args.output_name}.pdf"
    csv_path = output_dir / f"{args.output_name}_plot.csv"
    meta_path = output_dir / f"{args.output_name}_metadata.json"

    fig.savefig(png_path, dpi=args.dpi)
    fig.savefig(pdf_path)
    write_plot_csv(
        csv_path,
        (args.left_calibration, left_data),
        (args.right_calibration, right_data),
    )

    left_summary = left_data["summary_lookup"]
    right_summary = right_data["summary_lookup"]
    metadata = {
        "module": module,
        "left_json": args.left_json,
        "right_json": args.right_json,
        "left_calibration": args.left_calibration,
        "right_calibration": args.right_calibration,
        "smooth": args.smooth,
        "bin_size": args.bin_size,
        "lower_percentile": args.lower_percentile,
        "upper_percentile": args.upper_percentile,
        "gamma": args.gamma,
        "floor": args.floor,
        "post_floor_global_rescale": True,
        "figure_png": str(png_path),
        "figure_pdf": str(pdf_path),
        "plot_csv": str(csv_path),
        "panels": {
            args.left_calibration: {
                task: {
                    "outside_cutoff_grad_mass_pct": left_summary[task]["outside_cutoff_grad_mass_pct"]
                }
                for task in left_data["ordered_tasks"]
            },
            args.right_calibration: {
                task: {
                    "outside_cutoff_grad_mass_pct": right_summary[task]["outside_cutoff_grad_mass_pct"]
                }
                for task in right_data["ordered_tasks"]
            },
        },
    }
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Wrote figure: {pdf_path}")
    print(f"Wrote plot CSV: {csv_path}")
    print(f"Selected module: {module}")


if __name__ == "__main__":
    main()
