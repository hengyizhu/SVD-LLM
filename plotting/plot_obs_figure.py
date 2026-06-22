import argparse
import shutil
import subprocess
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader, PdfWriter, Transformation
from pypdf._page import PageObject
from reportlab.pdfgen import canvas


DEFAULT_PANELS = [
    ("(a)", "outputs/calib_matrix/figures/calibration_transfer_heatmap.pdf", 270.0),
    ("(b)", "outputs/whitened_rank_gradient_comparison/figures/rank_gradient_calib_comparison.pdf", 285.0),
    ("(c)", "outputs/wikitext2_ppl_trace/figures/wikitext2_ppl_spike.pdf", 215.0),
]


def add_labels(page, labels, page_width, page_height, y, font_size):
    stream = BytesIO()
    label_canvas = canvas.Canvas(stream, pagesize=(page_width, page_height))
    label_canvas.setFont("Helvetica-Bold", font_size)
    for label, x_center in labels:
        label_canvas.drawCentredString(x_center, y, label)
    label_canvas.save()
    stream.seek(0)
    overlay = PdfReader(stream).pages[0]
    page.merge_page(overlay)


def translate_page(page, dx, dy, width, height):
    new_page = PageObject.create_blank_page(width=width, height=height)
    new_page.merge_transformed_page(
        page,
        Transformation().translate(dx, dy),
        expand=False,
    )
    return new_page


def render_preview(pdf_path, png_path, dpi):
    gs = shutil.which("gs")
    if gs is None:
        return False
    subprocess.run(
        [
            gs,
            "-dSAFER",
            "-dBATCH",
            "-dNOPAUSE",
            "-sDEVICE=png16m",
            f"-r{dpi}",
            f"-sOutputFile={png_path}",
            str(pdf_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="outputs/obs")
    parser.add_argument("--output_name", type=str, default="obs")
    parser.add_argument("--page_width", type=float, default=810.0)
    parser.add_argument("--page_height", type=float, default=245.0)
    parser.add_argument("--margin_x", type=float, default=8.0)
    parser.add_argument("--gap", type=float, default=5.0)
    parser.add_argument("--content_y", type=float, default=31.0)
    parser.add_argument("--content_height", type=float, default=202.0)
    parser.add_argument("--label_y", type=float, default=15.0)
    parser.add_argument("--panel_c_x_offset", type=float, default=-5.0)
    parser.add_argument("--label_font_size", type=float, default=15.0)
    parser.add_argument("--label_c_x_offset", type=float, default=0.0)
    parser.add_argument("--trim_right", type=float, default=8.0)
    parser.add_argument(
        "--panel_b_x_offset",
        type=float,
        default=0.0,
        help="Move panel (b) horizontally without changing panel (a). Negative values move it closer to (a).",
    )
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    page = PageObject.create_blank_page(width=args.page_width, height=args.page_height)
    labels = []
    x = args.margin_x
    right_edge = args.margin_x

    for panel_idx, (label, path, target_width) in enumerate(DEFAULT_PANELS):
        source = PdfReader(path).pages[0]
        source_width = float(source.mediabox.width)
        source_height = float(source.mediabox.height)
        scale = min(target_width / source_width, args.content_height / source_height)
        draw_width = source_width * scale
        draw_height = source_height * scale
        y = args.content_y + 0.5 * (args.content_height - draw_height)
        draw_x = x
        if panel_idx == 1:
            draw_x += args.panel_b_x_offset
        elif panel_idx == 2:
            draw_x += args.panel_c_x_offset
        page.merge_transformed_page(
            source,
            Transformation().scale(scale).translate(draw_x, y),
            expand=False,
        )
        label_x = draw_x + 0.5 * draw_width
        if panel_idx == 2:
            label_x += args.label_c_x_offset
        labels.append((label, label_x))
        right_edge = max(right_edge, draw_x + draw_width, label_x + args.label_font_size)
        x += target_width + args.gap

    final_width = min(args.page_width, right_edge + args.trim_right)
    page = translate_page(page, 0.0, 0.0, final_width, args.page_height)
    add_labels(page, labels, final_width, args.page_height, args.label_y, args.label_font_size)

    pdf_path = output_dir / f"{args.output_name}.pdf"
    png_path = output_dir / f"{args.output_name}.png"
    writer = PdfWriter()
    writer.add_page(page)
    with open(pdf_path, "wb") as f:
        writer.write(f)

    if render_preview(pdf_path, png_path, args.dpi):
        print(f"Wrote preview: {png_path}")
    else:
        print("Ghostscript not found; skipped PNG preview.")
    print(f"Wrote figure: {pdf_path}")


if __name__ == "__main__":
    main()
