"""Builds the storyboard PDF from a finished run: each step's image with its sentence.

Usage:
    python src/storyboard.py runs/20261207-141949
    python src/storyboard.py            (uses the newest run)
"""

import argparse
import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

# Landscape letter, 3 panels across and 2 down: 6 steps per page.
PAGE_W, PAGE_H = landscape(letter)
MARGIN = 30
COLS, ROWS = 3, 2
GUTTER_X, GUTTER_Y = 18, 14
CELL_W = (PAGE_W - 2 * MARGIN - (COLS - 1) * GUTTER_X) / COLS
CELL_H = (PAGE_H - 2 * MARGIN - (ROWS - 1) * GUTTER_Y) / ROWS
IMAGE_GAP = 6                    # space between an image and its sentence
TEXT_H = 66                      # room kept under each image for its sentence
IMAGE_SIZE = min(CELL_W, CELL_H - IMAGE_GAP - TEXT_H)


def build(run_dir: Path, pdf_path: Path | None = None) -> Path:
    """Write the storyboard for run_dir and return the PDF's path."""
    run_dir = Path(run_dir)
    steps = [
        json.loads(line)
        for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not steps:
        raise ValueError(f"{run_dir / 'log.jsonl'} has no steps.")
    pdf_path = Path(pdf_path) if pdf_path else run_dir / "storyboard.pdf"

    pdf = canvas.Canvas(str(pdf_path), pagesize=(PAGE_W, PAGE_H))
    pdf.setTitle(run_dir.name)
    per_page = COLS * ROWS
    for index, step in enumerate(steps):
        if index and index % per_page == 0:
            pdf.showPage()
        slot = index % per_page
        col, row = slot % COLS, slot // COLS
        # Top-left corner of this panel (reportlab measures y from the bottom).
        x = MARGIN + col * (CELL_W + GUTTER_X)
        top = PAGE_H - MARGIN - row * (CELL_H + GUTTER_Y)
        # The image is centred in the panel and the sentence is set to the image's width.
        image_x = x + (CELL_W - IMAGE_SIZE) / 2
        image_bottom = top - IMAGE_SIZE

        image_file = step.get("image_file")
        if image_file and (run_dir / image_file).exists():
            pdf.drawImage(
                ImageReader(str(run_dir / image_file)),
                image_x, image_bottom, IMAGE_SIZE, IMAGE_SIZE,
                preserveAspectRatio=True, anchor="c",
            )
        else:
            # A text-only run (IMAGE_GEN off) keeps the frame so the layout stays the same.
            pdf.setStrokeGray(0.75)
            pdf.rect(image_x, image_bottom, IMAGE_SIZE, IMAGE_SIZE)

        sentence = _fit(step["sentence"], IMAGE_SIZE, TEXT_H)
        _, height = sentence.wrap(IMAGE_SIZE, TEXT_H)
        sentence.drawOn(pdf, image_x, image_bottom - IMAGE_GAP - height)

    pdf.save()
    return pdf_path


def _fit(text: str, width: float, height: float) -> Paragraph:
    """The sentence as a paragraph, in the largest font size that fits the space."""
    for size in (10, 9.5, 9, 8.5, 8, 7.5, 7):
        style = ParagraphStyle("sentence", fontName="Times-Roman", fontSize=size, leading=size * 1.22)
        paragraph = Paragraph(escape(text), style)
        if paragraph.wrap(width, height)[1] <= height:
            return paragraph
    return paragraph  # Longer than the space even at 7 pt: it runs slightly past it.


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Build a storyboard PDF from a run.")
    parser.add_argument("run", nargs="?", help="run folder (default: the newest under runs/)")
    parser.add_argument("-o", "--output", help="PDF path (default: storyboard.pdf in the run folder)")
    args = parser.parse_args()

    if args.run:
        run_dir = Path(args.run)
    else:
        runs = sorted(p.parent for p in Path("runs").glob("*/log.jsonl"))
        if not runs:
            sys.exit("No runs found under runs/.")
        run_dir = max(runs, key=lambda p: (p / "log.jsonl").stat().st_mtime)
    print(f"Storyboard: {build(run_dir, args.output)}")


if __name__ == "__main__":
    main()
