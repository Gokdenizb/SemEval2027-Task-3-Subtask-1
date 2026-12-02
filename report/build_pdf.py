"""
Render report/progress_report.md to a two-page PDF.

The script is the page layout for the progress report. It reads the
Markdown source and writes report/progress_report.pdf in Times New Roman
on US Letter paper.
"""

from __future__ import annotations

import re
from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "progress_report.md"
OUTPUT = ROOT / "progress_report.pdf"
FONTS = Path("/System/Library/Fonts/Supplemental")


class Report(FPDF):
    """Letter-size report with a short running footer."""

    def footer(self) -> None:
        """
        Print the running footer.

        Inputs:
            None. The current page number is read from the document.

        Outputs:
            A footer line at the bottom of the page.
        """
        self.set_y(-0.55)
        self.set_font("TNR", "I", 9)
        self.set_text_color(60, 60, 60)
        self.cell(
            0,
            0.2,
            f"SemEval-2027 Task 3, Subtask 1  ·  progress report  ·  {self.page_no()}",
            align="C",
        )


def build() -> Report:
    """
    Typeset the Markdown source.

    Inputs:
        None. The source path is SOURCE.

    Outputs:
        A rendered Report. The caller writes it to disk and checks that
        it occupies at most two pages.
    """
    pdf = Report(format="letter", unit="in")
    pdf.set_auto_page_break(auto=True, margin=0.65)
    pdf.set_margins(0.9, 0.72, 0.9)
    pdf.add_font("TNR", "", str(FONTS / "Times New Roman.ttf"))
    pdf.add_font("TNR", "B", str(FONTS / "Times New Roman Bold.ttf"))
    pdf.add_font("TNR", "I", str(FONTS / "Times New Roman Italic.ttf"))
    pdf.add_page()
    blocks = [block.strip() for block in SOURCE.read_text(encoding="utf-8").split("\n\n") if block.strip()]
    _title(pdf, blocks[0][2:].strip())
    _subtitle(pdf, blocks[1])
    for block in blocks[2:]:
        if block.startswith("## "):
            _heading(pdf, block[3:].strip())
        else:
            size = 10 if block.startswith(("Amigó", "Conneau", "Tahmasebi")) else 11
            _paragraph(pdf, block, size=size)
    return pdf


def _title(pdf: Report, text: str) -> None:
    """
    Draw the centered title.

    Inputs:
        pdf: The document.
        text: Title text without the Markdown mark.

    Outputs:
        None. The title is written and the cursor moves below it.
    """
    pdf.set_font("TNR", "B", 16)
    pdf.set_text_color(0, 0, 0)
    pdf.multi_cell(0, 0.28, text, align="C")
    pdf.ln(0.04)


def _subtitle(pdf: Report, text: str) -> None:
    """
    Draw the centered line under the title.

    Inputs:
        pdf: The document.
        text: Task name and date.

    Outputs:
        None. The subtitle is written below the title.
    """
    pdf.set_font("TNR", "I", 11)
    pdf.set_text_color(40, 40, 40)
    pdf.multi_cell(0, 0.2, text, align="C")
    pdf.ln(0.02)


def _heading(pdf: Report, text: str) -> None:
    """
    Draw a numbered section heading.

    Inputs:
        pdf: The document.
        text: Heading text without the Markdown mark.

    Outputs:
        None. The heading is written with space above and below.
    """
    if pdf.y > 9.7:
        pdf.add_page()
    pdf.ln(0.08)
    pdf.set_font("TNR", "B", 12)
    pdf.set_text_color(0, 0, 0)
    pdf.multi_cell(0, 0.2, text)
    pdf.ln(0.05)


def _paragraph(pdf: Report, text: str, size: int) -> None:
    """
    Draw one paragraph, honoring single asterisk italics.

    Inputs:
        pdf: The document.
        text: Paragraph text. Pairs of asterisks mark italics.
        size: Body size in points. References use a smaller size.

    Outputs:
        None. The paragraph is written and a small gap follows it.
    """
    pdf.set_font("TNR", "", size)
    pdf.set_text_color(0, 0, 0)
    line_height = 0.176 if size == 11 else 0.155
    # write accepts a fragment so italics can change inside the paragraph.
    # The final ln starts the next block a short distance below this one.
    for part, style in _spans(text):
        pdf.set_font("TNR", style, size)
        pdf.write(line_height, part)
    pdf.ln(line_height + 0.035)


def _spans(text: str) -> list[tuple[str, str]]:
    """
    Split a paragraph into roman and italic spans.

    Inputs:
        text: A paragraph. Italic regions are wrapped in single asterisks.

    Outputs:
        Pairs of text and font style, "" or "I".
    """
    pieces = re.split(r"(\*[^*]+\*)", text)
    spans = []
    for piece in pieces:
        if not piece:
            continue
        if piece.startswith("*") and piece.endswith("*"):
            spans.append((piece[1:-1], "I"))
        else:
            spans.append((piece, ""))
    return spans


def main() -> None:
    """
    Write the PDF and report its length.

    Inputs:
        None.

    Outputs:
        Prints the page count. Exits with an error if the report exceeds
        two pages.
    """
    pdf = build()
    end_page, end_y = pdf.page, pdf.y
    pdf.output(str(OUTPUT))
    if len(pdf.pages) > 2:
        raise SystemExit(f"The report is {len(pdf.pages)} pages, above the two-page limit.")
    print(f"Wrote {OUTPUT} ({len(pdf.pages)} pages, content ends on page {end_page} at y={end_y:.2f})")


if __name__ == "__main__":
    main()
