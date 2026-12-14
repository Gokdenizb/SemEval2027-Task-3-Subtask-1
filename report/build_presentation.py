"""
Generate an 18-slide, 16:9 widescreen PowerPoint presentation (report/presentation.pptx)
tailored for a 15-minute (3-speaker) NLP Project Final Presentation following all 6
required rubric sections and verified SemEval-2027 Task 3 (Subtask 1a & 1b) results.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
OUTPUT = ROOT / "presentation.pptx"

TOTAL_SLIDES = 21

# Clean academic color palette
NAVY = RGBColor(0x14, 0x28, 0x4B)
DARK_SLATE = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x47, 0x55, 0x69)
TEAL = RGBColor(0x0D, 0x7C, 0x8C)
AMBER = RGBColor(0xD9, 0x5F, 0x02)
GREEN = RGBColor(0x16, 0x7A, 0x45)
RED = RGBColor(0xB9, 0x1C, 0x1C)
LIGHT_BG = RGBColor(0xF8, 0xFA, 0xFC)
CARD_BG = RGBColor(0xF1, 0xF5, 0xF9)
CARD_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ROW_ALT = RGBColor(0xF1, 0xF5, 0xF9)
ROW_WIN = RGBColor(0xE6, 0xF4, 0xEA)
CODE_BG = RGBColor(0x0F, 0x17, 0x2A)
CODE_FG = RGBColor(0xE2, 0xE8, 0xF0)

FONT_NAME = "Calibri"
MONO_FONT = "Consolas"


def _set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, section: str, title: str, slide_num: int) -> None:
    """Consistent navy top bar, teal accent line, section tag, title, and footer."""
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.12)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    accent = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.12), Inches(13.333), Inches(0.05)
    )
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.14), Inches(12.0), Inches(0.9))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = section.upper()
    r0.font.name = FONT_NAME
    r0.font.size = Pt(11)
    r0.font.bold = True
    r0.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)

    p1 = tf.add_paragraph()
    r1 = p1.add_run()
    r1.text = title
    r1.font.name = FONT_NAME
    r1.font.size = Pt(24)
    r1.font.bold = True
    r1.font.color.rgb = WHITE

    ft = slide.shapes.add_textbox(Inches(0.6), Inches(7.12), Inches(12.133), Inches(0.28))
    ftf = ft.text_frame
    ftf.margin_left = ftf.margin_right = ftf.margin_top = ftf.margin_bottom = 0
    fp = ftf.paragraphs[0]
    fr = fp.add_run()
    fr.text = (
        f"SemEval-2027 Task 3 (Subtask 1a & 1b)  |  "
        f"G. Bayık · E. Bulut · M. Çelebi"
        f"                                                                "
        f"Slide {slide_num} / {TOTAL_SLIDES}"
    )
    fr.font.name = FONT_NAME
    fr.font.size = Pt(10)
    fr.font.color.rgb = MUTED


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: list[str],
    *,
    accent_color: RGBColor = TEAL,
    bg_color: RGBColor = CARD_BG,
    body_size: int = 14,
) -> None:
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    box.adjustments[0] = 0.04
    box.fill.solid()
    box.fill.fore_color.rgb = bg_color
    box.line.color.rgb = CARD_BORDER
    box.line.width = Pt(1)

    strip = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(left + 0.08),
        Inches(top + 0.08),
        Inches(width - 0.16),
        Inches(0.06),
    )
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent_color
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(
        Inches(left + 0.22),
        Inches(top + 0.22),
        Inches(width - 0.44),
        Inches(height - 0.34),
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p_title = tf.paragraphs[0]
    r_title = p_title.add_run()
    r_title.text = title
    r_title.font.name = FONT_NAME
    r_title.font.size = Pt(16)
    r_title.font.bold = True
    r_title.font.color.rgb = NAVY
    p_title.space_after = Pt(8)

    for bullet in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(6)
        r = p.add_run()
        r.text = bullet if bullet.startswith(("  ", "•")) else f"•  {bullet}"
        r.font.name = FONT_NAME
        r.font.size = Pt(body_size)
        r.font.color.rgb = DARK_SLATE


def _add_code_box(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    header: str,
    code_lines: list[str],
    *,
    font_size: int = 11,
) -> None:
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    box.adjustments[0] = 0.05
    box.fill.solid()
    box.fill.fore_color.rgb = CODE_BG
    box.line.color.rgb = TEAL
    box.line.width = Pt(1)

    tb = slide.shapes.add_textbox(
        Inches(left + 0.2),
        Inches(top + 0.14),
        Inches(width - 0.4),
        Inches(height - 0.26),
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = header
    r0.font.name = FONT_NAME
    r0.font.size = Pt(11.5)
    r0.font.bold = True
    r0.font.color.rgb = RGBColor(0x5E, 0xEA, 0xD4)
    p0.space_after = Pt(6)

    for line in code_lines:
        p = tf.add_paragraph()
        p.space_after = Pt(3)
        r = p.add_run()
        r.text = line
        r.font.name = MONO_FONT
        r.font.size = Pt(font_size)
        r.font.color.rgb = CODE_FG


def _add_kpi_box(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    value: str,
    label: str,
    sub: str,
    color: RGBColor,
) -> None:
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    box.adjustments[0] = 0.08
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = color
    box.line.width = Pt(2)

    tb = slide.shapes.add_textbox(
        Inches(left + 0.12),
        Inches(top + 0.09),
        Inches(width - 0.24),
        Inches(height - 0.16),
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = value
    r1.font.name = FONT_NAME
    r1.font.size = Pt(28)
    r1.font.bold = True
    r1.font.color.rgb = color

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = label
    r2.font.name = FONT_NAME
    r2.font.size = Pt(12)
    r2.font.bold = True
    r2.font.color.rgb = DARK_SLATE

    p3 = tf.add_paragraph()
    p3.alignment = PP_ALIGN.CENTER
    r3 = p3.add_run()
    r3.text = sub
    r3.font.name = FONT_NAME
    r3.font.size = Pt(10.5)
    r3.font.color.rgb = MUTED


def _add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def _style_cell(
    cell,
    text: str,
    *,
    bold: bool = False,
    size: int = 12,
    color: RGBColor = DARK_SLATE,
    bg: RGBColor | None = None,
    align: PP_ALIGN = PP_ALIGN.LEFT,
) -> None:
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    if bg is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg
    tf = cell.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT_NAME
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color


def build() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ==================================================================
    # SLIDE 1: Title Slide
    # ==================================================================
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, NAVY)

    side = s1.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.35), Inches(7.5)
    )
    side.fill.solid()
    side.fill.fore_color.rgb = TEAL
    side.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(1.0), Inches(1.4), Inches(11.4), Inches(3.5))
    tf = tb.text_frame
    tf.word_wrap = True

    p_tag = tf.paragraphs[0]
    r_tag = p_tag.add_run()
    r_tag.text = "NLP PROJECT — FINAL PRESENTATION  |  SEMEVAL-2027 TASK 3"
    r_tag.font.name = FONT_NAME
    r_tag.font.size = Pt(14)
    r_tag.font.bold = True
    r_tag.font.color.rgb = RGBColor(0x5E, 0xEA, 0xD4)
    p_tag.space_after = Pt(14)

    p_main = tf.add_paragraph()
    r_main = p_main.add_run()
    r_main.text = "Diachronic Word Sense Induction\n& Sense Dynamics Across Time"
    r_main.font.name = FONT_NAME
    r_main.font.size = Pt(42)
    r_main.font.bold = True
    r_main.font.color.rgb = WHITE
    p_main.space_after = Pt(18)

    p_sub = tf.add_paragraph()
    r_sub = p_sub.add_run()
    r_sub.text = (
        "Modeling how word meanings evolve across ten historical periods (1880–2023)\n"
        "using contextual transformer embeddings and DWUG signed-graph correlation clustering"
    )
    r_sub.font.name = FONT_NAME
    r_sub.font.size = Pt(18)
    r_sub.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    team_box = s1.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.0), Inches(5.35), Inches(11.3), Inches(1.35)
    )
    team_box.adjustments[0] = 0.08
    team_box.fill.solid()
    team_box.fill.fore_color.rgb = RGBColor(0x1E, 0x3A, 0x5F)
    team_box.line.color.rgb = TEAL
    team_box.line.width = Pt(1.2)

    ttb = s1.shapes.add_textbox(Inches(1.3), Inches(5.52), Inches(10.7), Inches(1.05))
    ttf = ttb.text_frame
    ttf.word_wrap = True
    tp0 = ttf.paragraphs[0]
    tr0 = tp0.add_run()
    tr0.text = "Team Members"
    tr0.font.name = FONT_NAME
    tr0.font.size = Pt(12)
    tr0.font.bold = True
    tr0.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)
    tp0.space_after = Pt(6)

    tp1 = ttf.add_paragraph()
    tr1 = tp1.add_run()
    tr1.text = "Gökdeniz BAYIK (B231202063)    |    Erdoğan BULUT (B221202021)    |    Mert ÇELEBİ (B221202024)"
    tr1.font.name = FONT_NAME
    tr1.font.size = Pt(16)
    tr1.font.bold = True
    tr1.font.color.rgb = WHITE

    tp2 = ttf.add_paragraph()
    tr2 = tp2.add_run()
    tr2.text = "December 2026  ·  SemEval-2027 Task 3: Subtask 1a & Subtask 1b"
    tr2.font.name = FONT_NAME
    tr2.font.size = Pt(12)
    tr2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    _add_notes(s1, "Speaker 1 (Slides 1–6): Welcome, introduce team members and project title.")

    # ==================================================================
    # SLIDE 2: Agenda & Presentation Roadmap
    # ==================================================================
    s2 = prs.slides.add_slide(blank)
    _set_bg(s2, LIGHT_BG)
    _add_header(s2, "Presentation Roadmap", "What We Built, Evaluated, and Learned", 2)

    agenda_items = [
        ("1. Project Overview", "Slides 3–6", "10-period motivation, Subtask 1a vs. 1b, WSI rule & real Swedish sense shifts (fru, fröken).", NAVY),
        ("2. Dataset & Preprocessing", "Slides 7–8", "SemEval-2027 multilingual benchmark, Swedish dev (1,983 usages), JSONL format & windowing.", TEAL),
        ("3. Methodology", "Slides 9–13", "Before vs. After architecture, XLM-R geometry, Correlation Clustering & official JSD math.", TEAL),
        ("4. Experiments & Results", "Slides 14–18", "Systematic sweep, Before vs. After gains (+0.242 F1, +0.163 ρ), and 3 diagnostic figures.", AMBER),
        ("5. Error Analysis & Discussion", "Slides 19–20", "Failure cases (suga, skär, 1880s OCR noise, F1-only trap), limitations & verification.", RED),
        ("6. Conclusion & Future Work", "Slide 21", "Key evidence-backed takeaways and roadmap (XL-LEXEME, layer fusion, 6-language submission).", GREEN),
    ]

    for idx, (sec, sl, desc, col) in enumerate(agenda_items):
        row = idx // 2
        col_i = idx % 2
        left = 0.6 + col_i * 6.25
        top = 1.45 + row * 1.82
        _add_card(
            s2,
            left,
            top,
            5.88,
            1.62,
            f"{sec}  ({sl})",
            [desc],
            accent_color=col,
            body_size=13.5,
        )

    _add_notes(
        s2,
        "Speaker 1: Briefly outline the 6 sections (6 slides per team member, ~12–13 min talk + Q&A).",
    )

    # ==================================================================
    # SLIDE 3: 1. Project Overview — Motivation & Concrete Examples
    # ==================================================================
    s3 = prs.slides.add_slide(blank)
    _set_bg(s3, LIGHT_BG)
    _add_header(s3, "1. Project Overview", "Why Model Semantic Change Across Multiple Time Periods?", 3)

    _add_card(
        s3,
        0.6,
        1.45,
        5.88,
        5.35,
        "The Limitation of Classic Two-Period Benchmarks",
        [
            "Words rarely change meaning overnight — semantic shifts unfold gradually over decades through polysemy, metaphor, and cultural change.",
            "Previous shared tasks (e.g., SemEval-2020 Task 1) only compared two coarse time slices (T1 vs. T2), collapsing a century of evolution into a single binary/scalar jump.",
            "Two-period comparison cannot distinguish a sudden 1990s shift from a slow 100-year drift, nor track individual senses rising and fading.",
            "SemEval-2027 Task 3 expands evaluation from 2 periods to 10 historical periods (1880–2023) across 6 languages.",
        ],
        accent_color=NAVY,
        body_size=14,
    )

    _add_card(
        s3,
        6.85,
        1.45,
        5.88,
        2.52,
        "Classic Example: English 'mouse'",
        [
            "1891: 'The mouse ran across the floor.' → [Sense 1: animal]",
            "1998: 'Click the mouse button to continue.' → [Sense 2: device]",
            "2004: 'The mouse was on the kitchen table.' → [1, 2] (ambiguous)",
        ],
        accent_color=TEAL,
        body_size=13.5,
    )

    _add_card(
        s3,
        6.85,
        4.22,
        5.88,
        2.58,
        "Real Benchmark Example: Swedish 'fru' & 'kvinna'",
        [
            "'fru' (wife / formal title Mrs. / noblewoman): Strong sense shift between 1912–1915 and 2006–2007 as Swedish honorific norms changed.",
            "'kvinna' (woman): Core meaning stays stable across all ten periods from 1880 to 2023.",
            "Our goal: Discover these senses automatically without a dictionary and quantify how strongly each word shifted.",
        ],
        accent_color=AMBER,
        body_size=13.5,
    )

    _add_notes(
        s3,
        "Speaker 1: Ground the task with intuitive examples (mouse, Swedish fru vs kvinna) so "
        "everyone in the room immediately grasps what diachronic word sense induction is.",
    )

    # ==================================================================
    # SLIDE 4: 1. Project Overview — Subtask 1a vs. Subtask 1b
    # ==================================================================
    s4 = prs.slides.add_slide(blank)
    _set_bg(s4, LIGHT_BG)
    _add_header(s4, "1. Project Overview", "Dual-Track Evaluation: Subtask 1a & Subtask 1b", 4)

    _add_card(
        s4,
        0.6,
        1.45,
        5.88,
        3.85,
        "Subtask 1a: Diachronic Sense Assignment",
        [
            "Task: Assign each dated usage of a target word to one or more induced sense clusters (no predefined sense inventory).",
            "Cluster IDs are arbitrary integers and restart per word — only co-membership (which usages share a sense) is evaluated.",
            "Metric: Overlapping BCubed F1 (F-cubed), computed per word and macro-averaged across words per language.",
            "Precision measures cluster purity; Recall measures sense completeness.",
        ],
        accent_color=TEAL,
        body_size=14,
    )

    _add_card(
        s4,
        6.85,
        1.45,
        5.88,
        3.85,
        "Subtask 1b: Sense Dynamics",
        [
            "Task: Estimate how each word's sense distribution evolves across consecutive time periods.",
            "Uses the exact same induced sense IDs from Subtask 1a, split into per-period distributions P_t(s).",
            "Change Score: Jensen–Shannon distance (base 2) between consecutive active periods (P_t, P_{t+1}).",
            "Metric: Spearman's rank correlation (ρ) across all qualifying (word, period_t, period_{t+1}) pairs per language.",
        ],
        accent_color=AMBER,
        body_size=14,
    )

    _add_card(
        s4,
        0.6,
        5.55,
        12.133,
        1.32,
        "Crucial Architectural Coupling",
        [
            "Per the official Codabench evaluator (ChangeIsKey/semeval2027-task3), Subtask 1a and 1b are scored from ONE shared submission file (<LANG>_subtask1.jsonl). A clustering that over-merges into 1 cluster can score high on 1a F1 while completely failing 1b!",
        ],
        accent_color=NAVY,
        body_size=13.5,
    )

    _add_notes(
        s4,
        "Speaker 1: Emphasize the coupling between Track 1a and Track 1b — this foreshadows the "
        "exact tradeoff and breakthrough we present in Section 4.",
    )

    # ==================================================================
    # SLIDE 5: 1. Project Overview — Do We Know What Each Sense Means?
    # ==================================================================
    s5_wsi = prs.slides.add_slide(blank)
    _set_bg(s5_wsi, LIGHT_BG)
    _add_header(s5_wsi, "1. Project Overview", "Do We Know What Each Sense Means? (Official SemEval-2027 Rule)", 5)

    _add_card(
        s5_wsi,
        0.6,
        1.42,
        12.133,
        1.52,
        "Official SemEval-2027 Task 3 Specification (changeiskey.org/event/2027-semeval/)",
        [
            '"The objective of Subtask 1 is to discover how the meanings of a word evolve over time without access to predefined sense inventories... The sense identifiers themselves are arbitrary; only the grouping of usages is evaluated."',
        ],
        accent_color=NAVY,
        body_size=14,
    )

    _add_card(
        s5_wsi,
        0.6,
        3.18,
        5.88,
        3.68,
        "Subtask 1 (Our Project): Unsupervised WSI",
        [
            "Input: Sentences + target word + publication year — NO dictionary or sense glosses.",
            "Output: Arbitrary numeric cluster IDs ([1], [2], [3], ...) grouping usages that express the same meaning.",
            "Neither BCubed F1 (1a) nor JSD + Spearman ρ (1b) requires dictionary names — only consistent grouping across all 10 periods.",
            "Human interpretation: To explain induced clusters in a report or presentation, we inspect representative sentences inside each cluster.",
        ],
        accent_color=TEAL,
        body_size=13.5,
    )

    _add_card(
        s5_wsi,
        6.85,
        3.18,
        5.88,
        3.68,
        "Why Does definitions.jsonl Exist? (Subtask 2)",
        [
            "SemEval-2027 Task 3 also includes Subtask 2 (Hypothesis-Driven Change Detection), a separate supervised/zero-shot binary task.",
            "definitions.jsonl provides only ONE target sense definition per word (not a full dictionary of all senses) for 0/1 matching.",
            "In Subtask 1, definitions are strictly ignored by our encoder and clusterer to follow the unsupervised WSI rules.",
        ],
        accent_color=AMBER,
        body_size=13.5,
    )

    _add_notes(
        s5_wsi,
        "Speaker 1: Proactively answer the most common Q&A question — why cluster IDs are just "
        "numbers [1], [2], [3] instead of dictionary names, and how Subtask 1 differs from Subtask 2.",
    )

    # ==================================================================
    # SLIDE 6: 1. Project Overview — Real Swedish Sense-Shift Examples
    # ==================================================================
    s6_ex = prs.slides.add_slide(blank)
    _set_bg(s6_ex, LIGHT_BG)
    _add_header(s6_ex, "1. Project Overview", "How a Sense Changes Across Time: Real Swedish Dev Examples", 6)

    _add_card(
        s6_ex,
        0.6,
        1.42,
        6.0,
        4.1,
        "Example A: 'fru'  (Formal Title 'Mrs.' → Strictly 'Wife')",
        [
            "1880–1915 (~45% Title / ~45% Wife):",
            '  1912 [gold=1]: "Fru amtsrådinnan var den enda..." ("Mrs. County Councillor...")',
            '  1881 [gold=1,5]: "Hos en fru Butler i Foxhill..." ("At a Mrs. Butler\'s...")',
            "2006–2023 (~95% Wife — 29–30/30 usages per period):",
            '  2007 [gold=5]: "Min fru har alltid varit nervös för att flyga..." ("My wife...")',
            "Why: Sweden abolished formal titles (du-reformen) → huge JSD jump at 1915 → 2006.",
        ],
        accent_color=AMBER,
        body_size=12.8,
    )

    _add_card(
        s6_ex,
        6.8,
        1.42,
        5.93,
        4.1,
        "Example B: 'fröken'  ('Miss' → 'Female Schoolteacher')",
        [
            "1880–1915 (Dominated by formal title 'Miss'):",
            '  1897 [gold=4]: "Anstälda äro fröken Gerda Grönberg..." ("Employed are Miss Gerda Grönberg...")',
            "2006–2023 (Growth of 'Schoolteacher' sense):",
            '  2011 [gold=5]: "Minns när man gick i skolan så rullade fröken in en tv i klassrummet..." ("...the teacher rolled a TV into the classroom...")',
            "Track 1b signal: 'Miss' shrinks while 'schoolteacher' rises → sustained non-zero JSD across periods.",
        ],
        accent_color=TEAL,
        body_size=12.8,
    )

    _add_card(
        s6_ex,
        0.6,
        5.72,
        12.133,
        1.18,
        "Contrast: Stable Word 'kvinna' ('Woman')",
        [
            "Keeps the same core meaning from 1880 to 2023 → its sense distribution stays nearly flat across all 10 periods → JSD ≈ 0 (ranked last in semantic change).",
        ],
        accent_color=GREEN,
        body_size=13.5,
    )

    _add_notes(
        s6_ex,
        "Speaker 1: Walk through the real Swedish sentences for fru (1912 vs 2007) and fröken "
        "(1897 vs 2011) contrasted with stable kvinna — makes Track 1b JSD completely intuitive.",
    )

    # ==================================================================
    # SLIDE 7: 2. Dataset — Benchmark Scope & Swedish Dev Set
    # ==================================================================
    s5 = prs.slides.add_slide(blank)
    _set_bg(s5, LIGHT_BG)
    _add_header(s5, "2. Dataset", "SemEval-2027 Benchmark & Swedish Development Split", 7)

    _add_kpi_box(s5, 0.6, 1.42, 2.85, 1.32, "6", "Languages", "SV, EN, IT, ES, NL, RU", NAVY)
    _add_kpi_box(s5, 3.7, 1.42, 2.85, 1.32, "1,983", "SV Dev Usages", "10 target words (1880–2023)", TEAL)
    _add_kpi_box(s5, 6.8, 1.42, 2.85, 1.32, "10", "Time Periods", "5 historical + 5 modern", AMBER)
    _add_kpi_box(s5, 9.9, 1.42, 2.83, 1.32, "60", "Official 1b Pairs", "Filtered by n ≥ 10 per period", GREEN)

    _add_card(
        s5,
        0.6,
        2.98,
        5.88,
        3.88,
        "Benchmark Source & Annotation Protocol",
        [
            "Source: SemEval-2027 Task 3 ('Change Is Key!'), ~120,000 human annotations across 140 target words.",
            "Language targets: Swedish (40 test + 10 dev), English (30), Italian/Spanish/Dutch/Russian (15 each).",
            "Annotation: Every usage is annotated by ≥3 human annotators; gold labels in subtask1.jsonl are adjudicated sense ID lists (e.g., [3] or [1, 2]).",
            "Split discipline: Unsupervised WSI — zero supervised training. Swedish dev (data/raw/SV/) is used strictly for tuning and error analysis.",
        ],
        accent_color=NAVY,
        body_size=13.5,
    )

    _add_card(
        s5,
        6.85,
        2.98,
        5.88,
        3.88,
        "Temporal Distribution of Swedish Dev Words",
        [
            "Ten explicit period_label bins: 1880-1883, 1888-1891, 1896-1899, 1904-1907, 1912-1915, 2006-2007, 2010-2011, 2014-2015, 2018-2019, 2022-2023.",
            "Full 10-period span (5 words, ~270–290 usages each): fru, fröken, herre, kvinna, motiv.",
            "Modern-only 5-period span (4 words, 2006–2023): dumpa, exportera, förort, suga (~130–150 usages each).",
            "Historical-only 5-period span (1 word, 1880–1915): skär (98 usages).",
        ],
        accent_color=TEAL,
        body_size=13.5,
    )

    _add_notes(
        s5,
        "Speaker 1: Explain the uneven temporal coverage (5 full-span vs 4 modern-only vs 1 "
        "historical-only word) — this explains why some words have 9 transitions and others 4.",
    )

    # ==================================================================
    # SLIDE 6: 2. Dataset — Real Data Sample & Preprocessing Pipeline
    # ==================================================================
    s6 = prs.slides.add_slide(blank)
    _set_bg(s6, LIGHT_BG)
    _add_header(s6, "2. Dataset & Preprocessing", "Raw Input Format, Target Alignment & Windowing", 8)

    _add_code_box(
        s6,
        0.6,
        1.42,
        12.133,
        1.78,
        "Real Swedish Dev Row (data/raw/SV/usages.jsonl  +  subtask1.jsonl)",
        [
            '{"word": "kvinna", "sentence_id": "137d9286_62_69", "period_label": "1880-1883", "year": "1883",',
            ' "start": 62, "end": 69, "text": "nesliga lif medelst sjelfmord ; och ett stort antal olyckliga kvinnor ..."}',
            "",
            'Gold label (subtask1.jsonl):  {"word": "kvinna", "period_label": "1880-1883", "sentence_id": "137d9286_62_69", "label": [3]}',
        ],
        font_size=11,
    )

    _add_card(
        s6,
        0.6,
        3.45,
        5.88,
        3.4,
        "Target Span Alignment & Windowing",
        [
            "Exclusive character spans (start:end) map inflected forms (e.g., 'kvinnor' for lemma 'kvinna') directly to SentencePiece token offsets.",
            "256-token target-centered window (select_window): Long historical passages are cropped around the target so it is never dropped.",
            "Strict validation: Duplicate usage_ids and unaligned spans raise explicit errors before encoding.",
        ],
        accent_color=TEAL,
        body_size=13.5,
    )

    _add_card(
        s6,
        6.85,
        3.45,
        5.88,
        3.4,
        "Data Challenges & Anti-Leakage Rules",
        [
            "19th-century OCR & archaic orthography: Real 1880s texts contain noisy tokens ('mordeHglarnes4', 'vilklä<ld', 'sjelfmord', 'öfver').",
            "No temporal leakage: Neither year nor period_label is passed to the encoder or clusterer; timestamps enter only after sense induction.",
            "Unified loader (data/load.py): Handles JSONL, JSON, CSV, TSV across all 6 languages with automatic language inference.",
        ],
        accent_color=AMBER,
        body_size=13.5,
    )

    _add_notes(
        s6,
        "Speaker 1 wraps up: Show a real 1883 Swedish sentence with archaic spelling ('lif', 'sjelfmord') "
        "and hand off to Speaker 2 for Methodology.",
    )

    # ==================================================================
    # SLIDE 7: 3. Methodology — End-to-End Pipeline Architecture
    # ==================================================================
    s7 = prs.slides.add_slide(blank)
    _set_bg(s7, LIGHT_BG)
    _add_header(s7, "3. Methodology", "End-to-End System Architecture & Codebase Design", 9)

    stages = [
        ("1. Load & Align", "JSONL/TSV loader\nChar span →\n256-tok window", NAVY),
        ("2. Encode & Cache", "Frozen XLM-R-large\nTarget mean pool\nValidated .npz", TEAL),
        ("3. Geometry", "L2 normalization\ncentering: false\nCosine matrix d_ij", TEAL),
        ("4. Sense Induction", "DWUG Signed-Graph\nCorrelation Cluster\nMin-size merge", AMBER),
        ("5. Dynamics & ZIP", "Per-period P_t(s)\nConsecutive JSD\nCodabench ZIP", GREEN),
    ]

    x_start = 0.55
    box_w = 2.22
    gap = 0.28
    for idx, (st_title, st_body, st_color) in enumerate(stages):
        left = x_start + idx * (box_w + gap)
        shp = s7.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(1.52), Inches(box_w), Inches(1.82)
        )
        shp.adjustments[0] = 0.08
        shp.fill.solid()
        shp.fill.fore_color.rgb = st_color
        shp.line.fill.background()

        stb = s7.shapes.add_textbox(
            Inches(left + 0.12), Inches(1.65), Inches(box_w - 0.24), Inches(1.55)
        )
        stf = stb.text_frame
        stf.word_wrap = True
        p0 = stf.paragraphs[0]
        p0.alignment = PP_ALIGN.CENTER
        r0 = p0.add_run()
        r0.text = st_title
        r0.font.name = FONT_NAME
        r0.font.size = Pt(14)
        r0.font.bold = True
        r0.font.color.rgb = WHITE
        p0.space_after = Pt(8)

        p1 = stf.add_paragraph()
        p1.alignment = PP_ALIGN.CENTER
        r1 = p1.add_run()
        r1.text = st_body
        r1.font.name = FONT_NAME
        r1.font.size = Pt(12)
        r1.font.color.rgb = RGBColor(0xF1, 0xF5, 0xF9)

        if idx < len(stages) - 1:
            arr = s7.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW,
                Inches(left + box_w + 0.04),
                Inches(2.30),
                Inches(0.20),
                Inches(0.28),
            )
            arr.fill.solid()
            arr.fill.fore_color.rgb = MUTED
            arr.line.fill.background()

    _add_card(
        s7,
        0.6,
        3.68,
        5.88,
        3.2,
        "Modular Package Structure (src/semeval_dwsi/)",
        [
            "data/ — Usage/Assignment schemas, multi-format loader, target alignment.",
            "embeddings/ — Frozen TargetEncoder, layer extraction, .npz cache with signature check.",
            "clustering/ — Geometry, Agglomerative + Correlation + k-NN Modularity, relabeling.",
            "dynamics/ & metrics/ — Period binning, distributions, JSD, BCubed & official Spearman.",
        ],
        accent_color=NAVY,
        body_size=13,
    )

    _add_card(
        s7,
        6.85,
        3.68,
        5.88,
        3.2,
        "CLI Workflow (scripts/)",
        [
            "encode.py — One-time GPU/CPU encoding pass into a reusable .npz matrix.",
            "evaluate_dev.py — Threshold grid search reporting Track 1a F1 & official 1b ρ.",
            "sweep_experiments.py — Fast cache-only benchmark across geometry & clustering.",
            "predict_dynamics.py & plot_dynamics.py — Official Codabench ZIP + report figures.",
        ],
        accent_color=TEAL,
        body_size=13,
    )

    _add_notes(
        s7,
        "Speaker 2: Introduce the modular architecture and emphasize that separating "
        "encoding (.npz cache) from clustering lets us benchmark 150+ configs in seconds without torch.",
    )

    # ==================================================================
    # SLIDE 10: 3. Methodology — System Architecture: Before vs. After
    # ==================================================================
    s10_arch = prs.slides.add_slide(blank)
    _set_bg(s10_arch, LIGHT_BG)
    _add_header(
        s10_arch,
        "3. Methodology (Architecture Comparison)",
        "System Architecture: Before vs. After & Performance Jump",
        10,
    )

    def _draw_pipeline_row(
        slide,
        y_top: float,
        row_label: str,
        label_color: RGBColor,
        boxes: list[tuple[str, str, RGBColor]],
    ) -> None:
        lbl = slide.shapes.add_textbox(Inches(0.55), Inches(y_top - 0.30), Inches(12.2), Inches(0.28))
        ltf = lbl.text_frame
        ltf.margin_left = ltf.margin_top = 0
        lp = ltf.paragraphs[0]
        lr = lp.add_run()
        lr.text = row_label
        lr.font.name = FONT_NAME
        lr.font.size = Pt(12.5)
        lr.font.bold = True
        lr.font.color.rgb = label_color

        x0 = 0.55
        bw = 2.22
        gp = 0.28
        for idx, (bt, bb, bc) in enumerate(boxes):
            left = x0 + idx * (bw + gp)
            shp = slide.shapes.add_shape(
                MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(y_top), Inches(bw), Inches(1.42)
            )
            shp.adjustments[0] = 0.08
            shp.fill.solid()
            shp.fill.fore_color.rgb = bc
            shp.line.fill.background()

            btb = slide.shapes.add_textbox(
                Inches(left + 0.10), Inches(y_top + 0.10), Inches(bw - 0.20), Inches(1.22)
            )
            btf = btb.text_frame
            btf.word_wrap = True
            p0 = btf.paragraphs[0]
            p0.alignment = PP_ALIGN.CENTER
            r0 = p0.add_run()
            r0.text = bt
            r0.font.name = FONT_NAME
            r0.font.size = Pt(12.5)
            r0.font.bold = True
            r0.font.color.rgb = WHITE
            p0.space_after = Pt(4)

            p1 = btf.add_paragraph()
            p1.alignment = PP_ALIGN.CENTER
            r1 = p1.add_run()
            r1.text = bb
            r1.font.name = FONT_NAME
            r1.font.size = Pt(11)
            r1.font.color.rgb = RGBColor(0xF1, 0xF5, 0xF9)

            if idx < len(boxes) - 1:
                arr = slide.shapes.add_shape(
                    MSO_SHAPE.RIGHT_ARROW,
                    Inches(left + bw + 0.04),
                    Inches(y_top + 0.58),
                    Inches(0.20),
                    Inches(0.24),
                )
                arr.fill.solid()
                arr.fill.fore_color.rgb = label_color
                arr.line.fill.background()

    _draw_pipeline_row(
        s10_arch,
        1.68,
        "BEFORE — Initial Baseline Architecture (1 Dec 2026)  |  1a F1 = 0.4847  ·  1b ρ = 0.4322  ·  Joint = 0.4585",
        RED,
        [
            ("Encoder", "Frozen XLM-R-large\nlast layer, mean pool", MUTED),
            ("Geometry (Old)", "L2 norm +\ncentering: true\n(amplifies OCR drift)", RED),
            ("Clustering (Old)", "Agglomerative\naverage linkage\nt = 0.9365", RED),
            ("Selection (Old)", "Track 1a F1-only\n(over-merge trap\nat t = 1.3422)", RED),
            ("Output (Old)", "Track 1a TSV only\nNo Track 1b\nNo official ZIP", MUTED),
        ],
    )

    _draw_pipeline_row(
        s10_arch,
        3.62,
        "AFTER — Improved Architecture (13 Dec 2026)  |  1a F1 = 0.7267  ·  1b ρ = 0.5953 (p = 5.24e-7)  ·  Joint = 0.6610",
        GREEN,
        [
            ("Encoder (Same)", "Frozen XLM-R-large\nsame .npz cache\n(zero downloads)", NAVY),
            ("Geometry (New)", "L2 norm only\ncentering: false\n(removes era bias)", TEAL),
            ("Clustering (New)", "DWUG Signed-Graph\nCorrelation Cluster\nW_ij = 0.0222 − d_ij", GREEN),
            ("Selection (New)", "Joint 1a + 1b\n0.5·F1 + 0.5·ρ\n(official 60 pairs)", TEAL),
            ("Output (New)", "Track 1a + 1b TSV\n+ Official Codabench\nsubmission.zip", GREEN),
        ],
    )

    # Bottom delta KPI strip showing exact performance increase
    _add_kpi_box(s10_arch, 0.55, 5.42, 3.85, 1.42, "+0.242", "Track 1a BCubed F1 Gain", "0.4847 → 0.7267 (+49.9% rel.)", TEAL)
    _add_kpi_box(s10_arch, 4.74, 5.42, 3.85, 1.42, "+0.163", "Official 1b Spearman ρ Gain", "0.4322 → 0.5953 (p = 5.24e-7)", AMBER)
    _add_kpi_box(s10_arch, 8.93, 5.42, 3.85, 1.42, "+0.203", "Joint Score Gain (1a + 1b)", "0.4585 → 0.6610 (same vectors!)", GREEN)

    _add_notes(
        s10_arch,
        "Speaker 2: Visually compare every stage of the old pipeline (top, red) vs the new pipeline "
        "(bottom, green) — highlight that the encoder stayed identical while geometry, clustering, "
        "and selection drove +0.242 F1 and +0.163 Spearman rho.",
    )

    # ==================================================================
    # SLIDE 11: 3. Methodology — Contextual Encoding & Geometry Discovery
    # ==================================================================
    s8 = prs.slides.add_slide(blank)
    _set_bg(s8, LIGHT_BG)
    _add_header(s8, "3. Methodology", "Contextual Embeddings & Why Disabling Centering Matters", 11)

    _add_card(
        s8,
        0.6,
        1.45,
        5.88,
        5.38,
        "Frozen Multilingual Encoder (xlm-roberta-large)",
        [
            "Covers all 6 SemEval-2027 languages with a single 550M-parameter transformer checkpoint (hidden dim = 1024).",
            "For each usage, we extract hidden states at the subword positions overlapping the target span [start:end] and mean-pool them.",
            "Embeddings are saved in an .npz cache tagged with (model_name, layer, pooling, max_length) — downstream scripts refuse mismatched caches.",
            "All 10 periods of a (language, target) are pooled before clustering so sense IDs stay comparable across 1880–2023.",
        ],
        accent_color=NAVY,
        body_size=14,
    )

    _add_card(
        s8,
        6.85,
        1.45,
        5.88,
        2.55,
        "Old Geometry: Per-Word Mean Centering (centering: true)",
        [
            "Original idea: Subtract each word's mean vector across all periods and re-normalize to remove the shared lemma direction.",
            "Hidden flaw: On frozen MLM vectors, subtracting the mean leaves 19th-century OCR & archaic style as a huge residual axis — splitting stable words by era instead of sense!",
        ],
        accent_color=RED,
        body_size=13.5,
    )

    _add_card(
        s8,
        6.85,
        4.25,
        5.88,
        2.58,
        "New Geometry: Raw L2-Normalized Cosine (centering: false)",
        [
            "Keeping L2-normalized target vectors without mean subtraction preserves true semantic density.",
            "Pairwise cosine distances live in a tighter band (~0.005–0.035), where genuine sense boundaries stand out cleanly.",
            "Empirical proof: 10 out of 10 top configurations in our sweep had centering = false (+0.124 Joint score gain alone).",
        ],
        accent_color=GREEN,
        body_size=13.5,
    )

    _add_notes(
        s8,
        "Speaker 2: This is one of our biggest scientific discoveries — explain intuitively why "
        "mean-centering hurts diachronic MLM embeddings when historical OCR noise is present.",
    )

    # ==================================================================
    # SLIDE 9: 3. Methodology — Clustering Algorithms Compared
    # ==================================================================
    s9 = prs.slides.add_slide(blank)
    _set_bg(s9, LIGHT_BG)
    _add_header(s9, "3. Methodology", "Sense Induction: Agglomerative vs. Graph Clustering", 12)

    _add_card(
        s9,
        0.6,
        1.45,
        3.85,
        5.38,
        "Agglomerative (Baseline)",
        [
            "Builds a hierarchical dendrogram from cosine distances (average or complete linkage) and cuts at threshold τ.",
            "Limitation: Greedy bottom-up merges are irreversible — early noisy merges cannot be undone.",
            "Sensitive to chaining across bridge usages; struggles to separate polysemous words without over-splitting monosemous ones.",
            "Best uncentered result (t=0.0222): F1 = 0.7223, Official 1b ρ = 0.4432.",
        ],
        accent_color=MUTED,
        body_size=13.5,
    )

    _add_card(
        s9,
        4.74,
        1.45,
        3.85,
        5.38,
        "Correlation Clustering (Winner)",
        [
            "Standard DWUG objective for Lexical Semantic Change:",
            "  W_ij = τ − d_ij",
            "Pairs closer than τ have positive weight (attract); pairs farther than τ have negative weight (repel).",
            "Vectorized solver (np.bincount + matrix cross-weights) iteratively moves nodes and merges communities to maximize within-cluster signed affinity.",
            "Result (t=0.0222): F1 = 0.7267, Official 1b ρ = 0.5953 (+0.152 over agg!).",
        ],
        accent_color=GREEN,
        body_size=13.5,
    )

    _add_card(
        s9,
        8.88,
        1.45,
        3.85,
        5.38,
        "k-NN Modularity & Post-Processing",
        [
            "Also implemented symmetric k-NN cosine similarity graph with Newman–Girvan modularity optimization (k ∈ {10, 15, 25}).",
            "Post-processing applied uniformly to all methods:",
            "  • Cap at max_clusters = 10.",
            "  • Merge clusters smaller than min_cluster_size (2) to nearest centroid.",
            "  • Renumber IDs 1..K by descending size; optional second_sense rule tested and kept off.",
        ],
        accent_color=TEAL,
        body_size=13.5,
    )

    _add_notes(
        s9,
        "Speaker 2: Explain the signed-graph equation W_ij = τ - d_ij — it is simple, principled, "
        "and the standard clustering formulation in the DWUG semantic change literature.",
    )

    # ==================================================================
    # SLIDE 10: 3. Methodology — Track 1b Math & Official Alignment
    # ==================================================================
    s10 = prs.slides.add_slide(blank)
    _set_bg(s10, LIGHT_BG)
    _add_header(s10, "3. Methodology", "Subtask 1b Sense Dynamics & Official Codabench Alignment", 13)

    _add_card(
        s10,
        0.6,
        1.45,
        6.25,
        5.38,
        "Exact Official Subtask 1b Pipeline (ChangeIsKey/semeval2027-task3)",
        [
            "1. Fractional Sense Counts: Each usage in period t with label set L adds 1/|L| to each sense s ∈ L.",
            "2. Per-Period Distribution: Normalize counts over the union of senses in consecutive active periods (t, t+1) to form P_t and P_{t+1}.",
            "3. Consecutive Jensen–Shannon Distance (base 2):",
            "   JSD_dist(P_t, P_{t+1}) = sqrt( 0.5·KL(P_t || M) + 0.5·KL(P_{t+1} || M) )",
            "   where M = 0.5·(P_t + P_{t+1}), bounded in [0, 1].",
            "4. Instance Filter: Keep only consecutive pairs where both gold periods have ≥ 10 usages (60 pairs on Swedish dev).",
            "5. Ranking Metric: Spearman's ρ across all qualifying (word, p_t, p_{t+1}) pairs in each language.",
        ],
        accent_color=AMBER,
        body_size=13.5,
    )

    _add_code_box(
        s10,
        7.1,
        1.45,
        5.63,
        2.5,
        "Official Codabench Submission Format (submission.zip)",
        [
            "submission.zip  (no enclosing folder)",
            "├── SV_subtask1.jsonl",
            "├── EN_subtask1.jsonl",
            "└── ...",
            "",
            '{"word": "fru", "sentence_id": "...", "label": [1]}',
        ],
        font_size=11.5,
    )

    _add_card(
        s10,
        7.1,
        4.2,
        5.63,
        2.63,
        "Standalone Dynamics Report & Smoothing",
        [
            "In addition to exact official scoring (score_dynamics_official), predict_dynamics.py outputs word-level rankings with small additive smoothing (α = 0.5) and per-period JSD diagnostics.",
            "Joint selection (--select-by joint): Selects thresholds maximizing 0.5·F1 + 0.5·ρ instead of F1 alone.",
        ],
        accent_color=TEAL,
        body_size=13,
    )

    _add_notes(
        s10,
        "Speaker 2: Emphasize that we checked the official ChangeIsKey GitHub evaluator and aligned "
        "every detail (JS distance vs squared JSD, min_instances=10, 60 pairs, root-level ZIP).",
    )

    # ==================================================================
    # SLIDE 11: 4. Experiments & Results — Sweep Design
    # ==================================================================
    s11 = prs.slides.add_slide(blank)
    _set_bg(s11, LIGHT_BG)
    _add_header(s11, "4. Experiments & Results", "Experimental Setup & Systematic Sweep Design", 14)

    _add_card(
        s11,
        0.6,
        1.45,
        5.88,
        5.38,
        "Controlled Evaluation Protocol",
        [
            "Dataset: Swedish development set (data/raw/SV/usages.jsonl + subtask1.jsonl, 1,983 usages, 10 words).",
            "Fixed backbone for fair ablation: Frozen xlm-roberta-large (last layer, mean target pooling, 256-token window) cached in outputs/sv_dev.npz.",
            "Metrics: Official macro BCubed F1 (Subtask 1a) + Official 60-pair Spearman ρ and two-sided p-value (Subtask 1b).",
            "Cross-check: Final winning archive (outputs/sv_submission.zip) independently scored with the official ChangeIsKey/semeval2027-task3 evaluation_utils.py.",
        ],
        accent_color=NAVY,
        body_size=14,
    )

    _add_card(
        s11,
        6.85,
        1.45,
        5.88,
        5.38,
        "What We Swept (scripts/sweep_experiments.py)",
        [
            "Vector Geometry: centering ∈ {True, False}.",
            "6 Clustering Variants: agg_average, agg_complete, correlation, knn_modularity (k ∈ {10, 15, 25}).",
            "Minimum Cluster Size: min_cluster_size ∈ {2, 4}.",
            "Adaptive Threshold Grid: 10 percentile-derived cuts per geometry + fine sweep around the peak (0.018–0.032).",
            "Multi-Sense Boundary Calibration: second_sense ∈ {False, True} across (min_cosine, max_margin) ∈ {(0.40, 0.05), (0.55, 0.05), (0.55, 0.10)}.",
        ],
        accent_color=TEAL,
        body_size=14,
    )

    _add_notes(
        s11,
        "Speaker 2: Explain that holding the embeddings fixed gives a clean, controlled ablation "
        "showing exactly how much each algorithmic decision contributes.",
    )

    # ==================================================================
    # SLIDE 12: 4. Experiments & Results — Main Before vs. After Table
    # ==================================================================
    s12 = prs.slides.add_slide(blank)
    _set_bg(s12, LIGHT_BG)
    _add_header(s12, "4. Experiments & Results", "Main Results: Old Baseline vs. New System (Swedish Dev)", 15)

    _add_kpi_box(s12, 0.6, 1.38, 3.8, 1.25, "0.7267", "Official 1a BCubed F1", "+0.242 vs. old balanced baseline", TEAL)
    _add_kpi_box(s12, 4.76, 1.38, 3.8, 1.25, "0.5953", "Official 1b Spearman ρ", "60 pairs · p = 5.24e-7 (+0.163)", AMBER)
    _add_kpi_box(s12, 8.92, 1.38, 3.8, 1.25, "0.6610", "Joint Score (1a + 1b)", "+0.203 gain (zero new downloads)", GREEN)

    headers = ["System Variant", "Center", "Method", "Threshold", "1a F1", "1b ρ (60 pairs)", "p-value", "Joint"]
    rows_data = [
        ["Old default (untuned)", "True", "agglomerative", "0.5000", "0.3490", "0.4607", "2.1e-4", "0.4049"],
        ["Old balanced baseline", "True", "agglomerative", "0.9365", "0.4847", "0.4322", "5.7e-4", "0.4585"],
        ["Old intermediate cut", "True", "agglomerative", "1.1500", "0.5748", "0.2510", "0.0530", "0.4129"],
        ["Old F1-only peak (trap)", "True", "agglomerative", "1.3422", "0.7335", "0.1348", "0.3045", "0.4341"],
        ["New: uncentered avg-link", "False", "agglomerative", "0.0222", "0.7223", "0.4432", "3.9e-4", "0.5827"],
        ["New Winner: correlation", "False", "correlation", "0.0222", "0.7267", "0.5953", "5.24e-7", "0.6610"],
    ]

    table_shape = s12.shapes.add_table(
        len(rows_data) + 1, len(headers), Inches(0.6), Inches(2.85), Inches(12.133), Inches(3.55)
    )
    table = table_shape.table
    for i, w in enumerate([3.15, 0.9, 1.65, 1.2, 1.15, 1.65, 1.2, 1.233]):
        table.columns[i].width = Inches(w)

    for c_idx, h in enumerate(headers):
        _style_cell(
            table.cell(0, c_idx),
            h,
            bold=True,
            size=12,
            color=WHITE,
            bg=NAVY,
            align=PP_ALIGN.CENTER if c_idx >= 1 else PP_ALIGN.LEFT,
        )

    for r_idx, row in enumerate(rows_data, start=1):
        is_winner = r_idx == len(rows_data)
        bg = ROW_WIN if is_winner else (ROW_ALT if r_idx % 2 == 0 else WHITE)
        for c_idx, val in enumerate(row):
            _style_cell(
                table.cell(r_idx, c_idx),
                val,
                bold=is_winner or c_idx == 0,
                size=12,
                color=GREEN if (is_winner and c_idx >= 4) else DARK_SLATE,
                bg=bg,
                align=PP_ALIGN.CENTER if c_idx >= 1 else PP_ALIGN.LEFT,
            )

    note = s12.shapes.add_textbox(Inches(0.6), Inches(6.55), Inches(12.133), Inches(0.42))
    ntf = note.text_frame
    np0 = ntf.paragraphs[0]
    nr0 = np0.add_run()
    nr0.text = (
        "Official Codabench evaluator cross-check on outputs/sv_submission.zip: "
        "60 pairs, Spearman ρ = 0.595342, p = 5.242854e-07 (exact 6-decimal match, 0 errors)."
    )
    nr0.font.name = FONT_NAME
    nr0.font.size = Pt(11.5)
    nr0.font.italic = True
    nr0.font.color.rgb = MUTED

    _add_notes(
        s12,
        "Speaker 2 wraps up on the headline results table and hands off to Speaker 3 for visual "
        "diagnostics, error analysis, and conclusions.",
    )

    # ==================================================================
    # SLIDE 13: 4. Experiments & Results — Threshold Tradeoff Visual
    # ==================================================================
    s13 = prs.slides.add_slide(blank)
    _set_bg(s13, LIGHT_BG)
    _add_header(s13, "4. Experiments & Results", "Visualizing the Track 1a vs. Track 1b Threshold Tradeoff", 16)

    fig1 = FIGURES / "threshold_tradeoff.png"
    if fig1.exists():
        s13.shapes.add_picture(str(fig1), Inches(0.55), Inches(1.42), width=Inches(8.15))

    _add_card(
        s13,
        8.9,
        1.42,
        3.85,
        5.35,
        "Reading the Tradeoff Curve",
        [
            "Left region (t < 0.016): Over-splitting — many tiny noisy clusters hurt BCubed recall and inject sampling noise into JSD.",
            "Optimal point (t = 0.0222): Both tracks peak together — F1 = 0.7267 and official 60-pair ρ = 0.5953.",
            "Right region (t > 0.024): Over-merging — clusters collapse toward 1 sense/word; F1 inches up to ~0.75 while Spearman ρ plunges.",
            "Lesson: Optimizing Track 1a alone hides severe Track 1b degradation.",
        ],
        accent_color=AMBER,
        body_size=13.5,
    )

    _add_notes(
        s13,
        "Speaker 3 (Slides 13–18): Point out the three regimes (under-merged, sweet spot, over-merged) "
        "on the tradeoff plot.",
    )

    # ==================================================================
    # SLIDE 14: 4. Experiments & Results — Ranking & Per-Word Breakdown
    # ==================================================================
    s14 = prs.slides.add_slide(blank)
    _set_bg(s14, LIGHT_BG)
    _add_header(s14, "4. Experiments & Results", "Predicted vs. Gold Change Ranking & Per-Word Breakdown", 17)

    fig2 = FIGURES / "pred_vs_gold_ranking.png"
    if fig2.exists():
        s14.shapes.add_picture(str(fig2), Inches(0.55), Inches(1.42), height=Inches(5.45))

    pw_headers = ["Word", "Per.", "K", "1a F1", "1b JSD"]
    pw_rows = [
        ["suga", "5", "2", "0.304", "0.174"],
        ["skär", "5", "2", "0.520", "0.161"],
        ["herre", "10", "4", "0.690", "0.142"],
        ["fröken", "10", "2", "0.765", "0.104"],
        ["fru", "10", "4", "0.879", "0.082"],
        ["förort", "5", "2", "0.753", "0.067"],
        ["motiv", "10", "2", "0.775", "0.033"],
        ["dumpa", "5", "1", "0.849", "0.000"],
        ["exportera", "5", "1", "0.946", "0.000"],
        ["kvinna", "10", "1", "0.787", "0.000"],
    ]
    pt_shape = s14.shapes.add_table(
        len(pw_rows) + 1, len(pw_headers), Inches(8.15), Inches(1.45), Inches(4.6), Inches(4.55)
    )
    pt = pt_shape.table
    for i, w in enumerate([1.3, 0.65, 0.55, 1.05, 1.05]):
        pt.columns[i].width = Inches(w)

    for c_idx, h in enumerate(pw_headers):
        _style_cell(pt.cell(0, c_idx), h, bold=True, size=11, color=WHITE, bg=NAVY, align=PP_ALIGN.CENTER)
    for r_idx, row in enumerate(pw_rows, start=1):
        bg = ROW_ALT if r_idx % 2 == 0 else WHITE
        for c_idx, val in enumerate(row):
            _style_cell(
                pt.cell(r_idx, c_idx),
                val,
                bold=(c_idx == 0),
                size=11,
                color=RED if (c_idx == 3 and float(val) < 0.55) else DARK_SLATE,
                bg=bg,
                align=PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER,
            )

    cap = s14.shapes.add_textbox(Inches(8.15), Inches(6.08), Inches(4.6), Inches(0.85))
    ctf = cap.text_frame
    ctf.word_wrap = True
    cp = ctf.paragraphs[0]
    cr = cp.add_run()
    cr.text = (
        "Word-level Spearman ρ = 0.853 (10 words); Official 60-pair ρ = 0.595. "
        "High-change words (suga, skär, herre, fröken, fru) rank at the top; stable words "
        "(kvinna, exportera, dumpa) cleanly induce 1 sense (JSD = 0)."
    )
    cr.font.name = FONT_NAME
    cr.font.size = Pt(11)
    cr.font.color.rgb = MUTED

    _add_notes(
        s14,
        "Speaker 3: Highlight how well the ranking separates changing vs stable words, and flag "
        "the two red F1 scores (suga, skär) as a transition into sense evolution and error analysis.",
    )

    # ==================================================================
    # SLIDE 15: 4. Experiments & Results — Sense Evolution Over Time
    # ==================================================================
    s15 = prs.slides.add_slide(blank)
    _set_bg(s15, LIGHT_BG)
    _add_header(s15, "4. Experiments & Results", "Sense Distribution Evolution Over Time: Gold vs. Predicted", 18)

    fig3 = FIGURES / "sense_evolution.png"
    if fig3.exists():
        s15.shapes.add_picture(str(fig3), Inches(1.55), Inches(1.24), height=Inches(5.32))

    cap15 = s15.shapes.add_textbox(Inches(0.6), Inches(6.6), Inches(12.133), Inches(0.45))
    c15tf = cap15.text_frame
    c15tf.word_wrap = True
    c15p = c15tf.paragraphs[0]
    c15p.alignment = PP_ALIGN.CENTER
    c15r = c15p.add_run()
    c15r.text = (
        "Left: Human Gold senses. Right: Unsupervised Predicted clusters (arbitrary IDs). "
        "Predicted clusters track the real 1912–1915 → 2006–2007 shift on 'fru' & 'fröken' while keeping 'kvinna' stable."
    )
    c15r.font.name = FONT_NAME
    c15r.font.size = Pt(11.8)
    c15r.font.bold = True
    c15r.font.color.rgb = NAVY

    _add_notes(
        s15,
        "Speaker 3: Spend ~45 seconds walking through 'fru' and 'kvinna' so the audience sees "
        "literally what 'Sense Dynamics' looks like across 140 years.",
    )

    # ==================================================================
    # SLIDE 16: 5. Error Analysis — Representative Failure Cases
    # ==================================================================
    s16 = prs.slides.add_slide(blank)
    _set_bg(s16, LIGHT_BG)
    _add_header(s16, "5. Error Analysis & Discussion", "Representative Failure Cases & Root Causes", 19)

    _add_card(
        s16,
        0.6,
        1.45,
        5.88,
        2.58,
        "Failure Case 1: Under-Split Polysemy ('suga', 'skär')",
        [
            "'suga' (F1 = 0.304, P = 0.203, R = 0.602) and 'skär' (F1 = 0.520, P = 0.389, R = 0.784) have low precision.",
            "Root cause: Only 2 clusters were induced where gold has 4–5 senses (literal vs. slang/metaphorical). Frozen MLM vectors compress fine-grained senses too closely.",
        ],
        accent_color=RED,
        body_size=13.5,
    )

    _add_card(
        s16,
        6.85,
        1.45,
        5.88,
        2.58,
        "Failure Case 2: 1880s OCR Artifacts & Archaic Spelling",
        [
            "Actual 1880s Swedish dev tokens: 'mordeHglarnes4', 'vilklä<ld', 'beslöjaa', 'sjelfmord', 'lif', 'öfver'.",
            "Root cause: Under centering = true, subword fragmentation on OCR noise created a strong 1880s-vs-2020s style direction, causing spurious sense splits on stable words.",
        ],
        accent_color=AMBER,
        body_size=13.5,
    )

    _add_card(
        s16,
        0.6,
        4.28,
        12.133,
        2.55,
        "Failure Case 3: Metric Traps & Multi-Sense Boundaries",
        [
            "F1-only over-merging trap: At t = 1.3422 (old centered run), merging nearly everything into 1 cluster gave F1 = 0.7335 (Recall ≈ 1.0) while collapsing Track 1b Spearman to 0.1348 (p = 0.30).",
            "Hard vs. multi-sense assignment: Enabling second_sense (assigning a second cluster near centroids) slightly reduced both F1 and Spearman on dev because frozen MLM centroids lack sharp boundaries.",
            "Uneven period counts: Words active in only 5 periods (e.g., suga, dumpa) have 4 transitions vs. 9 for full-span words, making the official min_instances ≥ 10 pairwise filter critical.",
        ],
        accent_color=NAVY,
        body_size=13.5,
    )

    _add_notes(
        s16,
        "Speaker 3: Give concrete numbers and real Swedish token examples for each error mode.",
    )

    # ==================================================================
    # SLIDE 17: 5. Discussion — Limitations & Engineering Rigor
    # ==================================================================
    s17 = prs.slides.add_slide(blank)
    _set_bg(s17, LIGHT_BG)
    _add_header(s17, "5. Error Analysis & Discussion", "Limitations, Tradeoffs & Engineering Verification", 20)

    _add_card(
        s17,
        0.6,
        1.48,
        5.88,
        5.32,
        "System Limitations",
        [
            "Frozen MLM ceiling: xlm-roberta-large was trained for masked-token prediction, not Word-in-Context sense disambiguation.",
            "Single-language dev set: Hyperparameters are tuned on 10 Swedish words; cross-lingual transfer to EN, IT, ES, NL, RU needs validation on test.",
            "Single global threshold: One τ (0.0222) is applied to all target words; highly polysemous words ('suga', 'skär') would benefit from word-adaptive granularity.",
            "Hard labels: Multi-sense usages currently receive a single primary sense cluster.",
        ],
        accent_color=AMBER,
        body_size=14,
    )

    _add_card(
        s17,
        6.85,
        1.48,
        5.88,
        5.32,
        "Verification & Reproducibility",
        [
            "Official evaluator cross-check: outputs/sv_submission.zip verified directly with ChangeIsKey/semeval2027-task3 evaluation_utils.py (60 pairs, ρ = 0.595342, p = 5.24e-7, 0 errors).",
            "Automated test suite: 36/36 core unit & integration tests pass across loading, alignment, caching, clustering, BCubed, dynamics, and official ZIP export.",
            "Signature-validated .npz caches: Prevent accidental mixing of embeddings from different models, layers, or window lengths.",
            "Full reproducibility: YAML-driven configs + modular CLI scripts for every stage.",
        ],
        accent_color=GREEN,
        body_size=14,
    )

    _add_notes(
        s17,
        "Speaker 3: Contrast honest scientific limitations with strong software engineering and "
        "exact official-evaluator verification.",
    )

    # ==================================================================
    # SLIDE 18: 6. Conclusion & Future Work
    # ==================================================================
    s18 = prs.slides.add_slide(blank)
    _set_bg(s18, LIGHT_BG)
    _add_header(s18, "6. Conclusion & Future Work", "Key Findings & Next Steps", 21)

    _add_card(
        s18,
        0.6,
        1.45,
        5.88,
        3.95,
        "Main Conclusions (Evidence-Backed)",
        [
            "Delivered an end-to-end, official-evaluator-verified SemEval-2027 Task 3 (Subtask 1a & 1b) system.",
            "On the exact same frozen xlm-roberta-large embeddings, disabling centering + switching to vectorized DWUG Correlation Clustering yielded:",
            "  • Official 1a BCubed F1: 0.4847 → 0.7267 (+0.242)",
            "  • Official 1b Spearman ρ: 0.4322 → 0.5953 (+0.163, p = 5.24e-7)",
            "  • Joint Score: 0.4585 → 0.6610 (+0.203)",
            "Joint 1a+1b selection prevents over-merging collapse.",
        ],
        accent_color=GREEN,
        body_size=13.5,
    )

    _add_card(
        s18,
        6.85,
        1.45,
        5.88,
        3.95,
        "Future Work",
        [
            "1. WiC-fine-tuned backbone (pierluigic/xl-lexeme) with <t> target markers — directly addresses polysemous words like 'suga' and 'skär'.",
            "2. Layer & representation fusion: Benchmark mean_last_4 and middle layers (18–20) + All-But-The-Top (ABTT) anisotropy removal.",
            "3. Masked-LM lexical substitutes: Reduce 1880s OCR sensitivity by mapping noisy surface tokens to modern semantic substitutes.",
            "4. Full 6-language test run & final Codabench submission (SV, EN, IT, ES, NL, RU).",
        ],
        accent_color=TEAL,
        body_size=13.5,
    )

    qa = s18.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(5.68), Inches(12.133), Inches(1.15)
    )
    qa.adjustments[0] = 0.12
    qa.fill.solid()
    qa.fill.fore_color.rgb = NAVY
    qa.line.fill.background()

    qtb = s18.shapes.add_textbox(Inches(0.9), Inches(5.82), Inches(11.5), Inches(0.9))
    qtf = qtb.text_frame
    qtf.word_wrap = True
    qp0 = qtf.paragraphs[0]
    qp0.alignment = PP_ALIGN.CENTER
    qr0 = qp0.add_run()
    qr0.text = "Thank You!  Questions & Discussion"
    qr0.font.name = FONT_NAME
    qr0.font.size = Pt(22)
    qr0.font.bold = True
    qr0.font.color.rgb = WHITE

    qp1 = qtf.add_paragraph()
    qp1.alignment = PP_ALIGN.CENTER
    qr1 = qp1.add_run()
    qr1.text = "Gökdeniz BAYIK (B231202063)  ·  Erdoğan BULUT (B221202021)  ·  Mert ÇELEBİ (B221202024)"
    qr1.font.name = FONT_NAME
    qr1.font.size = Pt(13)
    qr1.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)

    _add_notes(
        s18,
        "Speaker 3: Close with the concrete before/after gains and open the floor for Q&A.",
    )

    return prs


def main() -> None:
    prs = build()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUTPUT))
    print(f"Wrote {OUTPUT} ({len(prs.slides)} slides).")


if __name__ == "__main__":
    main()
