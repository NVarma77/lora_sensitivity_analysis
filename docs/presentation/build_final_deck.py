"""Update DipDesk_Final_Presentation_3.pptx with final results. Slides 3, 4, 5 are not touched."""
import copy
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.oxml.ns import qn
from lxml import etree

SRC = "orig.pptx"
OUT = "DipDesk_Final_Presentation_results.pptx"

INK = RGBColor(0x20, 0x21, 0x24)
GREY = RGBColor(0x5F, 0x63, 0x68)
BLUE = RGBColor(0x1A, 0x73, 0xE8)
CARD = RGBColor(0xF1, 0xF3, 0xF4)
GRID = RGBColor(0xDA, 0xDC, 0xE0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
# series colours, distinct in lightness as well as hue
C_FP32 = RGBColor(0x9A, 0xA0, 0xA6)
C_BF16 = RGBColor(0x1A, 0x73, 0xE8)
C_FP16 = RGBColor(0x18, 0x80, 0x38)
C_TEBF16 = RGBColor(0x8A, 0xB4, 0xF8)
C_FP8 = RGBColor(0xE8, 0x71, 0x0A)

prs = Presentation(SRC)
S = list(prs.slides)  # S[0] = slide 1


# ---------------------------------------------------------------- helpers
def clear(slide):
    """Remove every shape and the picture relationships they used."""
    for sh in list(slide.shapes):
        if sh.shape_type == 13:  # picture
            rid = sh._element.xpath(".//a:blip/@r:embed")
            sh._element.getparent().remove(sh._element)
            for r in rid:
                slide.part.drop_rel(r)
        else:
            sh._element.getparent().remove(sh._element)


def _font(run, size, bold=False, color=INK, italic=False):
    f = run.font
    f.name = "Arial"
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = color


def text(slide, x, y, w, h, content, size=12, bold=False, color=INK, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None, space_after=0):
    """content: str, or list of paragraphs; each paragraph is str or list of (text, {opts})."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = content if isinstance(content, list) else [content]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if space_after:
            p.space_after = Pt(space_after)
        runs = para if isinstance(para, list) else [(para, {})]
        for t, o in runs:
            r = p.add_run()
            r.text = t
            _font(r, o.get("size", size), o.get("bold", bold), o.get("color", color), o.get("italic", False))
    return tb


def title(slide, t):
    text(slide, 0.43, 0.50, 9.10, 0.60, t, size=28, color=INK, anchor=MSO_ANCHOR.MIDDLE, name="Title")


def caption(slide, t, y=4.90, h=0.50):
    text(slide, 0.43, y, 9.10, h, t, size=9, color=GREY, name="Caption")


def card(slide, x, y, w, h, big, small, big_size=22, name=None):
    r = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    r.fill.solid()
    r.fill.fore_color.rgb = CARD
    r.line.fill.background()
    r.shadow.inherit = False
    r.name = (name or "Card") + " box"
    text(slide, x + 0.17, y + 0.10, w - 0.34, 0.45, big, size=big_size, bold=True, color=BLUE,
         anchor=MSO_ANCHOR.MIDDLE, name=(name or "Card") + " value")
    text(slide, x + 0.17, y + 0.55, w - 0.34, h - 0.58, small, size=11, color=GREY, name=(name or "Card") + " label")


def number_badge(slide, x, y, n):
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(0.34), Inches(0.34))
    c.fill.solid()
    c.fill.fore_color.rgb = BLUE
    c.line.fill.background()
    c.shadow.inherit = False
    c.name = f"Badge {n}"
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(n)
    _font(r, 12, True, WHITE)


def _border(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        for old in tcPr.findall(qn(tag)):
            tcPr.remove(old)
        ln = etree.SubElement(tcPr, qn(tag), w="9525", cap="flat", cmpd="sng")
        sf = etree.SubElement(ln, qn("a:solidFill"))
        etree.SubElement(sf, qn("a:srgbClr"), val="000000")
        etree.SubElement(ln, qn("a:prstDash"), val="solid")
    # fill must come after the borders in tcPr
    for old in tcPr.findall(qn("a:solidFill")):
        tcPr.remove(old)
    sf = etree.SubElement(tcPr, qn("a:solidFill"))
    etree.SubElement(sf, qn("a:srgbClr"), val="FFFFFF")


def table(slide, x, y, colw, rows, size=10, row_h=0.30, bold_rows=(0,), name="Table", bold_cells=()):
    nr, nc = len(rows), len(rows[0])
    gf = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(sum(colw)), Inches(row_h * nr))
    gf.name = name
    tbl = gf.table
    # plain table: no banding / header style, borders drawn per cell like the rest of the deck
    tblPr = tbl._tbl.tblPr
    for a in ("firstRow", "bandRow"):
        tblPr.set(a, "0")
    for j, w in enumerate(colw):
        tbl.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Emu(64000)
            c.margin_top = c.margin_bottom = Emu(27425)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            r = p.add_run()
            r.text = val
            _font(r, size, i in bold_rows or (i, j) in bold_cells, INK)
            _border(c)
    return gf


def chart(slide, kind, x, y, w, h, cats, series, colors, title_text, fmt, label_size=8,
          legend=True, axis_fmt=None, name="Chart", gap=60, labels_for=None, overlap=None):
    cd = CategoryChartData()
    cd.categories = cats
    for nm, vals in series:
        cd.add_series(nm, vals)
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    gf.name = name
    ch = gf.chart
    ch.font.name = "Arial"
    ch.font.size = Pt(9)
    ch.font.color.rgb = GREY
    ch.has_title = True
    ch.chart_title.text_frame.text = title_text
    tr = ch.chart_title.text_frame.paragraphs[0].runs[0]
    _font(tr, 11, False, INK)
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(9)
        ch.legend.font.name = "Arial"
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = GRID
    va.major_gridlines.format.line.width = Pt(0.5)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(9)
    va.tick_labels.font.color.rgb = GREY
    if axis_fmt:
        va.tick_labels.number_format = axis_fmt
        va.tick_labels.number_format_is_linked = False
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(10)
    ca.tick_labels.font.color.rgb = INK
    ca.format.line.color.rgb = GREY
    ca.has_major_gridlines = False
    plot = ch.plots[0]
    plot.gap_width = gap
    if overlap is not None:
        plot.overlap = overlap
    for i, s in enumerate(plot.series):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = colors[i]
        s.format.line.fill.background()
        s.invert_if_negative = False
        if labels_for is None or i in labels_for:
            dl = s.data_labels
            dl.show_value = True
            dl.number_format = fmt
            dl.number_format_is_linked = False
            dl.position = XL_LABEL_POSITION.OUTSIDE_END
            dl.font.size = Pt(label_size)
            dl.font.name = "Arial"
            dl.font.color.rgb = INK
    return gf


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


def set_runs(shape, new_text):
    """Replace a text box's text but keep the first run's formatting."""
    p = shape.text_frame.paragraphs[0]
    runs = p.runs
    runs[0].text = new_text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)


def find(slide, startswith):
    for sh in slide.shapes:
        if sh.has_text_frame and sh.text_frame.text.startswith(startswith):
            return sh
    raise KeyError(startswith)


# ---------------------------------------------------------------- slide 1: cover (card 3 only)
s = S[0]
set_runs(find(s, "A100 + GH200"), "128 runs")
set_runs(find(s, "pilots so far"), "on DeltaAI GH200, after an A100 pilot")

# ---------------------------------------------------------------- slide 2: DipDesk in one slide
s = S[1]
clear(s)
title(s, "DipDesk in one slide")
text(s, 0.43, 1.15, 9.10, 0.60, [[("Question: ", {"bold": True}),
     ("how do FP32, BF16, FP16 and FP8 change LoRA fine-tuning of Qwen2.5-1.5B on WikiText-103 "
      "at ranks 8, 16 and 32, on DeltaAI GH200 GPUs?", {})]], size=14)
cw, cy, ch_ = 2.90, 1.95, 1.35
for i, (big, small) in enumerate([
        ("60 runs", "5 precision modes × 3 ranks × 4 seeds, 800 updates each, same code and data order"),
        ("We measure", "validation loss, numerical failures, tokens/s, peak memory, FP8 error at fixed checkpoints"),
        ("Plus", "1/2/4-GPU scaling, full fine-tuning, and a pre-registered FP8 intervention")]):
    card(s, 0.43 + i * 3.08, cy, cw, ch_, big, small, big_size=24, name=f"Card {i+1}")
for i, (who, role) in enumerate([("Person 1", "LoRA trainer, rank sweep, main results"),
                                 ("Person 2", "Precision modes, FP8, numerical stability"),
                                 ("Person 3", "Multi-GPU runs, speed, full fine-tuning")]):
    text(s, 0.43 + i * 3.08, 3.60, 2.90, 0.35, who, size=16, bold=True, color=BLUE, name=f"{who} name")
    text(s, 0.43 + i * 3.08, 3.98, 2.90, 0.50, role, size=12, color=GREY, name=f"{who} role")
caption(s, "128 GH200 training runs in total (X01–X07), every one completed: 0 skipped updates, "
           "0 non-finite gradients.")
notes(s, "The question in one sentence, the core design (60 paired runs), what we measured and the extra "
         "studies. Each person's share is on the bottom row.")

# ---------------------------------------------------------------- slide 6: GH200 study map
s = S[5]
clear(s)
title(s, "GH200 study: seven experiments, 128 runs")
rows = [["ID", "Question", "Runs", "Result"],
        ["X01", "Does precision change loss, and does it depend on rank?", "60: 5 modes × 3 ranks × 4 seeds",
         "FP8 +0.009 nats at every rank; 16-bit ≈ FP32"],
        ["X02", "Does FP8 really run?", "profiler, 1 update", "1,556 FP8 GEMMs per update"],
        ["X03/X04", "Where does the FP8 error come from?", "33 runs, 108 checkpoints",
         "mostly FP8 evaluation, not worse weights"],
        ["X05", "How fast is each mode, and does it scale?", "1-GPU sweep + 27 DDP runs",
         "FP8 slower at microbatch 8, on 1–4 GPUs"],
        ["X06", "Does full fine-tuning behave differently?", "4 runs, 200 updates", "same small BF16 cost as LoRA"],
        ["X07", "Are stale FP8 scales the cause?", "4 runs, pre-registered", "no: loss moves < 0.0006"]]
table(s, 0.43, 1.20, [0.80, 3.05, 2.30, 2.95], rows, size=10, row_h=0.42, name="Study map")
caption(s, "All runs: Qwen2.5-1.5B, LoRA on q/v (α = r), WikiText-103 (first 20M training tokens), global batch "
           "32 × 512, AdamW lr 2e-4, 800 updates unless noted. FP8 = Transformer Engine delayed scaling "
           "(E4M3 forward, E5M2 backward) on the frozen linear layers; TE BF16 is its matched control.",
        y=4.55, h=0.60)
notes(s, "From the A100 pilot we moved to a controlled study on GH200. One runner (ADR-002), one data order "
         "per seed, so every gap is paired within seed. The run count excludes smoke tests and benchmarks.")

# ---------------------------------------------------------------- slide 7: accuracy
s = S[6]
clear(s)
title(s, "16-bit matches FP32; FP8 costs 0.009 nats")
chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.43, 1.15, 5.55, 3.30, ["r = 8", "r = 16", "r = 32"],
      [("BF16 AMP", (0.0005, 0.0005, 0.0006)), ("FP16 + loss scaling", (0.0, 0.0, 0.0)),
       ("TE BF16", (0.0005, 0.0005, 0.0006)), ("TE FP8", (0.0097, 0.0096, 0.0093))],
      [C_BF16, C_FP16, C_TEBF16, C_FP8], "Final val loss minus FP32 (nats, mean of 4 seeds)",
      '+0.0000;-0.0000;0', axis_fmt='0.000', name="Gap vs FP32 chart", gap=50, labels_for=(0, 3))
card(s, 6.20, 1.15, 3.33, 1.00, "+0.0000", "FP16 vs FP32 at every rank", big_size=20, name="FP16")
card(s, 6.20, 2.25, 3.33, 1.00, "+0.0005", "BF16 vs FP32 (TE BF16 identical)", big_size=20, name="BF16")
card(s, 6.20, 3.35, 3.33, 1.00, "+0.0093 to +0.0097", "TE FP8 vs FP32; seed sd ≤ 0.0004", big_size=20, name="FP8")
text(s, 0.43, 4.50, 9.10, 0.30, "Takeaway: FP16 and BF16 cost nothing measurable; FP8 costs a small, very stable amount.",
     size=13, bold=True, name="Takeaway")
caption(s, "60 runs: 5 modes × r = 8/16/32 × seeds 0–3, 800 updates. Validation = 128 fixed blocks (65,408 tokens). "
           "0 skipped updates and 0 non-finite gradients in all 60 runs.", y=4.95)
notes(s, "Accuracy across all 60 X01 runs. FP16 with dynamic loss scaling is identical to FP32 to four decimals; "
         "its loss scale never moved from 65,536. BF16 costs half a thousandth of a nat. TE FP8 costs about "
         "0.0095 nats against FP32 and 0.009 against its own TE BF16 control.")

# ---------------------------------------------------------------- slide 8: rank interaction
s = S[7]
clear(s)
title(s, "The FP8 gap does not depend on rank")
rows = [["Final val loss", "r = 8", "r = 16", "r = 32"],
        ["FP32", "2.1636", "2.1588", "2.1544"],
        ["FP16", "2.1636", "2.1589", "2.1544"],
        ["BF16 AMP", "2.1641", "2.1593", "2.1550"],
        ["TE BF16", "2.1641", "2.1593", "2.1550"],
        ["TE FP8", "2.1733", "2.1685", "2.1637"],
        ["FP8 − TE BF16", "+0.0092 ± 0.0005", "+0.0091 ± 0.0002", "+0.0087 ± 0.0003"]]
table(s, 0.43, 1.20, [1.55, 1.25, 1.25, 1.25], rows, size=10, row_h=0.36, name="Loss by mode and rank",
      bold_rows=(0, 6))
card(s, 6.00, 1.15, 3.53, 1.00, "+0.0087 to +0.0092", "FP8 − TE BF16 at r = 8 / 16 / 32: flat across rank",
     big_size=20, name="Flat gap")
card(s, 6.00, 2.25, 3.53, 1.00, "≤ 0.0005", "seed-to-seed sd of the gap (4 paired seeds)", big_size=20, name="Seed sd")
card(s, 6.00, 3.35, 3.53, 1.00, "2.1637 ≈ 2.1641", "FP8 at r = 32 ≈ BF16 at r = 8", big_size=20, name="Rank equiv")
text(s, 0.43, 4.50, 9.10, 0.30, "Takeaway: no rank × precision interaction; FP8 costs about as much as dropping from r = 32 to r = 8.",
     size=13, bold=True, name="Takeaway")
caption(s, "Mean over seeds 0–3; gap = mean ± sample sd of within-seed differences. Loss falls with rank in every "
           "mode (BF16: −0.0091 from r = 8 to r = 32).", y=4.95)
notes(s, "The question of the project: does the precision cost change with rank? It does not. The FP8 gap is "
         "0.0092, 0.0091 and 0.0087, with seed sd at most 0.0005. For scale: the whole rank effect from 8 to 32 "
         "is 0.0091 in BF16, so FP8 at rank 32 lands where BF16 is at rank 8.")

# ---------------------------------------------------------------- slide 10 -> where the gap comes from
s = S[9]
clear(s)
title(s, "Where the FP8 gap comes from")
chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.43, 1.15, 5.55, 3.30, ["r = 8", "r = 16", "r = 32"],
      [("FP8-trained weights, evaluated in BF16", (0.0024, 0.0020, 0.0011)),
       ("FP8 evaluation of BF16-trained weights", (0.0116, 0.0131, 0.0085))],
      [C_TEBF16, C_FP8], "Extra val loss at update 800 (nats, 4 seeds)", '+0.0000', axis_fmt='0.000',
      name="Eval vs weights chart", gap=70)
card(s, 6.20, 1.15, 3.33, 1.00, "80–89%", "of the probe's FP8 gap is the FP8 forward pass at evaluation", big_size=20, name="Eval share")
card(s, 6.20, 2.25, 3.33, 1.00, "+0.001 to +0.002", "worse weights from FP8 training (> 0 in all 12 pairs)", big_size=20, name="Weights")
card(s, 6.20, 3.35, 3.33, 1.00, "+0.0072", "FP8 − TE BF16 already at update 0, before training", big_size=20, name="Update 0")
text(s, 0.43, 4.50, 9.10, 0.30, "Takeaway: the +0.009 mostly measures FP8 inference of the frozen base model, not worse adapters.",
     size=13, bold=True, name="Takeaway")
caption(s, "Fixed-checkpoint probe: 108 checkpoints (updates 0/100/400/800 × r = 8/16/32 × seeds 0–3), TE BF16 and TE FP8 at "
           "identical parameters on one 8 × 512 batch. FP8 GEMM error 2.9% median; saturation ≤ 2.7e-5; gradient cosine 0.96–0.97.",
        y=4.95)
notes(s, "We saved checkpoints and evaluated each one in both precisions. Evaluating any checkpoint in FP8 adds about "
         "0.01 nats, even the untrained model. FP8-trained weights evaluated in BF16 are only 0.001 to 0.002 worse. "
         "So most of the X01 gap is because X01 evaluates fp8_te runs in FP8. Range is not the problem: almost "
         "nothing saturates; it is FP8 resolution.")

# ---------------------------------------------------------------- new slide: X07 intervention
layout = S[6].slide_layout
x07 = prs.slides.add_slide(layout)
for ph in list(x07.placeholders):
    ph._element.getparent().remove(ph._element)
s = x07
title(s, "Stale FP8 scales are not the cause")
rows = [["Amax history", "Val loss, seed 1", "Val loss, seed 2", "Δ vs 16"],
        ["16 (default)", "2.1687", "2.1686", "—"],
        ["1 (freshest scale)", "2.1684", "2.1685", "−0.0003 / −0.0001"],
        ["1024 (stalest)", "2.1685", "2.1680", "−0.0003 / −0.0005"]]
table(s, 0.43, 1.20, [1.65, 1.30, 1.30, 1.40], rows, size=10, row_h=0.36, name="X07 table")
text(s, 0.43, 2.80, 5.65, 1.50, [
    [("Pre-registered on Dec 5, before any run: ", {"bold": True}),
     ("M1 = stale delayed-scaling factors cause the gap; M2 = FP8 rounding itself does.", {})],
    [("Result: ", {"bold": True}),
     ("loss matches M2. The planned staleness metric could not be computed (TE zeroes the current amax), so we "
      "report “consistent with M2”, not proof.", {})]], size=11, space_after=6, name="X07 text")
card(s, 6.20, 1.15, 3.33, 1.00, "< 0.0006", "loss change from history 1 or 1024 (bound 0.002)", big_size=20, name="Delta")
card(s, 6.20, 2.25, 3.33, 1.00, "≥ 0.0085", "FP8 gap that remains (bound 0.007)", big_size=20, name="Gap remains")
card(s, 6.20, 3.35, 3.33, 1.00, "~4×", "smaller gradient scales at history 1024, with no loss effect", big_size=20, name="Scales")
text(s, 0.43, 4.50, 9.10, 0.30, "Takeaway: changing how fresh the FP8 scales are does not remove the gap.",
     size=13, bold=True, name="Takeaway")
caption(s, "TE FP8, r = 16, seeds 1–2, 800 updates; control = X01 runs with history 16. Numerical health across the study: "
           "FP16 had 0 skipped updates in 15 runs (12,000 steps) and its loss scale stayed at 65,536.", y=4.95)
notes(s, "A pre-registered intervention. If stale scales caused the gap, history 1 should help and 1024 should hurt. "
         "Neither moved the loss by more than 0.0006, and the gap stayed above 0.0085. History 1024 did change the "
         "gradient scales by about 4x, so the knob was real, it just does not matter for loss.")

# ---------------------------------------------------------------- slide 9: profiler (numbers updated)
s = S[8]
set_runs(find(s, "21.0k vs 24.8k"), "18.2k vs 23.9k")
set_runs(find(s, "tokens/s overall"), "tokens/s at microbatch 8, FP8 vs TE BF16")
notes(s, "Profiler proof that FP8 really runs: 1,556 FP8 GEMM launches per update, none in the TE BF16 control. "
         "The matrix math gets faster, but cast, transpose and amax kernels eat the gain at microbatch 8. "
         "Throughput is from the isolated benchmark (r = 16, 2 repeats).")

# ---------------------------------------------------------------- slide 13: single-GPU speed
s = S[12]
clear(s)
title(s, "Bigger microbatches let FP8 pay off")
chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.43, 1.15, 5.55, 3.30, ["micro 8", "micro 16", "micro 32"],
      [("BF16 AMP", (32.0, 36.1, 36.8)), ("TE BF16", (23.9, 35.1, 36.0)), ("TE FP8", (18.2, 35.6, 40.3))],
      [C_BF16, C_TEBF16, C_FP8], "Thousand tokens/s on one GH200 (r = 16)", '0.0', axis_fmt='0',
      name="Microbatch chart", gap=50)
card(s, 6.20, 1.15, 3.33, 1.00, "0.76–0.84×", "FP8 vs TE BF16 at microbatch 8 (training setting)", big_size=20, name="Micro 8")
card(s, 6.20, 2.25, 3.33, 1.00, "1.11–1.14×", "FP8 vs TE BF16 at microbatch 32, r = 8–32", big_size=20, name="Micro 32")
card(s, 6.20, 3.35, 3.33, 1.00, "24.9 vs 24.8 GiB", "peak memory, FP8 vs TE BF16: no saving", big_size=20, name="Memory")
text(s, 0.43, 4.50, 9.10, 0.30, "Takeaway: FP8 only wins when each GPU gets enough work; 16-bit is ~5× faster than FP32.",
     size=13, bold=True, name="Takeaway")
caption(s, "Isolated benchmark, global batch 32 × 512, median step, 2 repeats. FP32 (TF32 off): 6.4k tokens/s, out of "
           "memory at microbatch 32. FP8 covers the frozen linear layers only; FP32 master weights keep memory flat.",
        y=4.95)
notes(s, "At the training microbatch of 8, FP8 is the slowest 16-bit-class mode. As the microbatch grows the GEMMs "
         "get big enough that FP8 wins: 1.12x at microbatch 32 for rank 16. Memory does not drop because the "
         "frozen weights stay as FP32 masters and the FP8 copies are temporary.")

# ---------------------------------------------------------------- slide 11: DDP scaling
s = S[10]
clear(s)
title(s, "Multi-GPU: FP8 stays behind on 1–4 GPUs")
chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.43, 1.15, 5.55, 3.30, ["1 GPU", "2 GPUs", "4 GPUs"],
      [("BF16 AMP", (30.3, 58.7, 95.4)), ("TE BF16", (23.9, 45.2, 86.1)), ("TE FP8", (20.1, 40.6, 75.2))],
      [C_BF16, C_TEBF16, C_FP8], "Thousand tokens/s, whole job (r = 16)", '0.0', axis_fmt='0',
      name="DDP chart", gap=50)
rows = [["Mode", "Eff. 2 GPU", "Eff. 4 GPU", "vs TE BF16"],
        ["BF16 AMP", "97%", "79%", "1.11–1.30×"],
        ["TE BF16", "95%", "90%", "1.00×"],
        ["TE FP8", "101%", "94%", "0.84–0.90×"]]
table(s, 6.20, 1.20, [0.95, 0.75, 0.75, 0.88], rows, size=10, row_h=0.36, name="Efficiency table")
text(s, 6.20, 2.80, 3.33, 1.50, [
    "Fixed global batch keeps microbatch 8 per GPU, so FP8 keeps its overhead at every GPU count.",
    "TE modes scale better at 4 GPUs: slower compute hides the all-reduce."], size=11, space_after=6,
     name="DDP notes")
text(s, 0.43, 4.50, 9.10, 0.30, "Takeaway: more GPUs do not make FP8 faster than BF16 at this size.",
     size=13, bold=True, name="Takeaway")
caption(s, "27 runs: 3 modes × 1/2/4 GPUs × 3 repeats, global batch 32 × 512 (accumulation 4/2/1), 150 updates, median "
           "step after update 30. 4-GPU rows vary ~9% between repeats. Peak memory 26.7 GB per GPU everywhere.", y=4.95)
notes(s, "Data-parallel strong scaling at a fixed global batch. Efficiency E = speed-up / GPUs. Eager BF16 is fastest "
         "in absolute terms but drops to 79% at 4 GPUs; TE modes keep 90-94%. FP8 stays at 0.84-0.90x of TE BF16, "
         "so DDP does not change the single-GPU conclusion.")

# ---------------------------------------------------------------- slide 12: DDP verification
s = S[11]
clear(s)
title(s, "Verification: 1 GPU and N GPUs train alike")
card(s, 0.43, 1.15, 2.90, 1.20, "≤ 0.00025", "BF16 val-loss difference, 2 or 4 GPUs vs 1 (real model)", big_size=24, name="BF16 diff")
card(s, 3.51, 1.15, 2.90, 1.20, "9 / 9", "preflight checks passed (3 modes × 1/2/4 GPUs)", big_size=24, name="Preflight")
card(s, 6.59, 1.15, 2.90, 1.20, "2e-15", "max gradient error vs serial (toy model, 1/2/4 workers)", big_size=24, name="Toy")
rows = [["Mode (same seed, same 32-sample batches)", "max |Δ train loss| 2 / 4 GPUs", "max |Δ val loss| 2 / 4 GPUs", "Skipped"],
        ["BF16 AMP", "1.1e-3 / 9.5e-4", "0.00024 / 0.00025", "0"],
        ["TE BF16", "9.0e-4 / 8.7e-4", "0.00007 / 0.00011", "0"],
        ["TE FP8 (not expected to match)", "4.4e-3 / 1.4e-2", "0.00083 / 0.00112", "0"]]
table(s, 0.43, 2.60, [3.30, 2.25, 2.35, 1.16], rows, size=10, row_h=0.36, name="Equivalence table")
caption(s, "Qwen2.5-1.5B, r = 16, 150 updates, 3 repeats, each compared with the 1-GPU run of the same repeat. BF16 differences "
           "are reduction-order rounding. FP8 differs by design: TE keeps one amax history per GPU (no fp8_group), so its "
           "scales depend on the GPU count. Its val-loss difference stays ≤ 0.0011, about 10% of the FP8 gap.",
        y=4.30, h=0.75)
notes(s, "Before trusting the speed numbers we checked that DDP does not change training. On the real model, both BF16 "
         "modes land within 0.00025 nats of the single-GPU run. FP8 is excluded on purpose: its per-rank scaling "
         "state makes it depend on the GPU count by construction.")

# ---------------------------------------------------------------- slide 14: full FT vs LoRA
s = S[13]
clear(s)
title(s, "Full fine-tuning vs LoRA on GH200")
chart(s, XL_CHART_TYPE.BAR_CLUSTERED, 0.43, 1.15, 4.40, 3.20,
      ["LoRA r16 BF16", "LoRA r16 FP32", "Full FT BF16", "Full FT FP32"],
      [("Peak GiB", (24.8, 29.1, 46.3, 52.2))], [C_BF16], "Peak GPU memory (GiB allocated, of ~96)", '0.0',
      axis_fmt='0', legend=False, name="Memory chart", gap=60)
rows = [["Run (200 updates)", "Val loss", "BF16 − FP32", "Tokens/s"],
        ["Full FT FP32 (lr 1e-5)", "2.1365", "—", "4,381"],
        ["Full FT BF16 (lr 1e-5)", "2.1378", "+0.0013", "24,725"],
        ["LoRA r16 FP32 (lr 2e-4)", "2.1913", "—", "6,179"],
        ["LoRA r16 BF16 (lr 2e-4)", "2.1920", "+0.0007", "32,625"]]
table(s, 5.05, 1.20, [1.85, 0.75, 0.88, 0.80], rows, size=10, row_h=0.36, name="FT table")
text(s, 5.05, 3.25, 4.48, 1.10, [
    "BF16 costs little for both methods: +0.0013 (full FT) vs +0.0007 (LoRA).",
    "BF16 full FT moves weights 4–6% further than FP32; LoRA's updates match (ratio 1.00)."],
     size=11, space_after=6, name="FT notes")
text(s, 0.43, 4.50, 9.10, 0.30, "Takeaway: full FT fits on one GH200, and its precision cost is as small as LoRA's.",
     size=13, bold=True, name="Takeaway")
caption(s, "One seed, same data and evaluation; learning rates differ by method and were not tuned, so the lower full-FT "
           "loss is not a quality ranking. FP8 full fine-tuning was not run.", y=4.95)
notes(s, "A short full fine-tuning control. Full FT needs about twice LoRA's memory but still fits on one GH200. "
         "BF16 costs about a thousandth of a nat for both methods. This is one seed and observational.")

# ---------------------------------------------------------------- slide 15: conclusions
s = S[14]
clear(s)
title(s, "Conclusions and limitations")
text(s, 0.43, 1.20, 4.30, 0.30, "What we found", size=14, bold=True, name="Found heading")
found = ["FP16 and BF16 are free: within 0.0006 nats of FP32 and about 5× faster.",
         "FP8 costs +0.009 nats at every rank: no rank × precision interaction.",
         "Most of that is FP8 evaluation; FP8-trained weights lose only 0.001–0.002.",
         "At this size FP8 is slower (0.76–0.90×) unless the microbatch is 32."]
for i, t in enumerate(found):
    number_badge(s, 0.43, 1.65 + i * 0.68, i + 1)
    text(s, 0.93, 1.60 + i * 0.68, 3.85, 0.50, t, size=12, name=f"Finding {i+1}")
text(s, 5.05, 1.20, 4.48, 0.30, "Limitations", size=14, bold=True, name="Limits heading")
rows = [["Limitation", "What it means"],
        ["One model, one corpus", "no claim beyond Qwen2.5-1.5B on WikiText-103"],
        ["800 updates, 4 seeds", "longer training could change gap sizes"],
        ["FP8 on frozen layers only", "adapters, attention, lm_head stay 16-bit"],
        ["One FP8 recipe", "delayed scaling only; no current or block scaling"],
        ["X06 one seed, X07 two", "these two are observational"]]
table(s, 5.05, 1.60, [1.85, 2.63], rows, size=10, row_h=0.42, name="Limitations table")
caption(s, "Report, evidence map and code: docs/report/DipDesk_Precision_LoRA.md and release/. Every number in this deck "
           "is traced to a results file in the evidence map.", y=4.95)
notes(s, "Four findings and the limits on them. For LoRA on a 1.5B model, use BF16 or FP16. FP8 has a small, stable cost "
         "that does not depend on rank, mostly from FP8 evaluation, and it is not faster at our microbatch.")

# ---------------------------------------------------------------- order
# original: 1..15, new X07 slide appended as 16
sld = prs.slides._sldIdLst
ids = list(sld)
order = [1, 2, 3, 4, 5, 6, 7, 8, 10, 16, 9, 13, 11, 12, 14, 15]
for e in ids:
    sld.remove(e)
for n in order:
    sld.append(ids[n - 1])

prs.save(OUT)
print("saved", OUT)
