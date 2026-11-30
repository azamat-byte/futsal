"""Build 16-slide Blue & Yellow Modern PowerPoint (.pptx) for Adam Mickiewicz University — Artificial Intelligence.

Clones exact slide designs from `Blue and Yellow Modern Group Project Presentation.pptx` (20.0 x 11.25 in),
embeds 4 playable H.264 MP4 match videos natively with crisp poster frames, adds real Roboflow dataset/model
charts (`new_futsal` 974 imgs & `keypoints-ovj9c` 415 imgs), tactical charts, and full speaker notes.
"""

from __future__ import annotations

import copy
from pathlib import Path
import shutil

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "Blue and Yellow Modern Group Project Presentation.pptx"
PACK = ROOT / "presentation_pack"
LEGACY_ASSETS = ROOT / "presentation" / "assets"
SCRATCH = Path(r"C:\Users\User\.gemini\antigravity\brain\017e0fb9-cc1c-4e94-aff4-a179759a02f3\scratch")

OUT_PACK = PACK / "AI_Futsal_Analysis_AMU.pptx"
OUT_PRES = ROOT / "presentation" / "AI_Futsal_Analysis_AMU.pptx"

# Exact template color palette
NAVY = RGBColor(0x29, 0x39, 0x60)
NAVY_CARD = RGBColor(0x1E, 0x2B, 0x4A)
LIME = RGBColor(0xEA, 0xF3, 0xB2)
SKY = RGBColor(0xA5, 0xC4, 0xFA)
OFFWHITE = RGBColor(0xFE, 0xFE, 0xFB)
MUTED_LIGHT = RGBColor(0xD5, 0xE1, 0xF7)
MUTED_DARK = RGBColor(0x4A, 0x5B, 0x82)

FONT_REG = "Montserrat"
FONT_BOLD = "Montserrat Bold"
FONT_ULTRA = "Montserrat Ultra-Bold"
FONT_ITALIC = "Montserrat Ultra-Bold Italics"

_NEXT_SHAPE_ID = 5000


def _next_id() -> str:
    global _NEXT_SHAPE_ID
    _NEXT_SHAPE_ID += 1
    return str(_NEXT_SHAPE_ID)


def clone_slide(prs: Presentation, src_slide) -> object:
    """Deep-clone a template slide including its background, vector graphics, and image relationships."""
    dst = prs.slides.add_slide(src_slide.slide_layout)

    # Remove any default placeholder shapes from dst
    for sp in list(dst.shapes):
        sp._element.getparent().remove(sp._element)

    # Helper to copy relationships referenced by r:embed / r:link inside an XML subtree
    def remap_rels(elem) -> None:
        r_embed = qn("r:embed")
        r_link = qn("r:link")
        for node in elem.iter():
            for attr in (r_embed, r_link):
                old_rid = node.get(attr)
                if old_rid and old_rid in src_slide.part.rels:
                    rel = src_slide.part.rels[old_rid]
                    if rel.is_external:
                        new_rid = dst.part.relate_to(rel.target_ref, rel.reltype, is_external=True)
                    else:
                        new_rid = dst.part.relate_to(rel.target_part, rel.reltype)
                    node.set(attr, new_rid)
            # Reassign cNvPr id to avoid duplicate shape IDs
            if node.tag.endswith("}cNvPr") and node.get("id") is not None:
                node.set("id", _next_id())

    # Copy exact <p:bg> background element
    src_cSld = src_slide._element.cSld
    dst_cSld = dst._element.cSld
    old_bg = dst_cSld.find(qn("p:bg"))
    if old_bg is not None:
        dst_cSld.remove(old_bg)
    src_bg = src_cSld.find(qn("p:bg"))
    if src_bg is not None:
        bg_copy = copy.deepcopy(src_bg)
        remap_rels(bg_copy)
        dst_cSld.insert(0, bg_copy)

    # Copy all shape elements from spTree
    dst_spTree = dst.shapes._spTree
    for child in src_slide.shapes._spTree:
        if child.tag in (qn("p:nvGrpSpPr"), qn("p:grpSpPr")):
            continue
        el_copy = copy.deepcopy(child)
        remap_rels(el_copy)
        dst_spTree.append(el_copy)

    return dst


def drop_shapes(slide, indices: list[int]) -> None:
    """Remove shapes at the given 0-based indices from `slide`."""
    to_remove = [slide.shapes[i]._element for i in sorted(set(indices)) if i < len(slide.shapes)]
    for el in to_remove:
        el.getparent().remove(el)


def set_text(
    shape,
    text: str,
    font_size: float | None = None,
    font_name: str | None = None,
    color: RGBColor | None = None,
    bold: bool | None = None,
    align: PP_ALIGN | None = None,
    line_spacing: float | None = None,
) -> None:
    """Replace text inside a template text box while preserving (or overriding) its clean styling."""
    tf = shape.text_frame
    tf.word_wrap = True
    # Capture original first run styling as fallback
    orig_font_name = FONT_REG
    orig_size = Pt(24)
    orig_color = NAVY
    orig_bold = None
    orig_align = None
    if tf.paragraphs:
        orig_align = tf.paragraphs[0].alignment
        if tf.paragraphs[0].runs:
            r0 = tf.paragraphs[0].runs[0]
            if r0.font.name:
                orig_font_name = r0.font.name
            if r0.font.size:
                orig_size = r0.font.size
            try:
                if r0.font.color and r0.font.color.rgb:
                    orig_color = r0.font.color.rgb
            except Exception:
                pass
            orig_bold = r0.font.bold

    tf.clear()
    lines = text.split("\n")
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align if align is not None else orig_align
        if line_spacing is not None:
            p.line_spacing = line_spacing
        if idx > 0:
            p.space_before = Pt(4)
        run = p.add_run()
        run.text = line
        run.font.name = font_name or orig_font_name
        run.font.size = Pt(font_size) if font_size is not None else orig_size
        run.font.color.rgb = color if color is not None else orig_color
        if bold is not None:
            run.font.bold = bold
        elif orig_bold is not None:
            run.font.bold = orig_bold


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    font_size: float = 22,
    font_name: str = FONT_REG,
    color: RGBColor = NAVY,
    bold: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    line_spacing: float = 1.2,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.04)
    for idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        if idx > 0:
            p.space_before = Pt(4)
        run = p.add_run()
        run.text = line
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.color.rgb = color
        run.font.bold = bold
    return tb


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor,
    border_color: RGBColor | None = None,
    border_pt: float = 1.5,
    rounded: bool = True,
):
    stype = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(stype, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded and hasattr(sh, "adjustments") and len(sh.adjustments) > 0:
        sh.adjustments[0] = 0.06
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_color
    if border_color is not None and border_pt > 0:
        sh.line.color.rgb = border_color
        sh.line.width = Pt(border_pt)
    else:
        sh.line.fill.background()
    return sh


def add_pic_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float, center: bool = True):
    """Insert an image preserving its exact aspect ratio inside `(max_w, max_h)`."""
    from PIL import Image

    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / max(1, ih)
    if max_w / max_h > ratio:
        h = max_h
        w = h * ratio
    else:
        w = max_w
        h = w / ratio
    x_pos = left + (max_w - w) / 2.0 if center else left
    y_pos = top + (max_h - h) / 2.0 if center else top
    return slide.shapes.add_picture(str(img_path), Inches(x_pos), Inches(y_pos), width=Inches(w), height=Inches(h))


def add_video_box(slide, mp4_path: Path, poster_path: Path, left: float, top: float, width: float, height: float):
    """Natively embed an H.264 MP4 video with a crisp poster frame inside a PowerPoint slide."""
    return slide.shapes.add_movie(
        str(mp4_path),
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
        poster_frame_image=str(poster_path),
        mime_type="video/mp4",
    )


def set_notes(slide, text: str) -> None:
    ns = slide.notes_slide
    ns.notes_text_frame.text = text


def build() -> Path:
    assert TEMPLATE.is_file(), f"Template not found: {TEMPLATE}"
    prs = Presentation(str(TEMPLATE))
    tpl = list(prs.slides)  # T01..T10 at indices 0..9

    # =========================================================================
    # SLIDE 01 — Cover (T01)
    # =========================================================================
    s1 = clone_slide(prs, tpl[0])
    set_text(s1.shapes[3], "ai futsal", font_size=224, font_name=FONT_ULTRA, color=NAVY, bold=True)
    set_text(s1.shapes[4], "analysis.", font_size=196, font_name=FONT_ITALIC, color=NAVY, bold=True)
    set_text(s1.shapes[8], "by: Azamat", font_size=28, font_name=FONT_REG, color=NAVY)
    set_text(s1.shapes[9], "Adam Mickiewicz University  ·  Artificial Intelligence", font_size=24, font_name=FONT_BOLD, color=NAVY, align=PP_ALIGN.CENTER)
    s1.shapes[9].left = Inches(4.5)
    s1.shapes[9].width = Inches(11.0)
    set_text(s1.shapes[11], "year 2026", font_size=28, font_name=FONT_REG, color=NAVY)
    set_notes(
        s1,
        "Slide 01 (00:00 - 00:40): Good morning/afternoon! For our Artificial Intelligence course at Adam Mickiewicz University, "
        "I built an end-to-end AI Futsal Match Analysis pipeline that takes a single uncalibrated 1080p broadcast video and "
        "automatically produces 40x20m player trajectories, Voronoi pitch control, pass/shot networks, and persistent jersey IDs — "
        "running locally on a 4 GB laptop GPU.",
    )

    # =========================================================================
    # SLIDE 02 — Project Overview (T02)
    # =========================================================================
    s2 = clone_slide(prs, tpl[1])
    set_text(s2.shapes[1], "project\noverview.", font_size=124, font_name=FONT_BOLD, color=NAVY, bold=True, line_spacing=0.95)
    set_text(s2.shapes[7], "/page 01", font_size=26, color=NAVY)
    set_text(s2.shapes[8], "#aifutsal", font_size=26, color=NAVY)
    set_text(
        s2.shapes[5],
        "Elite futsal is high-speed 5v5 tactical chess on a 40x20m court, yet coaches still rely on slow manual video tagging because indoor arenas block GPS and multi-camera stadium rigs are unaffordable.",
        font_size=22,
        color=NAVY,
        line_spacing=1.20,
    )
    s2.shapes[5].top = Inches(0.82)
    s2.shapes[5].height = Inches(2.30)
    set_text(
        s2.shapes[6],
        "Our system solves this from ONE broadcast camera using custom Roboflow RF-DETR 4-class (players, ball & jersey numbers) + 26-keypoint models, automatic close-up pause gating, and local 4-bit Qwen2.5-VL-3B OCR (2.54 GB VRAM).",
        font_size=20.5,
        color=NAVY,
        line_spacing=1.18,
    )
    s2.shapes[6].top = Inches(3.26)
    s2.shapes[6].height = Inches(2.25)
    # Add crisp broadcast highlight preview on bottom-right with generous whitespace above!
    add_card(s2, 11.55, 5.95, 7.45, 4.42, fill_color=NAVY, border_color=NAVY, border_pt=2, rounded=True)
    add_pic_fit(s2, PACK / "images/01_kaz_lby_1126_live_pass_and_jerseys.png", 11.67, 6.06, 7.21, 4.20)
    set_notes(
        s2,
        "Slide 02 (00:40 - 01:40): Why futsal? Indoor arenas block GPS signals and wearables are banned in official matches. "
        "Our pipeline converts raw 1080p TV footage directly into metric player tracking, team heatmaps, Voronoi space control, "
        "live pass/shot detection, and persistent jersey numbers on a consumer 4 GB GTX 1650 Ti laptop GPU.",
    )

    # =========================================================================
    # SLIDE 03 — Why Futsal Breaks Football CV (T04 Background)
    # =========================================================================
    s3 = clone_slide(prs, tpl[3])
    # Fit 100% inside the blue gradient left panel (x: -0.27 .. 8.36) above the pills!
    s3.shapes[1].left = Inches(0.72)
    s3.shapes[1].top = Inches(0.82)
    s3.shapes[1].width = Inches(7.25)
    s3.shapes[1].height = Inches(2.85)
    set_text(s3.shapes[1], "why futsal\nbreaks cv.", font_size=72, font_name=FONT_ULTRA, color=LIME, bold=True, line_spacing=0.98)
    # Reposition /page 02 & #challenges cleanly between title and bottom image card
    s3.shapes[4].left = Inches(0.72)
    s3.shapes[4].top = Inches(3.75)
    s3.shapes[8].left = Inches(0.72)
    s3.shapes[8].top = Inches(4.06)
    set_text(s3.shapes[8], "/page 02", font_size=26, color=NAVY)
    s3.shapes[2].left = Inches(3.75)
    s3.shapes[2].top = Inches(4.80)
    s3.shapes[3].left = Inches(3.75)
    s3.shapes[3].top = Inches(5.11)
    set_text(s3.shapes[3], "#challenges", font_size=26, color=NAVY)
    s3.shapes[5].left = Inches(7.18)
    s3.shapes[5].top = Inches(5.44)
    # Add dataset diversity image cleanly in bottom-left over the gradient panel
    add_card(s3, 0.72, 6.10, 7.20, 4.62, fill_color=NAVY_CARD, border_color=LIME, border_pt=2.5, rounded=True)
    add_pic_fit(s3, LEGACY_ASSETS / "dataset_diversity.jpg", 0.85, 6.21, 6.94, 4.40)
    # Replace right text with 5 crisp bullet points
    s3.shapes[7].top = Inches(1.22)
    s3.shapes[7].left = Inches(9.35)
    s3.shapes[7].width = Inches(9.65)
    s3.shapes[7].height = Inches(9.45)
    set_text(
        s3.shapes[7],
        "01. Extreme Player Density\n10 players + 2 referees compressed into 800 m2 (~9x denser than outdoor football) causes constant occlusions & ID switches.\n\n"
        "02. Unlimited Flying Substitutions\nContinuous touchline substitutions fragment naive trackers and leak warming-up bench players into active stats.\n\n"
        "03. Small, Fast, Sole-Trapped Ball\nLower-bouncing ball is frequently hidden under boots or motion-blurred at 80+ km/h.\n\n"
        "04. Indoor Visual Artifacts\nBright floor reflections, overlapping basketball/handball lines, and blue, parquet, or black courts.\n\n"
        "05. No Static-Camera or Court-Keypoint Datasets\nCould not find a strong single-static-camera futsal dataset or any 26-point court keypoint dataset — so we built both from scratch using broadcast footage (new_futsal & keypoints-ovj9c).",
        font_size=18.5,
        color=NAVY,
        line_spacing=1.15,
    )
    set_notes(
        s3,
        "Slide 03 (01:40 - 02:45): Standard 11v11 outdoor football CV breaks immediately indoors due to five challenges: "
        "extreme player density (800 m2), unlimited rolling substitutions along touchlines, a smaller sole-trapped ball, intense arena glare across blue, wood, and black court surfaces, "
        "and a major data gap — I could not find a good public single-static-camera futsal dataset or a futsal court keypoint dataset, so I built my own detection dataset from TV broadcast videos (new_futsal) and annotated a custom 26-point keypoint dataset (keypoints-ovj9c) from scratch.",
    )

    # =========================================================================
    # SLIDE 04 — Core AI Model Stack (T03 Dark Navy 4-Card Showcase!)
    # =========================================================================
    s4 = clone_slide(prs, tpl[2])
    s4.shapes[1].left = Inches(1.12)
    s4.shapes[1].top = Inches(0.55)
    s4.shapes[8].left = Inches(1.12)
    s4.shapes[8].top = Inches(0.86)
    set_text(s4.shapes[8], "/page 03", font_size=26, color=NAVY)
    s4.shapes[3].left = Inches(3.65)
    s4.shapes[3].top = Inches(1.12)
    s4.shapes[2].left = Inches(15.00)
    s4.shapes[2].top = Inches(0.55)
    s4.shapes[9].left = Inches(15.00)
    s4.shapes[9].top = Inches(0.86)
    set_text(s4.shapes[9], "#aimodels", font_size=26, color=NAVY)
    s4.shapes[0].left = Inches(1.12)
    s4.shapes[0].top = Inches(1.75)
    s4.shapes[0].width = Inches(17.76)
    s4.shapes[0].height = Inches(1.30)
    set_text(s4.shapes[0], "core ai model stack.", font_size=78, font_name=FONT_BOLD, color=OFFWHITE, bold=True, align=PP_ALIGN.LEFT)
    # Remove the 4 portrait photo groups + their 4 name text boxes (indices 4,5,6,7,10,11,12,13)
    drop_shapes(s4, [4, 5, 6, 7, 10, 11, 12, 13])

    cards = [
        (
            "01 · DETECTION",
            "RF-DETR Small (4-Cls)",
            "new_futsal + numbers (974 imgs)",
            "91.2% mAP@50 · 93.1% P",
            "WHY: NMS-free transformer detects players, GKs, ball & 2,153 tiny jersey number boxes in ONE pass — feeding clean digit crops to OCR.",
            SKY,
        ),
        (
            "02 · 26-KP COURT",
            "RF-DETR Two-Stage",
            "keypoints-ovj9c v11 (415 imgs)",
            "100.0% mAP@50 · 100% P",
            "WHY: Outperformed YOLOv8x-pose (99.5%) and 1-stage preview (0%) — cleaner 26-point RANSAC homography on oblique pans.",
            LIME,
        ),
        (
            "03 · JERSEY OCR",
            "Two-Stage Qwen2.5-VL",
            "IoS>=0.80 + 4-bit NF4 GPU",
            "2.54 GB VRAM · 9/9 on 1126",
            "WHY: Stage-1 number crops strip kit stripes & logos; dynamic-res ViT reads green-on-yellow (#4,#6,#7,#13) & striped kits (#13,#14).",
            SKY,
        ),
        (
            "04 · TRACK & RE-ID",
            "ByteTrack + Hungarian",
            "CIELAB K-Means + SigLIP",
            "3 Players Stitched Cross-Cut",
            "WHY: Unsupervised LAB separates any kit; iterative conflict-aware Hungarian guarantees 0 teammate ID collisions across cuts.",
            LIME,
        ),
    ]
    x_starts = [1.12, 5.74, 10.36, 14.97]
    for x0, (badge, title, sub, metric, why, accent) in zip(x_starts, cards):
        add_card(s4, x0, 3.45, 3.92, 7.05, fill_color=NAVY_CARD, border_color=accent, border_pt=2.2, rounded=True)
        # Top pill bar
        pcard = add_card(s4, x0 + 0.22, 3.68, 3.48, 0.52, fill_color=accent, border_color=None, border_pt=0, rounded=True)
        set_text(pcard, badge, font_size=17, font_name=FONT_BOLD, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
        add_textbox(s4, x0 + 0.22, 4.34, 3.48, 1.08, title, font_size=22.5, font_name=FONT_BOLD, color=OFFWHITE, bold=True, line_spacing=1.10)
        add_textbox(s4, x0 + 0.22, 5.52, 3.48, 0.52, sub, font_size=16, font_name=FONT_REG, color=MUTED_LIGHT, line_spacing=1.12)
        # Metric highlight pill
        mcard = add_card(s4, x0 + 0.22, 6.18, 3.48, 0.68, fill_color=NAVY, border_color=accent, border_pt=1.2, rounded=True)
        set_text(mcard, metric, font_size=15, font_name=FONT_BOLD, color=accent, bold=True, align=PP_ALIGN.CENTER)
        add_textbox(s4, x0 + 0.22, 7.05, 3.48, 3.25, why, font_size=17.5, font_name=FONT_REG, color=OFFWHITE, line_spacing=1.24)
    set_notes(
        s4,
        "Slide 04 (02:45 - 04:00): Rather than relying on one black-box model, our AI system combines four purpose-chosen models — "
        "each selected via empirical experiments: RF-DETR Medium for NMS-free crowded detection, Two-Stage RF-DETR Keypoint (beating YOLOv8x-pose), "
        "4-bit Qwen2.5-VL-3B for hard low-contrast jersey OCR on a 4 GB GPU, and ByteTrack + CIELAB K-Means + SigLIP + Hungarian assignment.",
    )

    # =========================================================================
    # SLIDE 05 — Roboflow Dataset 1: new_futsal (T07 Statistics)
    # =========================================================================
    s5 = clone_slide(prs, tpl[6])
    s5.shapes[2].left = Inches(0.85)
    s5.shapes[2].top = Inches(0.55)
    s5.shapes[4].left = Inches(0.85)
    s5.shapes[4].top = Inches(0.86)
    set_text(s5.shapes[4], "/page 04", font_size=26, color=NAVY)
    s5.shapes[1].left = Inches(15.12)
    s5.shapes[1].top = Inches(0.55)
    s5.shapes[3].left = Inches(15.12)
    s5.shapes[3].top = Inches(0.86)
    set_text(s5.shapes[3], "#roboflow", font_size=26, color=NAVY)
    s5.shapes[0].left = Inches(0.85)
    s5.shapes[0].top = Inches(1.65)
    s5.shapes[0].width = Inches(18.30)
    s5.shapes[0].height = Inches(1.25)
    set_text(s5.shapes[0], "dataset 1: new_futsal.", font_size=72, font_name=FONT_ULTRA, color=NAVY, bold=True, align=PP_ALIGN.LEFT)
    drop_shapes(s5, [5, 8, 9])  # remove arrow, stock bar chart, top-right star
    # Left: our custom Blue & Yellow Roboflow chart
    add_card(s5, 0.85, 3.20, 9.75, 7.30, fill_color=OFFWHITE, border_color=NAVY, border_pt=1.8, rounded=True)
    add_pic_fit(s5, PACK / "images/10_roboflow_new_futsal_stats.png", 0.98, 3.30, 9.50, 7.10)
    # Top-Right: live RF-DETR 4-class sample showing green `numbers` boxes!
    rf_s1 = PACK / "images/14_rfdetr_numbers_detection_1126.png"
    if not rf_s1.is_file():
        rf_s1 = SCRATCH / "rf_sample_new_futsal.jpg"
    if rf_s1.is_file():
        add_card(s5, 11.05, 3.20, 7.95, 3.45, fill_color=NAVY, border_color=NAVY, border_pt=2, rounded=True)
        add_pic_fit(s5, rf_s1, 11.15, 3.29, 7.75, 3.27)
    # Bottom-Right: Why RF-DETR Small + numbers? (locate textboxes cleanly by content)
    for sh in s5.shapes:
        if sh.has_text_frame and "key point" in sh.text_frame.text.lower():
            sh.left = Inches(11.05)
            sh.top = Inches(6.88)
            sh.width = Inches(7.95)
            set_text(sh, "Why RF-DETR Small + numbers?", font_size=27, font_name=FONT_BOLD, color=NAVY, bold=True)
        elif sh.has_text_frame and "lorem ipsum" in sh.text_frame.text.lower():
            sh.left = Inches(11.05)
            sh.top = Inches(7.50)
            sh.width = Inches(7.95)
            sh.height = Inches(3.15)
            set_text(
                sh,
                "• 974 annotated frames (682/195/97 split) with 11,326 boxes: 7,506 players, 2,153 jersey numbers (NEW), 844 GKs, 823 balls.\n"
                "• Adding tiny 18x27px number boxes gives 91.2% mAP@50 & 93.1% precision while boosting downstream OCR from 7/7 -> 9/9 on 1126 & +40% labeled World Cup frames.",
                font_size=19.5,
                color=NAVY,
                line_spacing=1.22,
            )
    set_notes(
        s5,
        "Slide 05 (04:00 - 05:10): Let's look at our custom Roboflow datasets. First, new_futsal evolved across three versions: "
        "v1 RF-DETR Large (520 imgs, 96.0% mAP@50), v2 RF-DETR Medium (974 imgs, 93.6% mAP@50), and our deployed v3 RF-DETR Small "
        "(abc-dctfs/new_futsal-z76hb-1-rfdetr-small-t1) where we added 2,153 dedicated jersey number bounding boxes — bringing the dataset "
        "to 11,326 total boxes across 974 frames (682/195/97 split). Adding tiny 18x27px number boxes naturally yields 91.2% mAP@50 and 93.1% precision, "
        "while unlocking two-stage tight digit cropping that boosted 1126.mp4 from 7/7 to 9/9 exact jerseys and World Cup Final labeled frames from 36.0% to 50.5%!",
    )

    # =========================================================================
    # SLIDE 06 — Roboflow Dataset 2: keypoints-ovj9c (T07 Statistics)
    # =========================================================================
    s6 = clone_slide(prs, tpl[6])
    s6.shapes[2].left = Inches(0.85)
    s6.shapes[2].top = Inches(0.55)
    s6.shapes[4].left = Inches(0.85)
    s6.shapes[4].top = Inches(0.86)
    set_text(s6.shapes[4], "/page 05", font_size=26, color=NAVY)
    s6.shapes[1].left = Inches(15.12)
    s6.shapes[1].top = Inches(0.55)
    s6.shapes[3].left = Inches(15.12)
    s6.shapes[3].top = Inches(0.86)
    set_text(s6.shapes[3], "#roboflow", font_size=26, color=NAVY)
    s6.shapes[0].left = Inches(0.85)
    s6.shapes[0].top = Inches(1.65)
    s6.shapes[0].width = Inches(18.30)
    s6.shapes[0].height = Inches(1.25)
    set_text(s6.shapes[0], "dataset 2: keypoints-ovj9c.", font_size=68, font_name=FONT_ULTRA, color=NAVY, bold=True, align=PP_ALIGN.LEFT)
    drop_shapes(s6, [5, 8, 9])
    # Left: custom Blue & Yellow keypoints growth & model benchmark chart
    add_card(s6, 0.85, 3.20, 9.75, 7.30, fill_color=OFFWHITE, border_color=NAVY, border_pt=1.8, rounded=True)
    add_pic_fit(s6, PACK / "images/11_roboflow_keypoints_stats.png", 0.98, 3.30, 9.50, 7.10)
    # Top-Right: custom true-scale 2D 40x20m FIFA court with all 26 canonical keypoints
    add_card(s6, 11.05, 3.20, 7.95, 3.85, fill_color=NAVY_CARD, border_color=NAVY, border_pt=2.0, rounded=True)
    add_pic_fit(s6, PACK / "images/13_futsal_court_26_keypoints.png", 11.12, 3.26, 7.81, 3.73)
    for sh in s6.shapes:
        if sh.has_text_frame and "key point" in sh.text_frame.text.lower():
            sh.left = Inches(11.05)
            sh.top = Inches(7.24)
            sh.width = Inches(7.95)
            set_text(sh, "Why RF-DETR Two-Stage?", font_size=28, font_name=FONT_BOLD, color=NAVY, bold=True)
        elif sh.has_text_frame and "lorem ipsum" in sh.text_frame.text.lower():
            sh.left = Inches(11.05)
            sh.top = Inches(7.84)
            sh.width = Inches(7.95)
            sh.height = Inches(2.75)
            set_text(
                sh,
                "• 415 images refined across 11 versions (267 -> 350 ID fixes -> 415; 349/33/33 split, 861 pitch instances, 26 FIFA landmarks).\n"
                "• Beat v2 1-stage preview (0%) and v7/v9 YOLOv8x-pose (99.5% mAP) with 100.0% mAP@50 & cleaner RANSAC homography.",
                font_size=20,
                color=NAVY,
                line_spacing=1.22,
            )
    set_notes(
        s6,
        "Slide 06 (05:10 - 06:20): Our second custom Roboflow dataset, keypoints-ovj9c, maps all 26 FIFA futsal court landmarks "
        "across 415 annotated images (349 train / 33 valid / 33 test) built over 11 versions — including version 8 where we audited "
        "and corrected keypoint ID ordering. We systematically benchmarked three architectures: the single-stage preview failed (0%), "
        "YOLOv8x-pose reached 99.5% mAP@50, and our deployed RF-DETR Keypoint Two-Stage model achieved 100.0% mAP@50, 100% precision, "
        "and 100% recall — giving rock-solid 40x20m RANSAC homographies.",
    )

    # =========================================================================
    # SLIDE 07 — System Pipeline (T06 The Process — Lime/Blue Wireframe Globe)
    # =========================================================================
    s7 = clone_slide(prs, tpl[5])
    # Move /page 06 cleanly ABOVE "system pipeline." so zero letters are covered!
    s7.shapes[3].left = Inches(1.12)
    s7.shapes[3].top = Inches(2.65)
    s7.shapes[5].left = Inches(1.12)
    s7.shapes[5].top = Inches(2.96)
    set_text(s7.shapes[5], "/page 06", font_size=26, color=NAVY)
    s7.shapes[6].left = Inches(3.68)
    s7.shapes[6].top = Inches(3.15)
    s7.shapes[2].left = Inches(1.12)
    s7.shapes[2].top = Inches(3.85)
    s7.shapes[2].width = Inches(8.40)
    s7.shapes[2].height = Inches(3.45)
    set_text(s7.shapes[2], "system\npipeline.", font_size=102, font_name=FONT_BOLD, color=NAVY, bold=True, line_spacing=0.96)
    set_text(s7.shapes[11], "#architecture", font_size=26, color=NAVY)
    set_text(
        s7.shapes[13],
        "Perception & Scene Gating (Phases 1-2)\nSingle-pass RF-DETR (caches balls.csv), ByteTrack, court-masked CIELAB K-Means teams, pre-detection close-up pause, and cut-aware 26-KP RANSAC homography.",
        font_size=22,
        color=NAVY,
        line_spacing=1.22,
    )
    s7.shapes[13].height = Inches(2.25)
    set_text(
        s7.shapes[15],
        "Tactical & Event Engine (Phases 3-4)\nRolling-median position & velocity smoothing (36 km/h physical cap), Voronoi pitch control, team convex hulls, interpolated ball possession, passes & >=3 m/s shots.",
        font_size=22,
        color=NAVY,
        line_spacing=1.22,
    )
    s7.shapes[15].height = Inches(2.25)
    set_text(
        s7.shapes[17],
        "Identity & Broadcast Export (Phases 5-6)\nTemporal-spread Top-10 sharp crops + shorts fallback, 4-bit Qwen2.5-VL logit gating, conflict-aware Hungarian Re-ID, H.264 video + 2D radar + SQLite + 4 charts.",
        font_size=22,
        color=NAVY,
        line_spacing=1.22,
    )
    s7.shapes[17].height = Inches(2.25)
    set_notes(
        s7,
        "Slide 07 (06:20 - 07:30): Everything runs inside one clean, resumable Python package (src/futsal/) orchestrated in six decoupled stages. "
        "Crucially, Phase 1 caches ball detections to balls.csv so Phase 4 never runs duplicate detection inference, and Phase 1-4 skip redundant "
        "intermediate video encoding until Phase 5 composites the final H.264 broadcast, standalone 2D radar, SQLite telemetry, and 4 tactical charts.",
    )

    # =========================================================================
    # SLIDE 08 — Broadcast Scene Gating (T05 Off-White Clean Showcase!)
    # =========================================================================
    s8 = clone_slide(prs, tpl[4])
    s8.shapes[7].left = Inches(1.00)
    s8.shapes[7].top = Inches(0.45)
    s8.shapes[8].left = Inches(1.00)
    s8.shapes[8].top = Inches(0.76)
    set_text(s8.shapes[8], "#reliability", font_size=26, color=NAVY)
    s8.shapes[2].left = Inches(16.00)
    s8.shapes[2].top = Inches(0.45)
    s8.shapes[3].left = Inches(16.00)
    s8.shapes[3].top = Inches(0.76)
    set_text(s8.shapes[3], "/page 07", font_size=26, color=NAVY)
    s8.shapes[1].left = Inches(1.00)
    s8.shapes[1].top = Inches(1.55)
    s8.shapes[1].width = Inches(17.50)
    s8.shapes[1].height = Inches(1.25)
    set_text(s8.shapes[1], "broadcast scene gating.", font_size=68, font_name=FONT_ULTRA, color=NAVY, bold=True, align=PP_ALIGN.LEFT)
    # Left narrative bullets (edit BEFORE dropping shapes so indices don't shift!)
    s8.shapes[9].left = Inches(1.00)
    s8.shapes[9].top = Inches(3.20)
    s8.shapes[9].width = Inches(8.55)
    s8.shapes[9].height = Inches(6.95)
    set_text(
        s8.shapes[9],
        "Why It Matters:\nTV broadcasts constantly cut to bench close-ups, zoomed celebrations, and replays — corrupting heatmaps and wasting detector calls.\n\n"
        "How BroadcastSceneManager Works:\n"
        "• Calibrates a 2-zone spatial HSV signature (top arena band vs lower court) of the wide broadcast camera.\n"
        "• Runs a fast pre-check + box-scale zoom guard BEFORE calling RF-DETR.\n"
        "• On 1112.mp4 (60s): skipped all 410 close-up/replay frames (0 API calls) and reset ByteTrack cleanly on wide return.",
        font_size=21,
        color=NAVY,
        line_spacing=1.24,
    )
    drop_shapes(s8, [4, 6])  # remove arrow cursor and mismatched grey laptop vector
    # Clean sleek dark-navy showcase card on right with crisp lime caption bar!
    add_card(s8, 10.00, 3.15, 9.05, 6.22, fill_color=NAVY, border_color=NAVY, border_pt=2.5, rounded=True)
    add_pic_fit(s8, PACK / "images/04_bra_arg_1112_closeup_tracking_paused.png", 10.14, 3.28, 8.77, 4.94)
    add_textbox(
        s8,
        10.16,
        8.40,
        8.73,
        0.78,
        "1112.mp4 · Frame 1210 — TRACKING PAUSED (0 RF-DETR calls, clean resume at 48.3s)",
        font_size=17,
        font_name=FONT_BOLD,
        color=LIME,
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    set_notes(
        s8,
        "Slide 08 (07:30 - 08:40): Real TV broadcasts never stay on one static wide camera. Our BroadcastSceneManager learns a 2-zone "
        "spatial reference of the wide camera and gates every frame BEFORE neural detection. On 60 seconds of the Brazil vs Argentina Final, "
        "it cleanly paused all 410 close-up and replay frames (frames 1041 to 1450) with zero detector calls, rendered raw footage with a subtle "
        "TRACKING PAUSED pill shown on the right, and resumed tracking cleanly when wide play returned.",
    )

    # =========================================================================
    # SLIDE 09 — Jersey OCR & Hungarian Re-ID (T02 Soft Lime)
    # =========================================================================
    s9 = clone_slide(prs, tpl[1])
    s9.shapes[1].left = Inches(1.12)
    s9.shapes[1].top = Inches(0.68)
    s9.shapes[1].width = Inches(10.20)
    s9.shapes[1].height = Inches(2.65)
    set_text(s9.shapes[1], "jersey ocr\n& re-id.", font_size=90, font_name=FONT_BOLD, color=NAVY, bold=True, line_spacing=0.96)
    s9.shapes[2].left = Inches(1.12)
    s9.shapes[2].top = Inches(3.65)
    s9.shapes[7].left = Inches(1.12)
    s9.shapes[7].top = Inches(3.96)
    set_text(s9.shapes[7], "/page 08", font_size=26, color=NAVY)
    s9.shapes[3].left = Inches(4.25)
    s9.shapes[3].top = Inches(3.65)
    s9.shapes[8].left = Inches(4.25)
    s9.shapes[8].top = Inches(3.96)
    set_text(s9.shapes[8], "#qwen25vl", font_size=26, color=NAVY)
    drop_shapes(s9, [4, 6, 9])
    # Move body box to left below title/pills
    s9.shapes[4].left = Inches(1.12)  # original shape 5 shifted to index 4 after dropping 4
    s9.shapes[4].top = Inches(4.90)
    s9.shapes[4].width = Inches(10.55)
    s9.shapes[4].height = Inches(5.65)
    set_text(
        s9.shapes[4],
        "1. Two-Stage RF-DETR + IoS Harvesting: Matches Stage-1 tight padded jersey number boxes to players via Intersection over Smaller Area (IoS >= 0.80, rejecting ambiguous overlaps), with sharp torso & shorts fallback.\n\n"
        "2. Zero-Latency Softmax Gating: Inspects greedy digit-token probabilities (output_scores=True) + FIFA 1-14 squad bounds — abstaining cleanly on blurry shirts instead of hallucinating.\n\n"
        "3. Iterative Conflict-Aware Hungarian 1-to-1: Guarantees simultaneous teammates NEVER collide while disjoint fragments stitch via jersey # + SigLIP embeddings.",
        font_size=20.0,
        color=NAVY,
        line_spacing=1.20,
    )
    # Right: full-height razor-sharp Top-K crop harvesting grid (07_topk_crop_harvesting_1126.jpg)
    add_card(s9, 12.15, 0.72, 6.95, 9.82, fill_color=NAVY, border_color=NAVY, border_pt=2.5, rounded=True)
    add_pic_fit(s9, PACK / "images/07_topk_crop_harvesting_1126.jpg", 12.28, 0.84, 6.69, 9.58)
    set_notes(
        s9,
        "Slide 09 (08:40 - 09:50): Naive frame-by-frame whole-torso OCR struggles with motion blur and striped shirts. "
        "Inspired by Roboflow's Basketball AI pipeline, we upgraded TrackJerseyResolver into a true two-stage solver: Stage 1 RF-DETR "
        "detects tight jersey number boxes (numbers.csv), matches them cleanly to players via Intersection over Smaller Area (IoS >= 0.80, "
        "rejecting ambiguous overlaps), pads and upscales them for 4-bit Qwen2.5-VL-3B with softmax abstention + FIFA 1-14 bounds, "
        "and falls back to Top-10 sharp torso/shorts crops when needed — solved globally via iterative conflict-aware Hungarian 1-to-1 assignment. "
        "On 1126.mp4 this jumped accuracy from 7/7 to 9/9 exact players (all 5/5 KAZ + 4 LBY)!",
    )

    # =========================================================================
    # SLIDE 10 — OCR Upgrade: SmolVLM vs Qwen2.5-VL (T08 Dark Navy 2-Column)
    # =========================================================================
    s10 = clone_slide(prs, tpl[7])
    s10.shapes[4].left = Inches(0.98)
    s10.shapes[4].top = Inches(0.45)
    s10.shapes[8].left = Inches(0.98)
    s10.shapes[8].top = Inches(0.76)
    set_text(s10.shapes[8], "/page 09", font_size=26, color=NAVY)
    s10.shapes[3].left = Inches(15.10)
    s10.shapes[3].top = Inches(0.45)
    s10.shapes[7].left = Inches(15.10)
    s10.shapes[7].top = Inches(0.76)
    set_text(s10.shapes[7], "#ocrupgrade", font_size=26, color=NAVY)
    s10.shapes[1].left = Inches(0.98)
    s10.shapes[1].top = Inches(1.42)
    s10.shapes[1].width = Inches(17.80)
    s10.shapes[1].height = Inches(1.18)
    s10.shapes[1].text_frame.vertical_anchor = MSO_ANCHOR.TOP
    set_text(s10.shapes[1], "smolvlm vs qwen2.5-vl.", font_size=66, font_name=FONT_ULTRA, color=OFFWHITE, bold=True, align=PP_ALIGN.LEFT)
    drop_shapes(s10, [0, 2, 5, 10, 11])  # clean dark canvas for wide Before/After image!
    # Wide Before vs After panel centered prominently!
    add_card(s10, 0.98, 2.92, 18.04, 5.75, fill_color=NAVY_CARD, border_color=LIME, border_pt=2.2, rounded=True)
    add_pic_fit(s10, PACK / "images/06_ocr_upgrade_before_vs_after_1112.png", 1.12, 3.02, 17.76, 5.55)
    # Reposition bottom 2 comparison columns cleanly below the Before/After graphic
    text_boxes = [sh for sh in s10.shapes if sh.has_text_frame and "lorem ipsum" in sh.text_frame.text.lower()]
    if len(text_boxes) >= 2:
        text_boxes[0].left = Inches(1.05)
        text_boxes[0].top = Inches(8.88)
        text_boxes[0].width = Inches(8.65)
        text_boxes[0].height = Inches(2.05)
        set_text(
            text_boxes[0],
            "BEFORE (SmolVLM-500M Whole Torso + CLAHE): Low-contrast green-on-yellow BRA #7 misread as #2; BRA #13, ARG #13 & striped ARG #14 missed; generic A/B radar.",
            font_size=20,
            color=MUTED_LIGHT,
            line_spacing=1.2,
        )
        text_boxes[1].left = Inches(10.25)
        text_boxes[1].top = Inches(8.88)
        text_boxes[1].width = Inches(8.75)
        text_boxes[1].height = Inches(2.05)
        set_text(
            text_boxes[1],
            "AFTER (RF-DETR Numbers + IoS + Local 4-bit Qwen2.5-VL-3B): Fixed BRA #7 & #13, recovered BRA #6 & striped ARG #14 (50.5% frames labeled!), stitched BRA #7, #4 & ARG #13 across cut!",
            font_size=20,
            color=LIME,
            bold=True,
            line_spacing=1.2,
        )
    set_notes(
        s10,
        "Slide 10 (09:50 - 10:50): Here is a direct side-by-side ablation on the exact same frame (frame 520) of the World Cup Final. "
        "SmolVLM-500M on whole torsos misread Brazil's low-contrast green-on-yellow #7 as #2 and missed Brazil #13, Argentina #13, and Argentina #14. "
        "Upgrading locally to our two-stage RF-DETR numbers detector + IoS matching + 4-bit NF4 Qwen2.5-VL-3B-Instruct (just 2.54 GB VRAM) "
        "fixed BRA #7 and #13, recovered BRA #6 and striped ARG #14 (boosting labeled track-frames from 36.0% to 50.5%!), stitched BRA #7, BRA #4, "
        "and ARG #13 across the 13.7-second camera cut, and produced live PASS: #13 -> #14 (ARG) on screen.",
    )

    # =========================================================================
    # SLIDE 11 — Live Video Demo 1: KAZ vs LBY (T05 Off-White — 2 EMBEDDED MP4s!)
    # =========================================================================
    s11 = clone_slide(prs, tpl[4])
    s11.shapes[7].left = Inches(0.90)
    s11.shapes[7].top = Inches(0.45)
    s11.shapes[8].left = Inches(0.90)
    s11.shapes[8].top = Inches(0.76)
    set_text(s11.shapes[8], "#livedemo", font_size=26, color=NAVY)
    s11.shapes[2].left = Inches(16.00)
    s11.shapes[2].top = Inches(0.45)
    s11.shapes[3].left = Inches(16.00)
    s11.shapes[3].top = Inches(0.76)
    set_text(s11.shapes[3], "/page 10", font_size=26, color=NAVY)
    s11.shapes[1].left = Inches(0.90)
    s11.shapes[1].top = Inches(1.52)
    s11.shapes[1].width = Inches(18.00)
    s11.shapes[1].height = Inches(1.20)
    set_text(s11.shapes[1], "demo 1: kaz vs lby.", font_size=70, font_name=FONT_ULTRA, color=NAVY, bold=True, align=PP_ALIGN.LEFT)
    drop_shapes(s11, [0, 4, 5, 6, 9])  # clean canvas for 2 crisp playable MP4 videos!

    # Left Video: 1126.mp4 (7.1 MB)
    add_card(s11, 0.90, 3.05, 8.85, 5.80, fill_color=NAVY, border_color=NAVY, border_pt=2.5, rounded=True)
    add_video_box(
        s11,
        PACK / "videos/01_kaz_vs_lby_1126_broadcast.mp4",
        PACK / "images/01_kaz_lby_1126_live_pass_and_jerseys.png",
        1.04,
        3.18,
        8.57,
        4.82,
    )
    add_textbox(
        s11,
        1.08,
        8.10,
        8.50,
        0.65,
        "1126.mp4 (10s)  ·  9/9 Jerseys (100% — ALL 5/5 KAZ!)  ·  PASS: #14 -> #2 & #8 -> #14",
        font_size=17.5,
        font_name=FONT_BOLD,
        color=LIME,
        bold=True,
        align=PP_ALIGN.CENTER,
    )

    # Right Video: 11266.mp4 (5.8 MB)
    add_card(s11, 10.25, 3.05, 8.85, 5.80, fill_color=NAVY, border_color=NAVY, border_pt=2.5, rounded=True)
    add_video_box(
        s11,
        PACK / "videos/02_kaz_vs_lby_11266_broadcast.mp4",
        PACK / "images/02_kaz_lby_11266_attack_and_jerseys.png",
        10.39,
        3.18,
        8.57,
        4.82,
    )
    add_textbox(
        s11,
        10.43,
        8.10,
        8.50,
        0.65,
        "11266.mp4 (8.2s)  ·  6 Jerseys (KAZ #3, #14; LBY #2, #4, #12)  ·  4 Passes · 71.9% Ctrl",
        font_size=17.5,
        font_name=FONT_BOLD,
        color=SKY,
        bold=True,
        align=PP_ALIGN.CENTER,
    )

    # Bottom summary strip
    bar = add_card(s11, 0.90, 9.20, 18.20, 1.25, fill_color=LIME, border_color=NAVY, border_pt=1.8, rounded=True)
    set_text(
        bar,
        "Click either video in Slide Show mode to play live H.264 output  |  Stage-1 RF-DETR numbers unlocked KAZ #14, LBY #4, KAZ #3 & LBY #2  |  Synchronized KAZ/LBY HUD + 2D Radar",
        font_size=20,
        font_name=FONT_BOLD,
        color=NAVY,
        bold=True,
        align=PP_ALIGN.CENTER,
    )
    set_notes(
        s11,
        "Slide 11 (10:50 - 11:55) [LIVE PLAYABLE MP4 VIDEOS]: Click the left video (1126.mp4) first — with our two-stage RF-DETR numbers model, "
        "all 9 human-legible players are now resolved with 100% accuracy (ALL 5 of 5 Kazakhstan players #2, #5, #8, #9, #14 including far-touchline #14, "
        "plus Libya #3, #4, #5, #8) — upgrading the bottom-left pass banner to PASS: #14 -> #2 (KAZ) and PASS: #8 -> #14 (KAZ). "
        "Then play 11266.mp4 on the right showing 4 passes and newly recovered tiny chest numbers KAZ #3 and LBY #2 alongside KAZ #14 and LBY #4/#12.",
    )

    # =========================================================================
    # SLIDE 12 — Live Video Demo 2: BRA vs ARG 60s + Radar (T03 Dark Navy — 2 EMBEDDED MP4s!)
    # =========================================================================
    s12 = clone_slide(prs, tpl[2])
    s12.shapes[2].left = Inches(0.90)
    s12.shapes[2].top = Inches(0.45)
    s12.shapes[9].left = Inches(0.90)
    s12.shapes[9].top = Inches(0.76)
    set_text(s12.shapes[9], "#worldcupfinal", font_size=24, color=NAVY)
    s12.shapes[1].left = Inches(16.10)
    s12.shapes[1].top = Inches(0.45)
    s12.shapes[8].left = Inches(16.10)
    s12.shapes[8].top = Inches(0.76)
    set_text(s12.shapes[8], "/page 11", font_size=26, color=NAVY)
    drop_shapes(s12, [0, 3, 4, 5, 6, 7, 10, 11, 12, 13])
    add_textbox(
        s12,
        0.90,
        1.52,
        18.00,
        1.05,
        "demo 2: bra vs arg (60s).",
        font_size=58,
        font_name=FONT_BOLD,
        color=OFFWHITE,
        bold=True,
    )

    # Left BIG Playable Broadcast Video (03_bra_vs_arg_1112_60s_broadcast.mp4)
    add_card(s12, 0.90, 2.82, 11.45, 7.75, fill_color=NAVY_CARD, border_color=LIME, border_pt=2.5, rounded=True)
    add_video_box(
        s12,
        PACK / "videos/03_bra_vs_arg_1112_60s_broadcast.mp4",
        PACK / "images/03_bra_arg_1112_before_cut_jerseys.png",
        1.05,
        2.96,
        11.15,
        6.27,
    )
    add_textbox(
        s12,
        1.08,
        9.42,
        11.10,
        0.95,
        "1112.mp4 (60s FIFA Final) — Click to play: 6/6 exact jerseys (50.5% frames!) -> 410f pause -> 3 cross-cut stitches -> BRA #7 80 km/h shot!",
        font_size=17.5,
        font_name=FONT_BOLD,
        color=LIME,
        bold=True,
        align=PP_ALIGN.CENTER,
    )

    # Right Top: Synchronized Playable Standalone 2D Radar Video!
    add_card(s12, 12.68, 2.82, 6.42, 4.05, fill_color=NAVY_CARD, border_color=SKY, border_pt=2.2, rounded=True)
    add_video_box(
        s12,
        PACK / "videos/03_bra_vs_arg_1112_60s_radar.mp4",
        PACK / "images/12_radar_poster_1112_f520.png",
        12.92,
        2.94,
        5.94,
        3.38,
    )
    add_textbox(
        s12,
        12.80,
        6.38,
        6.18,
        0.42,
        "Synchronized Standalone 2D Voronoi Radar (MP4)",
        font_size=15.5,
        font_name=FONT_BOLD,
        color=SKY,
        bold=True,
        align=PP_ALIGN.CENTER,
    )

    # Right Bottom: 4 Timestamp Milestone Pills (taller 0.80 in cards so 2 lines fit cleanly inside!)
    milestones = [
        ("00.0 – 34.7s", "BRA #4,#6,#7,#13 & striped ARG #13,#14 exact"),
        ("34.7 – 48.3s", "TRACKING PAUSED on 410 close-up frames"),
        ("48.3 – 60.0s", "BRA #7 (1,384f), ARG #13 & BRA #4 stitched"),
        ("59.0s Event", "BRA #7 credited with 22.2 m/s (80 km/h) shot"),
    ]
    for idx_m, (ts, desc) in enumerate(milestones):
        yy = 7.05 + idx_m * 0.90
        add_card(s12, 12.68, yy, 6.42, 0.80, fill_color=NAVY_CARD, border_color=LIME if idx_m == 3 else SKY, border_pt=1.3, rounded=True)
        add_textbox(s12, 12.82, yy + 0.19, 1.72, 0.44, ts, font_size=14.5, font_name=FONT_BOLD, color=LIME, bold=True)
        add_textbox(s12, 14.52, yy + 0.12, 4.48, 0.60, desc, font_size=14, font_name=FONT_REG, color=OFFWHITE, line_spacing=1.10)
    set_notes(
        s12,
        "Slide 12 (11:55 - 13:10) [LIVE PLAYABLE 60s WORLD CUP FINAL + 2D RADAR]: Play the main 60-second video on the left and "
        "highlight all four automated behaviors: wide tracking of 6/6 exact jerseys (BRA #4, #6, #7, #13 and striped ARG #13, #14 — 50.5% of all track-frames!); "
        "instant TRACKING PAUSED gating on the coach/bench close-ups (34.7-48.3s); three players stitched cleanly across the cut (BRA #7 and ARG #13 for all 1,384 wide frames, plus BRA #4); "
        "and the 80 km/h shot at 59.0s now automatically credited by jersey number to BRA #7 (Dyego) — mirrored on the playable 2D Voronoi radar on the right.",
    )

    # =========================================================================
    # SLIDE 13 — Quantitative Evaluation Results (T07 Off-White + Native Table!)
    # =========================================================================
    s13 = clone_slide(prs, tpl[6])
    s13.shapes[2].left = Inches(0.95)
    s13.shapes[2].top = Inches(0.45)
    s13.shapes[4].left = Inches(0.95)
    s13.shapes[4].top = Inches(0.76)
    set_text(s13.shapes[4], "/page 12", font_size=26, color=NAVY)
    s13.shapes[1].left = Inches(15.10)
    s13.shapes[1].top = Inches(0.45)
    s13.shapes[3].left = Inches(15.10)
    s13.shapes[3].top = Inches(0.76)
    set_text(s13.shapes[3], "#benchmarks", font_size=26, color=NAVY)
    s13.shapes[0].left = Inches(0.95)
    s13.shapes[0].top = Inches(1.44)
    s13.shapes[0].width = Inches(18.00)
    s13.shapes[0].height = Inches(1.20)
    s13.shapes[0].text_frame.vertical_anchor = MSO_ANCHOR.TOP
    set_text(s13.shapes[0], "evaluation results.", font_size=68, font_name=FONT_ULTRA, color=NAVY, bold=True, align=PP_ALIGN.LEFT)
    drop_shapes(s13, [5, 6, 7, 8, 9, 10, 11])

    # Native styled PowerPoint table (6 rows x 4 cols)
    rows_data = [
        ["Component / Video", "Dataset / Duration", "Key Measured Metric", "Verification Detail"],
        ["new_futsal (RF-DETR Small)", "974 imgs · 11,326 boxes", "91.21% mAP@50 · 93.1% P", "7,506 players, 2,153 numbers (NEW), 844 GKs, 823 balls"],
        ["keypoints-ovj9c (2-Stage)", "415 imgs · 11 versions", "100.0% mAP@50 · 100% R", "Beat YOLOv8x-pose (99.5%) & 1-stage preview (0%)"],
        ["1126.mp4 (KAZ vs LBY)", "10.0s (300 frames)", "9/9 Jerseys (100%) · 3P", "ALL 5/5 KAZ (#2,#5,#8,#9,#14) + LBY #3,#4,#5,#8; 0 errors"],
        ["11266.mp4 (KAZ vs LBY)", "8.2s (245 frames)", "6 Jerseys · 4P · 71.9% Ctrl", "945 Stage-1 number boxes; recovered chest KAZ #3 & LBY #2"],
        ["1112.mp4 (BRA vs ARG)", "60.0s (1,800 frames)", "50.5% Labeled · 410 Paused", "6/6 exact (BRA #4,#6,#7,#13; ARG #13,#14); #7 80 km/h shot; 71/71 tests"],
    ]
    tbl_shape = s13.shapes.add_table(len(rows_data), 4, Inches(0.95), Inches(2.98), Inches(18.10), Inches(4.60))
    tbl = tbl_shape.table
    col_w = [4.0, 3.3, 3.8, 7.0]
    for ci, cw in enumerate(col_w):
        tbl.columns[ci].width = Inches(cw)
    for ri, rvals in enumerate(rows_data):
        for ci, val in enumerate(rvals):
            cell = tbl.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = NAVY
            elif ri % 2 == 1:
                cell.fill.fore_color.rgb = LIME
            else:
                cell.fill.fore_color.rgb = OFFWHITE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            run = p.add_run()
            run.text = val
            run.font.name = FONT_BOLD if (ri == 0 or ci == 0) else FONT_REG
            run.font.size = Pt(18.5 if ri == 0 else 16)
            run.font.bold = ri == 0 or ci == 0
            run.font.color.rgb = OFFWHITE if ri == 0 else NAVY

    # Bottom visual strip: Ball Recovery Before/After + K-Means Team Calibration
    add_card(s13, 0.95, 7.90, 9.45, 2.75, fill_color=NAVY, border_color=NAVY, border_pt=1.8, rounded=True)
    add_pic_fit(s13, LEGACY_ASSETS / "ball_before_after.jpg", 1.07, 7.98, 9.21, 2.59)
    add_card(s13, 10.70, 7.90, 8.35, 2.75, fill_color=NAVY, border_color=NAVY, border_pt=1.8, rounded=True)
    add_pic_fit(s13, PACK / "images/08_team_calibration_kaz_lby_1126.jpg", 10.82, 7.98, 8.11, 2.59)
    set_notes(
        s13,
        "Slide 13 (13:10 - 13:55): Here is the complete quantitative summary uniting our Roboflow training benchmarks and live two-stage broadcast "
        "evaluations: 91.21% mAP@50 (93.1% precision) across 11,326 boxes including 2,153 jersey number boxes, 100.0% mAP@50 on 415 26-keypoint images, "
        "9/9 exact jerseys (all 5/5 Kazakhstan players!) on 1126.mp4, 50.5% labeled track-frames and 6/6 exact jerseys with 410 paused frames on 1112.mp4, "
        "2.54 GB peak local VRAM, and 71/71 passing automated pytest tests.",
    )

    # =========================================================================
    # SLIDE 14 — Automated Tactical Analytics Charts (T03 Dark Navy Full 2x2 Grid!)
    # =========================================================================
    s14 = clone_slide(prs, tpl[2])
    s14.shapes[2].left = Inches(0.90)
    s14.shapes[2].top = Inches(0.45)
    s14.shapes[9].left = Inches(0.90)
    s14.shapes[9].top = Inches(0.76)
    set_text(s14.shapes[9], "#charts", font_size=26, color=NAVY)
    s14.shapes[1].left = Inches(16.10)
    s14.shapes[1].top = Inches(0.45)
    s14.shapes[8].left = Inches(16.10)
    s14.shapes[8].top = Inches(0.76)
    set_text(s14.shapes[8], "/page 13", font_size=26, color=NAVY)
    drop_shapes(s14, [0, 3, 4, 5, 6, 7, 10, 11, 12, 13])
    add_textbox(
        s14,
        0.90,
        1.48,
        18.00,
        1.05,
        "tactical analytics (40x20m).",
        font_size=56,
        font_name=FONT_BOLD,
        color=OFFWHITE,
        bold=True,
    )

    # Crisp 2x2 layout of all 4 BRA vs ARG dark-mode FIFA charts on Deep Navy!
    add_card(s14, 0.90, 2.74, 7.20, 3.88, fill_color=NAVY_CARD, border_color=SKY, border_pt=1.5, rounded=True)
    add_pic_fit(s14, PACK / "charts/1112_60s_bra_arg/pass_shot_map.png", 1.00, 2.82, 7.00, 3.72)

    add_card(s14, 8.38, 2.74, 10.72, 3.88, fill_color=NAVY_CARD, border_color=LIME, border_pt=1.5, rounded=True)
    add_pic_fit(s14, PACK / "charts/1112_60s_bra_arg/team_heatmaps.png", 8.50, 2.82, 10.48, 3.72)

    add_card(s14, 0.90, 6.84, 8.75, 3.92, fill_color=NAVY_CARD, border_color=LIME, border_pt=1.5, rounded=True)
    add_pic_fit(s14, PACK / "charts/1112_60s_bra_arg/tactical_timeline.png", 1.00, 6.92, 8.55, 3.76)

    add_card(s14, 9.95, 6.84, 9.15, 3.92, fill_color=NAVY_CARD, border_color=SKY, border_pt=1.5, rounded=True)
    add_pic_fit(s14, PACK / "charts/1112_60s_bra_arg/player_physical.png", 10.05, 6.92, 8.95, 3.76)
    set_notes(
        s14,
        "Slide 14 (13:55 - 14:40): Beyond annotated video, Phase 5 exports a relational SQLite database (telemetry.db) and four "
        "coaching-ready 40x20m tactical charts: top-left shows the jersey-merged pass network (15 passes) and the single velocity-confirmed "
        "80 km/h shot; top-right shows Brazil vs Argentina occupancy heatmaps; bottom-left proves our Broadcast Scene Gate left a clean null "
        "gap during the 34.7-48.3s close-ups; bottom-right tracks physical distance and sprint speed (ARG #13 covering 83.8m continuously across the cut).",
    )

    # =========================================================================
    # SLIDE 15 — Conclusions & Future Roadmap (T08 Dark Navy 2-Card Layout)
    # =========================================================================
    s15 = clone_slide(prs, tpl[7])
    s15.shapes[4].left = Inches(1.00)
    s15.shapes[4].top = Inches(0.45)
    s15.shapes[8].left = Inches(1.00)
    s15.shapes[8].top = Inches(0.76)
    set_text(s15.shapes[8], "/page 14", font_size=26, color=NAVY)
    s15.shapes[3].left = Inches(15.10)
    s15.shapes[3].top = Inches(0.45)
    s15.shapes[7].left = Inches(15.10)
    s15.shapes[7].top = Inches(0.76)
    set_text(s15.shapes[7], "#futurework", font_size=26, color=NAVY)
    s15.shapes[1].left = Inches(1.00)
    s15.shapes[1].top = Inches(1.52)
    s15.shapes[1].width = Inches(18.00)
    s15.shapes[1].height = Inches(1.18)
    set_text(s15.shapes[1], "conclusions & roadmap.", font_size=66, font_name=FONT_ULTRA, color=OFFWHITE, bold=True, align=PP_ALIGN.LEFT)
    # Remove top-right globe [0], chevrons [5, 10], old textboxes [6, 9], and cursor [11]
    drop_shapes(s15, [0, 5, 6, 9, 10, 11])

    # Left Card: Achievements & Honest Limits
    add_card(s15, 1.00, 3.12, 8.75, 7.25, fill_color=NAVY_CARD, border_color=SKY, border_pt=2.2, rounded=True)
    l_hdr = add_card(s15, 1.32, 3.42, 8.11, 0.62, fill_color=SKY, border_color=None, border_pt=0, rounded=True)
    set_text(l_hdr, "KEY ACHIEVEMENTS & HONEST LIMITS", font_size=19, font_name=FONT_BOLD, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
    add_textbox(
        s15,
        1.35,
        4.28,
        8.05,
        5.85,
        "• End-to-end single-camera futsal analytics running locally on a 4 GB GTX 1650 Ti (2.54 GB peak VRAM, 71/71 passing tests).\n\n"
        "• Custom Roboflow RF-DETR 4-class detector (11,326 boxes incl. 2,153 numbers) + 26-KP court model -> 9/9 (100%) on 1126 & 50.5% labeled on 1112.\n\n"
        "• Honest limits: distant blurred stripes still challenge zero-shot VLM OCR (abstain > guess), and fast broadcast pans can split pure-IoU tracks.",
        font_size=20.0,
        font_name=FONT_REG,
        color=OFFWHITE,
        line_spacing=1.22,
    )

    # Right Card: Next Engineering Roadmap
    add_card(s15, 10.25, 3.12, 8.75, 7.25, fill_color=NAVY_CARD, border_color=LIME, border_pt=2.2, rounded=True)
    r_hdr = add_card(s15, 10.57, 3.42, 8.11, 0.62, fill_color=LIME, border_color=None, border_pt=0, rounded=True)
    set_text(r_hdr, "NEXT ENGINEERING ROADMAP", font_size=19, font_name=FONT_BOLD, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
    add_textbox(
        s15,
        10.60,
        4.28,
        8.05,
        5.85,
        "1. Fine-Tune SmolVLM2 / PARSeq on Futsal Number Crops: pair with our Stage-1 numbers box detector for ~20x faster OCR.\n\n"
        "2. Camera-Motion BoT-SORT + OSNet Re-ID: cut track fragmentation in half & match boots/hair across cuts.\n\n"
        "3. Close-Up Replay Gallery: keep stats paused, but harvest sharp zoomed jersey reads to enrich wide tracking.\n\n"
        "4. TensorRT / ONNX Export: real-time live courtside inference.",
        font_size=20.0,
        font_name=FONT_REG,
        color=LIME,
        line_spacing=1.22,
    )
    set_notes(
        s15,
        "Slide 15 (14:40 - 15:20): In conclusion, we proved that pro-grade 40x20m futsal analytics — including two-stage RF-DETR jersey number detection, "
        "IoS matching, and 4-bit Qwen2.5-VL OCR — can run from a single broadcast camera on a consumer 4 GB laptop GPU with strict scientific integrity "
        "(9/9 on 1126.mp4, 6/6 exact and 50.5% labeled frames on 1112.mp4, 71/71 tests). Our next four-step roadmap: fine-tuning PARSeq/SmolVLM2 on tight "
        "futsal number crops for ~20x faster OCR, camera-motion BoT-SORT + OSNet Re-ID, close-up replay identity harvesting, and TensorRT export.",
    )

    # =========================================================================
    # SLIDE 16 — Thank You (T10 Closing)
    # =========================================================================
    s16 = clone_slide(prs, tpl[9])
    s16.shapes[3].top = Inches(2.15)
    s16.shapes[3].height = Inches(5.70)
    set_text(s16.shapes[3], "thank\nyou.", font_size=192, font_name=FONT_ULTRA, color=NAVY, bold=True, line_spacing=0.90)
    s16.shapes[5].left = Inches(4.0)
    s16.shapes[5].top = Inches(9.25)
    s16.shapes[5].width = Inches(12.0)
    s16.shapes[5].height = Inches(0.65)
    set_text(s16.shapes[5], "by: Azamat  |  github.com/azamat-byte/futsal", font_size=26, font_name=FONT_BOLD, color=NAVY, align=PP_ALIGN.CENTER)
    set_text(s16.shapes[6], "Adam Mickiewicz University  ·  Artificial Intelligence  ·  2026", font_size=24, font_name=FONT_BOLD, color=NAVY, align=PP_ALIGN.CENTER)
    s16.shapes[6].left = Inches(4.0)
    s16.shapes[6].width = Inches(12.0)
    set_notes(
        s16,
        "Slide 16 (15:20 - 15:40): Thank you for listening! All source code, 71 automated tests, and the full Roboflow/local pipeline "
        "are available on GitHub at github.com/azamat-byte/futsal. I am happy to answer any questions about our datasets, RF-DETR model "
        "selection, broadcast scene gating, or local 4-bit Qwen2.5-VL OCR!",
    )

    # Remove original 10 template slides cleanly so only our 16 new slides remain
    sldIdLst = prs.slides._sldIdLst
    for _ in range(10):
        sldId = sldIdLst[0]
        rId = sldId.rId
        prs.part.drop_rel(rId)
        sldIdLst.remove(sldId)

    OUT_PACK.parent.mkdir(parents=True, exist_ok=True)
    OUT_PRES.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PRES))
    size_mb = OUT_PRES.stat().st_size / (1024 * 1024)
    print(f"SUCCESS: Built {len(prs.slides)}-slide PPTX ({size_mb:.1f} MB) -> {OUT_PRES}")
    try:
        shutil.copy2(OUT_PRES, OUT_PACK)
        print(f"Copied to -> {OUT_PACK}")
        return OUT_PACK
    except PermissionError:
        fallback = OUT_PACK.with_name(OUT_PACK.stem + "_updated.pptx")
        shutil.copy2(OUT_PRES, fallback)
        print(f"NOTE: {OUT_PACK} is currently open in PowerPoint; saved updated copy -> {fallback}")
        return fallback


if __name__ == "__main__":
    build()
