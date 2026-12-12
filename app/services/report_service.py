# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\services\report_service.py
"""Per-prediction reports: self-contained HTML (Jinja2, inline SVG chart) and PDF (ReportLab).

Both carry the research-demonstration disclaimer at the top and in the footer of every page.
"""

from __future__ import annotations

import html
import io

from jinja2 import Environment, FileSystemLoader, select_autoescape
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import simpleSplit
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.core.config import PROJECT_ROOT, Settings

BRAND = colors.HexColor("#0b4f4a")  # Clinical teal (deep), as in the app
MUTED = colors.HexColor("#55625f")
WARN_INK = colors.HexColor("#6b4500")
WARN_BG = colors.HexColor("#fdf3e1")
INCREASE = "#dc3c3d"
DECREASE = "#2370cd"
_env = Environment(loader=FileSystemLoader(PROJECT_ROOT / "app" / "templates"), autoescape=select_autoescape(["html"]))


def _bars(contributions: list[dict]) -> list[tuple[str, float]]:
    return [(c["feature"], c["attribution"]) for c in contributions]


def svg_chart(contributions: list[dict], width: int = 760) -> str:
    """Horizontal bar chart of SHAP contributions (centre line = no effect)."""
    bars = _bars(contributions)
    row, label_w, pad = 26, 190, 70
    height = row * len(bars) + 30
    scale_max = max(abs(v) for _, v in bars) or 1
    mid = label_w + (width - label_w - pad) / 2
    half = (width - label_w - pad) / 2
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="100%" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="SHAP contributions; the table lists the same values" font-family="Segoe UI, Arial" font-size="12">'
    ]
    for i, (name, v) in enumerate(bars):
        y = 10 + i * row
        w = abs(v) / scale_max * half
        x = mid if v >= 0 else mid - w
        colour = INCREASE if v >= 0 else DECREASE
        parts.append(
            f'<text x="{label_w - 8}" y="{y + 15}" text-anchor="end" fill="#1b1f27">{html.escape(name)}</text>'
        )
        parts.append(f'<rect x="{x:.1f}" y="{y + 3}" width="{max(w, 1):.1f}" height="16" rx="3" fill="{colour}"/>')
        tx = x + w + 6 if v >= 0 else x - 6
        anchor = "start" if v >= 0 else "end"
        parts.append(f'<text x="{tx:.1f}" y="{y + 15}" text-anchor="{anchor}" fill="#1b1f27">{v * 100:+.1f} pp</text>')
    parts.append(f'<line x1="{mid}" y1="4" x2="{mid}" y2="{height - 20}" stroke="#5a6170" stroke-width="1"/>')
    parts.append(
        f'<text x="{mid}" y="{height - 4}" text-anchor="middle" fill="#5a6170">← lowers estimate · raises estimate →</text></svg>'
    )
    return "".join(parts)


def render_html(data: dict, settings: Settings) -> str:
    lime_map = {c["feature"]: c["attribution"] for c in data["lime"]["contributions"]} if data["lime"] else {}
    return _env.get_template("report.html").render(
        d=data,
        svg=svg_chart(data["explanation"]["contributions"]),
        lime_map=lime_map,
        positive_label=settings.data.positive_label.lower(),
    )


def _pdf_chart(contributions: list[dict], width: float) -> Drawing:
    bars = _bars(contributions)
    row, label_w = 16, 48 * mm
    height = row * len(bars) + 16
    drawing = Drawing(width, height)
    scale_max = max(abs(v) for _, v in bars) or 1
    half = (width - label_w - 22 * mm) / 2
    mid = label_w + half
    for i, (name, v) in enumerate(bars):
        y = height - 12 - (i + 1) * row + 4
        w = abs(v) / scale_max * half
        x = mid if v >= 0 else mid - w
        drawing.add(String(label_w - 4, y + 3, name, fontSize=8, textAnchor="end"))
        drawing.add(
            Rect(x, y, max(w, 0.8), 10, fillColor=colors.HexColor(INCREASE if v >= 0 else DECREASE), strokeColor=None)
        )
        drawing.add(
            String(
                x + w + 3 if v >= 0 else x - 3,
                y + 3,
                f"{v * 100:+.1f} pp",
                fontSize=7.5,
                textAnchor="start" if v >= 0 else "end",
            )
        )
    drawing.add(Line(mid, 2, mid, height - 4, strokeColor=MUTED, strokeWidth=0.6))
    return drawing


def render_pdf(data: dict, settings: Settings) -> bytes:
    buffer = io.BytesIO()
    disclaimer = data["disclaimer"]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTED)
        lines = simpleSplit(disclaimer, "Helvetica", 7.5, A4[0] - 54 * mm)
        for i, line in enumerate(lines[:3]):
            canvas.drawString(18 * mm, 13 * mm - i * 9, line)
        canvas.drawRightString(A4[0] - 18 * mm, 13 * mm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=26 * mm,
        title=f"Explanation report {data['patient_id']}",
        author="XAI research prototype",
    )
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle(
        "h1",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        textColor=BRAND,
        fontSize=17,
        alignment=TA_LEFT,
        spaceAfter=2,
    )
    h2 = ParagraphStyle(
        "h2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        textColor=BRAND,
        fontSize=12.5,
        spaceBefore=10,
        spaceAfter=4,
    )
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9.5, leading=13)
    meta = ParagraphStyle("meta", parent=body, fontSize=8.5, textColor=MUTED)
    warn = ParagraphStyle(
        "warn",
        parent=body,
        textColor=WARN_INK,
        backColor=WARN_BG,
        borderColor=colors.HexColor("#b7791f"),
        borderWidth=1,
        borderPadding=6,
        fontName="Helvetica-Bold",
        spaceBefore=6,
        spaceAfter=10,
    )
    p, e = data["prediction"], data["explanation"]
    esc = html.escape
    story = [
        Paragraph(esc(data["title"]), h1),
        Paragraph(
            f"Explanation report · synthetic patient {esc(str(data['patient_id']))} · generated {esc(data['generated_at'])}",
            meta,
        ),
        Paragraph(esc(disclaimer), warn),
        Paragraph("Result", h2),
        Paragraph(
            f"<font size=20 name='Helvetica-Bold' color='#16201f'>{p['probability'] * 100:.0f}%</font> model-estimated probability of "
            f"{esc(settings.data.positive_label.lower())} — <b>{esc(p['predicted_label'])}</b>",
            ParagraphStyle("big", parent=body, leading=26),
        ),
        Paragraph(f"Model: {esc(str(data['model']['name']))} · decision threshold {p['threshold'] * 100:.0f}%", meta),
        Paragraph("Inputs", h2),
    ]
    rows = [["Measurement", "Entered", "Used by the model", "Unit"]] + [
        [
            i["feature"],
            "—" if i["value"] is None else f"{i['value']:g}",
            f"{i['used']:g}" + (" (imputed)" if i["value"] is None else ""),
            i["unit"],
        ]
        for i in data["inputs"]
    ]
    style = TableStyle(
        [
            ("FONT", (0, 0), (-1, -1), "Helvetica", 8.5),
            ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
            ("TEXTCOLOR", (0, 0), (-1, 0), MUTED),
            ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#dfe7e5")),
            ("ALIGN", (1, 0), (2, -1), "RIGHT"),
        ]
    )
    story += [
        Table(rows, colWidths=[55 * mm, 30 * mm, 40 * mm, 40 * mm], style=style),
        Paragraph("Why this estimate (SHAP)", h2),
        _pdf_chart(e["contributions"], doc.width),
    ]
    lime_map = {c["feature"]: c["attribution"] for c in data["lime"]["contributions"]} if data["lime"] else None
    head = ["Rank", "Measurement", "SHAP contribution"] + (["LIME (comparison)"] if lime_map else [])
    crow = [head] + [
        [str(c["rank"]), c["feature"], f"{c['attribution'] * 100:+.1f} pp"]
        + ([f"{lime_map[c['feature']] * 100:+.1f} pp"] if lime_map else [])
        for c in e["contributions"]
    ]
    story += [
        Spacer(1, 4),
        Table(
            crow,
            style=TableStyle([*style.getCommands()[:4], ("ALIGN", (2, 0), (-1, -1), "RIGHT")]),
            hAlign="LEFT",
            colWidths=[14 * mm, 55 * mm, 35 * mm, 35 * mm][: len(head)],
        ),
        Paragraph(
            f"{esc(e['explainer'])}, probability scale. Base value {e['base_value'] * 100:.1f}%; additivity gap "
            f"{e['additivity_gap']:.1e}. pp = percentage points. SHAP describes the model, not causes.",
            meta,
        ),
        Paragraph("In plain language", h2),
    ]
    story += [Paragraph(esc(par), body) for par in data["summary"] if par]
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()
