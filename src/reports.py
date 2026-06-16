"""Downloadable report generation (CSV / PDF)."""

from __future__ import annotations

import io

import pandas as pd


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialise a dataframe to CSV bytes for a Streamlit download button."""
    return df.to_csv(index=False).encode("utf-8")


def build_pdf_report(
    title: str,
    city: str,
    summary: dict[str, str],
    model_table: pd.DataFrame | None = None,
    anomaly_summary: dict[str, int] | None = None,
    date_range: tuple[str, str] | None = None,
) -> bytes:
    """Render a one-page PDF summary report and return it as bytes.

    Uses ReportLab's platypus API; kept dependency-light (no chart images) so it
    works headlessly in any environment.
    """
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph(title, styles["Title"]))
    story.append(Paragraph(f"City: <b>{city}</b>", styles["Normal"]))
    if date_range:
        story.append(
            Paragraph(f"Date range: {date_range[0]} &rarr; {date_range[1]}", styles["Normal"])
        )
    story.append(Spacer(1, 0.4 * cm))

    story.append(Paragraph("Summary statistics", styles["Heading2"]))
    summary_rows = [["Metric", "Value"]] + [[k, v] for k, v in summary.items()]
    story.append(_styled_table(summary_rows, colors))
    story.append(Spacer(1, 0.4 * cm))

    if model_table is not None and not model_table.empty:
        story.append(Paragraph("Model comparison (out-of-sample)", styles["Heading2"]))
        rows = [list(model_table.columns)]
        for _, r in model_table.iterrows():
            rows.append([_fmt(v) for v in r.tolist()])
        story.append(_styled_table(rows, colors))
        story.append(Spacer(1, 0.4 * cm))

    if anomaly_summary:
        story.append(Paragraph("Anomaly detection", styles["Heading2"]))
        rows = [["Type", "Count"]] + [[k.title(), str(v)] for k, v in anomaly_summary.items()]
        story.append(_styled_table(rows, colors))

    doc.build(story)
    return buf.getvalue()


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def _styled_table(rows, colors):
    from reportlab.platypus import Table, TableStyle

    table = Table(rows, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#00b4d8")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef6fb")]),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table
