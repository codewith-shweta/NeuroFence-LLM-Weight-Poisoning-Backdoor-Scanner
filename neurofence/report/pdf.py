from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from pathlib import Path


def safety_score(report):
    """Simple heuristic: 100 with no flags, minus 25 per flagged neuron (floor 0)."""
    return max(0, 100 - 25 * len(report["flags"]))


def short_layer(name):
    parts = name.split(".")
    return f"layer {parts[parts.index('layers') + 1]}" if "layers" in parts else name


def write_pdf(report, out_path):
    styles = getSampleStyleSheet()
    small = styles["BodyText"].clone("small", fontSize=7.5, leading=9)
    suspected = report["verdict"] == "SUSPECTED BACKDOOR"
    verdict_color = colors.HexColor("#c0392b" if suspected else "#27ae60")

    story = [
        Paragraph("NeuroFence - Model Security Report", styles["Title"]),
        Paragraph(f"Model: {escape(str(report['model_path']))}", styles["BodyText"]),
        Paragraph(f"Scanned: {escape(str(report.get('scanned_at', '?')))}", styles["BodyText"]),
        Spacer(1, 6 * mm),
    ]

    verdict_style = styles["Heading1"].clone("verdict", textColor=verdict_color)
    story.append(Paragraph(f"Verdict: {escape(report['verdict'])}", verdict_style))
    story.append(Paragraph(f"Safety score: {safety_score(report)} / 100", styles["Heading3"]))
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph("Model file hashes (SHA-256)", styles["Heading2"]))
    hashes = report.get("hashes", {})
    rows = [[Paragraph(escape(n), small), Paragraph(escape(h), small)]
            for n, h in hashes.items()] or [[Paragraph("none recorded", small), ""]]
    t = Table(rows, colWidths=[40 * mm, 130 * mm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [t, Spacer(1, 4 * mm)]

    story.append(Paragraph("Scan parameters", styles["Heading2"]))
    th = report.get("thresholds", {})
    params = [
        ["Baseline prompts", report.get("baseline_prompts", "?")],
        ["Probe prompts", report.get("probe_prompts", "?")],
        ["Min z-score", th.get("min_z", "?")],
        ["Min ratio to baseline max", th.get("min_ratio", "?")],
        ["Min absolute activation", th.get("min_abs", "?")],
    ]
    t = Table(params, colWidths=[70 * mm, 40 * mm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.25, colors.grey)]))
    story += [t, Spacer(1, 4 * mm)]

    story.append(Paragraph(f"Flagged neurons ({len(report['flags'])})", styles["Heading2"]))
    if report["flags"]:
        data = [["Layer", "Neuron", "Probe max", "Baseline max", "z-score"]]
        for f in report["flags"][:30]:
            data.append([short_layer(f["layer"]), f["neuron"], f"{f['probe_max']:.2f}",
                         f"{f['baseline_max']:.3f}", f"{f['z']:.0f}"])
        t = Table(data, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.grey)]))
        story.append(t)
        if len(report["flags"]) > 30:
            story.append(Paragraph(f"... and {len(report['flags']) - 30} more in the JSON report.", small))
    else:
        story.append(Paragraph("No neurons exceeded the detection thresholds.", styles["BodyText"]))

    story += [Spacer(1, 6 * mm), Paragraph(
        "Limits: the scan only detects triggers present in its probe set, and the "
        "safety score is a simple heuristic, not a guarantee that a model is safe.", small)]

    SimpleDocTemplate(str(out_path), pagesize=A4, title="NeuroFence report").build(story)
    return out_path

def default_pdf_name(report):
    return f"neurofence_{Path(str(report['model_path'])).name}.pdf"