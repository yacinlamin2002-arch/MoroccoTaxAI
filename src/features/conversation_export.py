
from datetime import datetime
from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
)


NAVY = colors.HexColor("#14283F")
GREEN = colors.HexColor("#087F6D")
GRAY = colors.HexColor("#64748B")


def extraire_sources_export(sources):
    references = []

    for source in sources or []:
        if not isinstance(source, dict):
            continue

        document = source.get("document") or source
        metadata = document.get("metadata") or {}

        numero = (
            metadata.get("article_number")
            or source.get("article_number")
        )

        if not numero:
            continue

        titre = (
            metadata.get("article_title")
            or source.get("article_title")
            or ""
        )

        fichier = (
            metadata.get("source_file")
            or source.get("source_file")
            or ""
        )

        reference = {
            "article_number": str(numero),
            "article_title": str(titre),
            "source_file": str(fichier),
        }

        if reference not in references:
            references.append(reference)

    return references


def _texte_pdf(texte):
    texte = str(texte or "")
    texte = texte.replace("\r\n", "\n")
    return escape(texte).replace("\n", "<br/>")


def _pagination(canvas, doc):
    largeur, hauteur = A4

    canvas.saveState()

    canvas.setStrokeColor(GREEN)
    canvas.setLineWidth(1)
    canvas.line(42, hauteur - 35, largeur - 42, hauteur - 35)

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GRAY)

    canvas.drawString(
        42, 28, "MoroccoTaxAI | CGI 2026"
    )

    canvas.drawRightString(
        largeur - 42, 28, f"Page {doc.page}"
    )

    canvas.restoreState()


def generer_pdf_conversation(messages):
    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=42,
        leftMargin=42,
        topMargin=52,
        bottomMargin=48,
        title="MoroccoTaxAI - Rapport de consultation",
        author="MoroccoTaxAI",
    )

    titre = ParagraphStyle(
        "Titre",
        fontName="Helvetica-Bold",
        fontSize=25,
        leading=30,
        textColor=NAVY,
        spaceAfter=10,
    )

    section = ParagraphStyle(
        "Section",
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=18,
        textColor=GREEN,
        spaceBefore=12,
        spaceAfter=8,
        keepWithNext=True,
    )

    corps = ParagraphStyle(
        "Corps",
        fontName="Helvetica",
        fontSize=10,
        leading=15,
        textColor=NAVY,
        spaceAfter=7,
        splitLongWords=True,
    )

    note = ParagraphStyle(
        "Note",
        parent=corps,
        fontSize=9,
        leading=13,
        textColor=GRAY,
    )

    elements = [
        Paragraph("MoroccoTaxAI", titre),
        Paragraph(
            "Rapport de consultation fiscale",
            section,
        ),
        Paragraph(
            "Code g\u00e9n\u00e9ral des imp\u00f4ts - Edition 2026",
            corps,
        ),
        Paragraph(
            "Date d'export : "
            + datetime.now().astimezone().strftime(
                "%d/%m/%Y %H:%M %Z"
            ),
            note,
        ),
        Spacer(1, 12),
        Paragraph(
            "Document informatif. Les r\u00e9ponses doivent "
            "\u00eatre v\u00e9rifi\u00e9es avant toute d\u00e9cision "
            "juridique ou fiscale.",
            note,
        ),
        Spacer(1, 10),
    ]

    compteur = 0

    for message in messages or []:
        role = message.get("role")
        contenu = message.get("content", "")

        if role == "user":
            compteur += 1
            elements.append(
                Paragraph(
                    f"Question {compteur}",
                    section,
                )
            )

        elif role == "assistant":
            elements.append(
                Paragraph("R\u00e9ponse", section)
            )

            if message.get("generation_error"):
                elements.append(
                    Paragraph(
                        "G\u00e9n\u00e9ration non valid\u00e9e.",
                        note,
                    )
                )
        else:
            continue

        for bloc in str(contenu).split("\n\n"):
            if bloc.strip():
                elements.append(
                    Paragraph(_texte_pdf(bloc), corps)
                )

        if role == "assistant":
            elements.append(
                Paragraph("Sources documentaires", section)
            )

            sources = message.get("sources", [])

            if not sources:
                elements.append(
                    Paragraph(
                        "Aucune r\u00e9f\u00e9rence enregistr\u00e9e.",
                        note,
                    )
                )

            for source in sources:
                reference = (
                    "Article "
                    + source.get("article_number", "")
                    + " | "
                    + source.get("article_title", "")
                    + " | "
                    + source.get("source_file", "")
                )

                elements.append(
                    Paragraph(
                        _texte_pdf(reference),
                        note,
                    )
                )

        elements.append(Spacer(1, 8))

    if not messages:
        elements.append(
            Paragraph("Conversation vide.", corps)
        )

    doc.build(
        elements,
        onFirstPage=_pagination,
        onLaterPages=_pagination,
    )

    return buffer.getvalue()
