
from src.features.conversation_export import (
    extraire_sources_export,
    generer_pdf_conversation,
)


def test_pdf_conversation_vide():
    pdf = generer_pdf_conversation([])
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 1000


def test_pdf_question_reponse():
    messages = [
        {
            "role": "user",
            "content": "Quel est le taux normal de l'IS ?",
        },
        {
            "role": "assistant",
            "content": "Article 19 : 20 %.",
            "sources": [
                {
                    "article_number": "19",
                    "article_title": "Taux",
                    "source_file": "CGI_2026.pdf",
                }
            ],
        },
    ]

    pdf = generer_pdf_conversation(messages)
    assert pdf.startswith(b"%PDF-")
    assert pdf.rstrip().endswith(b"%%EOF")


def test_pdf_texte_long():
    pdf = generer_pdf_conversation([
        {
            "role": "assistant",
            "content": "Analyse fiscale.\n\n" * 500,
        }
    ])

    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 3000


def test_pdf_caracteres_speciaux():
    pdf = generer_pdf_conversation([
        {
            "role": "user",
            "content": "TVA < 20 % & imp\u00f4ts > 0",
        }
    ])

    assert pdf.startswith(b"%PDF-")


def test_sources_export():
    source = {
        "document": {
            "metadata": {
                "article_number": "212",
                "article_title": "Verification",
                "source_file": "CGI_2026.pdf",
            }
        }
    }

    references = extraire_sources_export(
        [source, source]
    )

    assert len(references) == 1
    assert references[0]["article_number"] == "212"
    assert references[0]["source_file"] == "CGI_2026.pdf"
