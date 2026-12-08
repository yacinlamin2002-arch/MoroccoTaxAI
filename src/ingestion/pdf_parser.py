import os
import re
from pathlib import Path

from dotenv import load_dotenv
from llama_cloud import LlamaCloud

# Chemins du projet
ROOT_DIR = Path(__file__).resolve().parents[2]
PDF_PATH = ROOT_DIR / "data" / "raw" / "CGI_2026.pdf"
OUTPUT_PATH = ROOT_DIR / "data" / "processed" / "CGI_2026.md"


def auditer_extraction():
    """Audit statique du Markdown sans relancer une extraction distante."""

    if not OUTPUT_PATH.exists():
        return {
            "existe": False,
            "caracteres": 0,
            "livres": 0,
            "titres_article": 0,
            "vide": True,
        }

    texte = OUTPUT_PATH.read_text(encoding="utf-8")

    return {
        "existe": True,
        "caracteres": len(texte),
        "vide": not texte.strip(),
        "livres": sum(
            1
            for ligne in texte.splitlines()
            if re.match(
                r"^\s{0,3}#{1,6}\s+\*{0,2}LIVRE\s+(?:PREMIER|II|III)\b",
                ligne,
                re.IGNORECASE,
            )
        ),
        "titres_article": sum(
            1
            for ligne in texte.splitlines()
            if re.match(
                r"^\s{0,3}#{1,6}\s+\*{0,2}ARTICLE\b",
                ligne,
                re.IGNORECASE,
            )
        ),
    }


def extraire_cgi():
    print("=== MOROCCOTAXAI : EXTRACTION CGI 2026 ===")

    load_dotenv(ROOT_DIR / ".env", override=False)
    llama_api_key = os.getenv("LLAMA_CLOUD_API_KEY")

    # Vérifications préalables
    if not llama_api_key:
        raise ValueError("Clé LLAMA_CLOUD_API_KEY absente du fichier .env")

    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF introuvable : {PDF_PATH}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"PDF trouvé : {PDF_PATH.name}")
    print("Connexion à LlamaCloud...")

    client = LlamaCloud(api_key=llama_api_key)

    try:
        # 1. Envoyer le PDF
        print("Envoi du PDF vers LlamaCloud...")
        fichier = client.files.create(
            file=str(PDF_PATH),
            purpose="parse"
        )

        print(f"Document envoyé. ID : {fichier.id}")

        # 2. Lancer Parse V2 et attendre le résultat
        print("Démarrage de l'extraction Parse V2...")
        print("Cette opération peut prendre plusieurs minutes.")

        resultat = client.parsing.parse(
            file_id=fichier.id,
            tier="agentic",
            version="latest",
            expand=["markdown"],
            verbose=True,
            timeout=7200
        )

        # 3. Vérifier le résultat
        if not resultat.markdown or not resultat.markdown.pages:
            raise RuntimeError("Aucune page Markdown retournée.")

        pages_markdown = []

        for page in resultat.markdown.pages:
            if page.success and page.markdown:
                pages_markdown.append(page.markdown)

        if not pages_markdown:
            raise RuntimeError("Aucun contenu Markdown exploitable.")

        # 4. Enregistrer le Markdown
        texte_markdown = "\n\n".join(pages_markdown)

        if not texte_markdown.strip():
            raise RuntimeError("Le contenu extrait est vide.")

        fichier_temporaire = OUTPUT_PATH.with_suffix(".tmp.md")
        fichier_temporaire.write_text(
            texte_markdown,
            encoding="utf-8"
        )
        fichier_temporaire.replace(OUTPUT_PATH)

        print("\n=== EXTRACTION TERMINÉE ===")
        print(f"Pages extraites : {len(pages_markdown)}")
        print(f"Caractères : {len(texte_markdown):,}")
        print(f"Fichier créé : {OUTPUT_PATH}")

    finally:
        client.close()


if __name__ == "__main__":
    extraire_cgi()