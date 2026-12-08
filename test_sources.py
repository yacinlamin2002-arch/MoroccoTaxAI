import json
import os
import sys
from pathlib import Path

# Résolution automatique de la racine du projet (contenant le dossier "src")
# pour éviter ModuleNotFoundError lors d'un lancement direct dans Visual Studio.
CURRENT_FILE = Path(__file__).resolve()
for parent in [CURRENT_FILE.parent, *CURRENT_FILE.parents]:
    if (parent / "src").is_dir():
        if str(parent) not in sys.path:
            sys.path.insert(0, str(parent))
        break

os.environ.setdefault("PYTHON_DOTENV_DISABLED", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.retrieval.hybrid_search import charger_systeme, rechercher_hybride


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    question = (
        "Comment se déroule une vérification de comptabilité "
        "au Maroc selon le CGI 2026 ?"
    )

    print("\n1. CHARGEMENT DU SYSTÈME")
    articles, bm25, vector_store = charger_systeme()

    print("\n2. RECHERCHE HYBRIDE")
    documents = rechercher_hybride(
        question,
        articles,
        bm25,
        vector_store,
    )

    print("\n3. INSPECTION DES RÉSULTATS")
    print("Nombre de résultats :", len(documents))

    if not documents:
        print("ATTENTION : Aucun document retourné par rechercher_hybride().")
        return

    for rang, resultat in enumerate(documents, start=1):
        contenu_doc = (
            resultat.get("document", resultat)
            if isinstance(resultat, dict)
            else {}
        )
        metadata = (
            contenu_doc.get("metadata") or {}
            if isinstance(contenu_doc, dict)
            else {}
        )
        texte = (
            str(contenu_doc.get("text") or "")
            if isinstance(contenu_doc, dict)
            else ""
        )

        print("\n" + "=" * 70)
        print(
            f"DOCUMENT {rang} | "
            f"Article {metadata.get('article_number', 'Non identifié')} | "
            f"Score RRF : {metadata.get('rrf_score', 'N/A')}"
        )
        print("=" * 70)
        print(
            "Métadonnées :\n"
            + json.dumps(metadata, ensure_ascii=False, indent=2, default=str)
        )
        print("\nExtrait :")
        print(texte[:500] if texte else "Texte vide.")
        if len(texte) > 500:
            print(f"... [{len(texte) - 500} caractères supplémentaires]")


if __name__ == "__main__":
    main()