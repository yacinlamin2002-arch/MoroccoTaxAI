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

from src.generation.answer_generator import extraire_donnees
from src.retrieval.hybrid_search import charger_systeme, rechercher_hybride


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    print("Chargement du système...")
    articles, bm25, vector_store = charger_systeme()

    question = (
        "Comment se déroule une vérification de comptabilité "
        "au Maroc selon le CGI 2026 ?"
    )
    print(f"Recherche des articles pour : {question}")

    docs = rechercher_hybride(
        question,
        articles,
        bm25,
        vector_store,
    )

    print("\n===== VÉRIFICATION DE L'EXTRACTION =====")

    if not docs:
        print("ATTENTION : Aucun document retourné par rechercher_hybride().")
        return

    extractions_valides = 0

    for i, doc in enumerate(docs, start=1):
        texte_brut, meta_brut = extraire_donnees(doc)

        texte = str(texte_brut or "")
        meta = dict(meta_brut or {})

        numero = meta.get("article_number", "NON IDENTIFIÉ")
        titre = meta.get("article_title", "Sans titre")
        sources = meta.get("sources", [])
        score_rrf = meta.get("rrf_score")

        print(f"\nDocument {i}")
        print(f"Article : {numero} ({titre})")
        print(f"Longueur du texte : {len(texte)} caractères")
        print(f"Sources : {sources}")
        if isinstance(score_rrf, (int, float)):
            print(f"Score RRF : {score_rrf:.6f}")

        if not texte.strip():
            print("ATTENTION : texte vide !")
        else:
            extractions_valides += 1
            apercu = " ".join(texte.split())[:160]
            print(f"Aperçu : {apercu}...")
            print("Extraction réussie.")

    print("\n===== BILAN =====")
    print(f"Documents valides : {extractions_valides}/{len(docs)}")


if __name__ == "__main__":
    main()