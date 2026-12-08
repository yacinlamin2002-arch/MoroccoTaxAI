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

from src.generation.answer_generator import construire_contexte
from src.retrieval.hybrid_search import charger_systeme, rechercher_hybride


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    question = (
        "Comment se déroule une vérification de comptabilité "
        "au Maroc selon le CGI 2026 ?"
    )

    print("\n1. Chargement du système...")
    articles, bm25, vector_store = charger_systeme()

    print("\n2. Recherche hybride...")
    documents = rechercher_hybride(
        question,
        articles,
        bm25,
        vector_store,
    )
    print(f"\nDocuments récupérés : {len(documents)}")

    if not documents:
        raise RuntimeError(
            "Aucun document récupéré par rechercher_hybride() : "
            "impossible de construire le contexte."
        )

    print("\n3. Construction du contexte juridique...")
    contexte = construire_contexte(documents, question)

    if not isinstance(contexte, str) or not contexte.strip():
        raise RuntimeError(
            "Le contexte est vide ou invalide ; vérifier construire_contexte()."
        )

    print("\n4. Résultats du test...")
    print(f"Longueur du contexte : {len(contexte)} caractères")

    print("\n===== APERÇU DU CONTEXTE =====\n")
    print(contexte[:5000])
    if len(contexte) > 5000:
        print(f"\n... [Aperçu tronqué : {len(contexte) - 5000} caractères restants]")

    print("\n\n===== TEST RÉUSSI =====")
    print("Le contexte juridique a été construit.")
    print("\n===== FIN DU TEST =====")


if __name__ == "__main__":
    main()