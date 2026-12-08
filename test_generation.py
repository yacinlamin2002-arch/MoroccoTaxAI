import os
import sys
import traceback
from pathlib import Path

# Résolution automatique de la racine du projet (contenant le dossier "src")
# pour éviter ModuleNotFoundError lors d'un lancement direct dans Visual Studio.
CURRENT_FILE = Path(__file__).resolve()
for parent in [CURRENT_FILE.parent, *CURRENT_FILE.parents]:
    if (parent / "src").is_dir():
        if str(parent) not in sys.path:
            sys.path.insert(0, str(parent))
        break

# Évite les requêtes réseau inutiles pour le modèle d'embeddings local
# tout en laissant l'accès réseau libre pour l'API Groq.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


QUESTION = (
    "Comment se déroule une vérification de comptabilité "
    "au Maroc selon le CGI 2026 ?"
)

GROQ_DIAGNOSTIC_ENV = "MOROCCOTAXAI_ALLOW_GROQ_DIAGNOSTIC"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    if os.environ.get(GROQ_DIAGNOSTIC_ENV) != "1":
        print(
            "Diagnostic Groq désactivé. Définissez "
            f"{GROQ_DIAGNOSTIC_ENV}=1 pour l'activer explicitement."
        )
        return 2

    from src.generation.answer_generator import MODEL_NAME, generer_reponse
    from src.retrieval.hybrid_search import charger_systeme, rechercher_hybride

    if not os.environ.get("GROQ_API_KEY", "").strip():
        print(
            "ERREUR : Variable d'environnement GROQ_API_KEY absente ou vide. "
            "Configurez votre clé API Groq avant d'exécuter ce diagnostic."
        )
        return 2

    print("\n1. Chargement du système MoroccoTaxAI...")
    articles, bm25, vector_store = charger_systeme()

    print("\n2. Recherche des sources juridiques...")
    documents = rechercher_hybride(QUESTION, articles, bm25, vector_store)
    print(f"Documents récupérés : {len(documents)}")

    if not documents:
        print("ERREUR : Aucun document récupéré pour alimenter le contexte Groq.")
        return 1

    print("\n3. Génération de la réponse avec Groq...")
    print("Modèle :", MODEL_NAME)
    try:
        reponse = generer_reponse(QUESTION, documents)
    except Exception as erreur:
        print("\nERREUR DURANT LA GÉNÉRATION :")
        print(f"{type(erreur).__name__} : {erreur}")
        traceback.print_exc()
        return 1

    if not isinstance(reponse, str) or not reponse.strip():
        print("\nERREUR : La réponse générée par Groq est vide.")
        return 1

    print("\n" + "=" * 70)
    print("RÉPONSE DE MOROCCOTAXAI")
    print("=" * 70)
    print(reponse)
    print("\n" + "=" * 70)
    print("FIN DU TEST")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())