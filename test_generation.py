
import os
import sys


QUESTION = (
    "Comment se déroule une vérification de comptabilité "
    "au Maroc selon le CGI 2026 ?"
)

GROQ_DIAGNOSTIC_ENV = "MOROCCOTAXAI_ALLOW_GROQ_DIAGNOSTIC"


def main():
    if os.environ.get(GROQ_DIAGNOSTIC_ENV) != "1":
        print(
            "Diagnostic Groq desactive. Definissez "
            f"{GROQ_DIAGNOSTIC_ENV}=1 pour l'activer explicitement."
        )
        return 2

    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"

    from src.retrieval.hybrid_search import charger_systeme, rechercher_hybride
    from src.generation.answer_generator import generer_reponse

    print("\n1. Chargement du système MoroccoTaxAI...")
    articles, bm25, vector_store = charger_systeme()

    print("\n2. Recherche des sources juridiques...")
    documents = rechercher_hybride(QUESTION, articles, bm25, vector_store)
    print(f"Documents récupérés : {len(documents)}")

    print("\n3. Génération de la réponse avec Groq...")
    print("Modèle : openai/gpt-oss-120b")

    try:
        reponse = generer_reponse(QUESTION, documents)
    except Exception as erreur:
        print("\nERREUR DURANT LA GENERATION")
        print(type(erreur).__name__)
        return 1

    print("\n" + "=" * 70)
    print("REPONSE DE MOROCCOTAXAI")
    print("=" * 70)
    print(reponse)
    print("\n" + "=" * 70)
    print("FIN DU TEST")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
