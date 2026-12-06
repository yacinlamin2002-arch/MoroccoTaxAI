
import os
import sys


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from src.retrieval.hybrid_search import charger_systeme, rechercher_hybride
    from src.generation.answer_generator import extraire_donnees

    print("Chargement du système...")
    articles, bm25, vector_store = charger_systeme()

    print("Recherche des articles...")
    docs = rechercher_hybride(
        "Comment se déroule une vérification de comptabilité au Maroc selon le CGI 2026 ?",
        articles,
        bm25,
        vector_store
    )

    print("\n===== VERIFICATION EXTRACTION =====")

    for i, doc in enumerate(docs, 1):
        texte, meta = extraire_donnees(doc)

        numero = meta.get("article_number", "NON IDENTIFIE")
        sources = meta.get("sources", [])

        print(f"\nDocument {i}")
        print(f"Article : {numero}")
        print(f"Longueur du texte : {len(texte)} caractères")
        print(f"Sources : {sources}")

        if len(texte) == 0:
            print("ATTENTION : texte vide !")
        else:
            print("Extraction réussie.")


if __name__ == "__main__":
    main()
