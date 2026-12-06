
from pathlib import Path


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

VECTOR_STORE_PATH = ROOT_DIR / "vector_store" / "cgi_2026"

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


# ============================================================
# 2. RECHERCHE EXACTE PAR NUMERO D'ARTICLE
# ============================================================

def rechercher_article_exact(vector_store, numero_article):

    print("\n" + "=" * 65)
    print(f"RECHERCHE EXACTE : ARTICLE {numero_article}")
    print("=" * 65)

    numero_recherche = str(numero_article).strip().lower()

    # Parcourir les documents enregistrés dans FAISS
    documents = vector_store.docstore._dict.values()

    document_trouve = None

    for document in documents:

        numero_stocke = str(
            document.metadata.get("article_number", "")
        ).strip().lower()

        if numero_stocke == numero_recherche:

            document_trouve = document
            break

    # Vérifier si l'article existe
    if document_trouve is None:

        print(f"Article {numero_article} introuvable.")
        return

    # Afficher les informations de l'article
    print("\nArticle :", document_trouve.metadata["article_number"])

    print("Livre :", document_trouve.metadata["book"])

    print("Titre :", document_trouve.metadata["article_title"])

    print("\nContenu de l'article :")

    print(document_trouve.page_content[:1500])

    print("\n" + "=" * 65)


# ============================================================
# 3. TEST DE RECHERCHE SEMANTIQUE
# ============================================================

def diagnostic_recherche():

    print("=== TEST DE RECHERCHE MOROCCOTAXAI ===")

    import os
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS

    # Chargement du modèle
    print("\n1. Chargement du modèle...")

    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    # Chargement de la base FAISS
    print("\n2. Chargement de la base FAISS...")

    if not VECTOR_STORE_PATH.exists():

        raise FileNotFoundError(
            f"Base FAISS introuvable : {VECTOR_STORE_PATH}"
        )

    vector_store = FAISS.load_local(
        str(VECTOR_STORE_PATH),
        embeddings,
        allow_dangerous_deserialization=True
    )

    print("\nBase FAISS chargée avec succès.")

    # ========================================================
    # 4. TEST DE RECHERCHE EXACTE
    # ========================================================

    rechercher_article_exact(vector_store, "213")

    # ========================================================
    # 5. QUESTIONS DE RECHERCHE SEMANTIQUE
    # ========================================================

    questions = [
        "Article 213",
        "Pouvoir d'appréciation de l'administration",
        "Dans quels cas l'administration fiscale peut-elle apprécier les éléments déclarés par le contribuable ?",
        "Comment l'administration fiscale évalue-t-elle les éléments déclarés par une entreprise ?",
        "Quelles sont les dispositions du CGI concernant le pouvoir d'appréciation ?"
    ]

    # ========================================================
    # 6. EXECUTION DES RECHERCHES
    # ========================================================

    for question in questions:

        print("\n" + "=" * 65)

        print("QUESTION :", question)

        print("=" * 65)

        resultats = vector_store.similarity_search_with_score(
            question,
            k=3
        )

        for document, score in resultats:

            print("\nArticle :", document.metadata["article_number"])

            print("Livre :", document.metadata["book"])

            print("Titre :", document.metadata["article_title"])

            print("Score de distance :", round(float(score), 4))

            print("Extrait :", document.page_content[:500])

            print("-" * 65)


# ============================================================
# 7. POINT DE DEMARRAGE
# ============================================================

if __name__ == "__main__":

    diagnostic_recherche()
