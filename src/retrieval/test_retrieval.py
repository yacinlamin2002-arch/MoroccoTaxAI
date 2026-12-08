import os
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Activer le mode hors-ligne avant l'import de transformers / HuggingFace
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from langchain_huggingface import HuggingFaceEmbeddings

from src.embeddings.build_vector_store import (
    MODEL_NAME,
    VECTOR_STORE_PATH,
    charger_documents,
)
from src.retrieval.faiss_store import charger_index_faiss_sans_pickle


# ============================================================
# 1. UTILITAIRES DE NORMALISATION ET CHARGEMENT
# ============================================================


def normaliser_requete_article(numero_article):
    """
    Normalise une référence d'article saisie par un utilisateur.
    Exemples :
        "Article 213" -> "213"
        "art. 1er"    -> "1"
        "191  BIS"    -> "191 bis"
    """
    texte = str(numero_article or "").strip().lower()
    texte = re.sub(r"^(?:article|art\.?)\s+", "", texte)
    texte = re.sub(r"\s+", " ", texte).strip()

    if texte in {"premier", "1er", "1 er"}:
        return "1"

    return texte


def charger_embeddings_locaux():
    """Charge le modèle d'embeddings depuis le cache local avec repli en ligne."""
    try:
        return HuggingFaceEmbeddings(
            model_name=MODEL_NAME,
            model_kwargs={"device": "cpu", "local_files_only": True},
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception:
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
        return HuggingFaceEmbeddings(
            model_name=MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )


# ============================================================
# 2. RECHERCHE EXACTE PAR NUMÉRO D'ARTICLE
# ============================================================


def rechercher_article_exact(vector_store, numero_article, afficher=True):
    """Recherche un article par son numéro exact dans le docstore FAISS."""
    numero_recherche = normaliser_requete_article(numero_article)
    documents = vector_store.docstore._dict.values()

    document_trouve = None
    for document in documents:
        numero_stocke = normaliser_requete_article(
            document.metadata.get("article_number", "")
        )
        if numero_stocke == numero_recherche:
            document_trouve = document
            break

    if not afficher:
        return document_trouve

    print("\n" + "=" * 65)
    print(f"RECHERCHE EXACTE : ARTICLE {numero_article}")
    print("=" * 65)

    if document_trouve is None:
        print(f"Article {numero_article} introuvable.")
        return None

    print("\nArticle :", document_trouve.metadata.get("article_number", "Inconnu"))
    print("Livre :", document_trouve.metadata.get("book", "Inconnu"))
    print("Titre :", document_trouve.metadata.get("article_title", "Inconnu"))
    print("\nContenu de l'article :")
    print(document_trouve.page_content[:1500])
    print("\n" + "=" * 65)

    return document_trouve


# ============================================================
# 3. TEST DE RECHERCHE SÉMANTIQUE
# ============================================================


def diagnostic_recherche():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    print("=== TEST DE RECHERCHE MOROCCOTAXAI ===")

    # 1. Chargement du modèle
    print("\n1. Chargement du modèle...")
    embeddings = charger_embeddings_locaux()

    # 2. Chargement de la base FAISS
    print("\n2. Chargement de la base FAISS...")
    index_path = VECTOR_STORE_PATH / "index.faiss"
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Fichier d'index FAISS introuvable : {index_path}. "
            "Exécutez d'abord build_vector_store.py."
        )

    documents = charger_documents()
    vector_store = charger_index_faiss_sans_pickle(
        VECTOR_STORE_PATH,
        documents,
        embeddings,
    )
    print(f"Base FAISS chargée avec succès ({vector_store.index.ntotal} vecteurs).")

    # 3. Test de recherche exacte
    rechercher_article_exact(vector_store, "213")

    # 4. Questions de recherche sémantique
    questions = [
        "Article 213",
        "Pouvoir d'appréciation de l'administration",
        "Dans quels cas l'administration fiscale peut-elle apprécier les éléments déclarés par le contribuable ?",
        "Comment l'administration fiscale évalue-t-elle les éléments déclarés par une entreprise ?",
        "Quelles sont les dispositions du CGI concernant le pouvoir d'appréciation ?",
    ]

    # 5. Exécution des recherches
    for question in questions:
        print("\n" + "=" * 65)
        print("QUESTION :", question)
        print("=" * 65)

        resultats = vector_store.similarity_search_with_score(question, k=3)

        for document, score in resultats:
            distance_l2 = float(score)
            similarite_cosinus = max(0.0, 1.0 - distance_l2 / 2.0)

            print("\nArticle :", document.metadata.get("article_number", "Inconnu"))
            print("Livre :", document.metadata.get("book", "Inconnu"))
            print("Titre :", document.metadata.get("article_title", "Inconnu"))
            print(
                f"Score -> Distance L2 : {distance_l2:.4f} | "
                f"Similarité cosinus : {similarite_cosinus:.4f}"
            )
            print("Extrait :", document.page_content[:500])
            print("-" * 65)


# ============================================================
# 4. POINT DE DÉMARRAGE
# ============================================================

if __name__ == "__main__":
    diagnostic_recherche()