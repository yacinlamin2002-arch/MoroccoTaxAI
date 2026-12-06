
import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# --------------------------------------------------
# 1. CHEMINS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT_DIR / "data" / "processed" / "cgi_chunks.jsonl"
VECTOR_STORE_PATH = ROOT_DIR / "vector_store" / "cgi_2026"

# --------------------------------------------------
# 2. MODELE MULTILINGUE
# --------------------------------------------------

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def charger_documents():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {INPUT_PATH}"
        )

    documents = []
    champs_requis = {
        "text",
        "chunk_id",
        "book",
        "article_number",
        "article_title",
        "source_file",
        "edition_year",
        "document_type",
        "source_line_start",
        "source_line_end",
    }

    with INPUT_PATH.open("r", encoding="utf-8") as fichier:

        for numero_ligne, ligne in enumerate(fichier, start=1):

            if not ligne.strip():
                continue

            article = json.loads(ligne)
            champs_absents = champs_requis.difference(article)

            if champs_absents:
                raise ValueError(
                    f"JSONL invalide à la ligne {numero_ligne}: "
                    f"champs absents: {', '.join(sorted(champs_absents))}"
                )

            if not str(article["text"] or "").strip():
                continue

            document = Document(
                page_content=article["text"],
                metadata={
                    "chunk_id": article["chunk_id"],
                    "book": article["book"],
                    "article_number": article["article_number"],
                    "article_title": article["article_title"],
                    "source_file": article["source_file"],
                    "edition_year": article["edition_year"],
                    "document_type": article["document_type"],
                    "source_line_start": article["source_line_start"],
                    "source_line_end": article["source_line_end"]
                }
            )

            documents.append(document)

    return documents


def construire_base_vectorielle():

    print("=== MOROCCOTAXAI : CREATION DE LA BASE FAISS ===")

    print("\n1. Chargement des articles...")

    documents = charger_documents()

    print(f"Documents chargés : {len(documents)}")

    if not documents:
        raise ValueError("Aucun document à vectoriser.")

    print("\n2. Chargement du modèle multilingue...")
    print("Premier téléchargement possible : plusieurs minutes.")

    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    print("\n3. Création des vecteurs et de l'index FAISS...")
    
    vector_store = FAISS.from_documents(
        documents=documents,
        embedding=embeddings
    )

    print("\n4. Sauvegarde de la base vectorielle...")

    VECTOR_STORE_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    vector_store.save_local(str(VECTOR_STORE_PATH))

    print("\n=== CREATION TERMINEE ===")
    print("Nombre de documents :", len(documents))
    print("Modèle :", MODEL_NAME)
    print("Base FAISS :", VECTOR_STORE_PATH)


def verifier_base_vectorielle():
    """Vérifie la cohérence entre JSONL et FAISS sans reconstruire l'index."""

    documents = charger_documents()

    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    if not VECTOR_STORE_PATH.exists():
        raise FileNotFoundError(
            f"Base FAISS introuvable : {VECTOR_STORE_PATH}"
        )

    vector_store = FAISS.load_local(
        str(VECTOR_STORE_PATH),
        embeddings,
        allow_dangerous_deserialization=True
    )

    nombre_faiss = len(vector_store.docstore._dict)

    return {
        "nombre_jsonl": len(documents),
        "nombre_faiss": nombre_faiss,
        "coherent": len(documents) == nombre_faiss,
        "edition": {
            str(document.metadata.get("edition_year"))
            for document in vector_store.docstore._dict.values()
        },
    }


if __name__ == "__main__":
    construire_base_vectorielle()
