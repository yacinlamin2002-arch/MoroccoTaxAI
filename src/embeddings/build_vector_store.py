import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import faiss
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.retrieval.faiss_store import charger_index_faiss_sans_pickle

# --------------------------------------------------
# 1. CHEMINS
# --------------------------------------------------

INPUT_PATH = ROOT_DIR / "data" / "processed" / "cgi_chunks.jsonl"
VECTOR_STORE_PATH = ROOT_DIR / "vector_store" / "cgi_2026"

# --------------------------------------------------
# 2. MODÈLE MULTILINGUE
# --------------------------------------------------

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def creer_modele_embeddings():
    """Initialise le modèle d'embeddings multilingue."""
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def charger_documents():
    """Charge et valide les chunks d'articles depuis le fichier JSONL."""
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Fichier introuvable : {INPUT_PATH}")

    documents = []
    identifiants_chunks = set()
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

    with INPUT_PATH.open("r", encoding="utf-8-sig") as fichier:
        for numero_ligne, ligne in enumerate(fichier, start=1):
            if not ligne.strip():
                continue

            try:
                article = json.loads(ligne)
            except json.JSONDecodeError as erreur:
                raise ValueError(
                    f"JSON invalide à la ligne {numero_ligne} : {erreur}"
                ) from erreur

            if not isinstance(article, dict):
                raise ValueError(
                    f"Enregistrement JSON invalide à la ligne {numero_ligne} : "
                    "un objet JSON est attendu."
                )

            champs_absents = champs_requis.difference(article)
            if champs_absents:
                raise ValueError(
                    f"JSONL invalide à la ligne {numero_ligne} : "
                    f"champs absents : {', '.join(sorted(champs_absents))}"
                )

            chunk_id = str(article.get("chunk_id") or "").strip()
            texte = article.get("text")

            if not chunk_id:
                raise ValueError(f"chunk_id vide à la ligne {numero_ligne}.")
            if chunk_id in identifiants_chunks:
                raise ValueError(
                    f"chunk_id dupliqué à la ligne {numero_ligne} : {chunk_id}."
                )
            if not isinstance(texte, str) or not texte.strip():
                raise ValueError(
                    f"Texte absent ou invalide à la ligne {numero_ligne}."
                )

            identifiants_chunks.add(chunk_id)
            document = Document(
                page_content=texte,
                metadata={
                    "chunk_id": chunk_id,
                    "book": article["book"],
                    "article_number": article["article_number"],
                    "article_title": article["article_title"],
                    "source_file": article["source_file"],
                    "edition_year": article["edition_year"],
                    "document_type": article["document_type"],
                    "source_line_start": article["source_line_start"],
                    "source_line_end": article["source_line_end"],
                },
            )
            documents.append(document)

    return documents


def construire_base_vectorielle(verifier_apres_creation=True):
    """Construit et sauvegarde l'index FAISS à partir des chunks du CGI."""
    print("=== MOROCCOTAXAI : CRÉATION DE LA BASE FAISS ===")

    print("\n1. Chargement des articles...")
    documents = charger_documents()
    print(f"Documents chargés : {len(documents)}")

    if not documents:
        raise ValueError("Aucun document à vectoriser.")

    print("\n2. Chargement du modèle multilingue...")
    print("Premier téléchargement possible : plusieurs minutes.")
    embeddings = creer_modele_embeddings()

    print("\n3. Création des vecteurs et de l'index FAISS...")
    vector_store = FAISS.from_documents(
        documents=documents,
        embedding=embeddings,
    )

    print("\n4. Sauvegarde de la base vectorielle...")
    VECTOR_STORE_PATH.mkdir(parents=True, exist_ok=True)

    index_path = VECTOR_STORE_PATH / "index.faiss"
    index_temp_path = VECTOR_STORE_PATH / "index.faiss.tmp"

    try:
        faiss.write_index(vector_store.index, str(index_temp_path))
        index_temp_path.replace(index_path)
    finally:
        if index_temp_path.exists():
            index_temp_path.unlink()

    if verifier_apres_creation:
        print("\n5. Vérification de cohérence de l'index...")
        rapport = verifier_base_vectorielle(
            embeddings=embeddings,
            documents=documents,
        )
        if not rapport["coherent"]:
            raise RuntimeError(
                f"Incohérence détectée après création : {rapport}"
            )
        print(
            f"Vérification OK : {rapport['nombre_faiss']} vecteurs indexés "
            f"(édition {', '.join(sorted(rapport['edition']))})."
        )

    print("\n=== CRÉATION TERMINÉE ===")
    print("Nombre de documents :", len(documents))
    print("Modèle :", MODEL_NAME)
    print("Base FAISS :", VECTOR_STORE_PATH)


def verifier_base_vectorielle(embeddings=None, documents=None):
    """Vérifie la cohérence entre JSONL et FAISS sans reconstruire l'index."""
    if documents is None:
        documents = charger_documents()

    index_path = VECTOR_STORE_PATH / "index.faiss"
    if not index_path.is_file():
        raise FileNotFoundError(f"Index FAISS introuvable : {index_path}")

    if embeddings is None:
        embeddings = creer_modele_embeddings()

    vector_store = charger_index_faiss_sans_pickle(
        VECTOR_STORE_PATH,
        documents,
        embeddings,
    )

    nombre_docstore = len(vector_store.docstore._dict)
    nombre_vecteurs = vector_store.index.ntotal

    return {
        "nombre_jsonl": len(documents),
        "nombre_faiss": nombre_vecteurs,
        "nombre_docstore": nombre_docstore,
        "coherent": (
            len(documents) == nombre_vecteurs == nombre_docstore
        ),
        "edition": {
            str(document.metadata.get("edition_year"))
            for document in vector_store.docstore._dict.values()
        },
    }


if __name__ == "__main__":
    construire_base_vectorielle()