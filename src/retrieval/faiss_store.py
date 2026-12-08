from pathlib import Path

import faiss
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


def charger_index_faiss_sans_pickle(vector_store_path, documents, embeddings):
    """Charge l'index natif et reconstruit le docstore depuis le JSONL validé."""

    chemin_index = Path(vector_store_path) / "index.faiss"
    if not chemin_index.is_file():
        raise FileNotFoundError(f"Index FAISS introuvable : {chemin_index}")
    if not documents:
        raise ValueError("Aucun document fourni pour reconstruire le docstore.")

    index = faiss.read_index(str(chemin_index))
    if index.ntotal != len(documents):
        raise ValueError(
            "Index FAISS incohérent avec le corpus : "
            f"{index.ntotal} vecteurs pour {len(documents)} documents."
        )

    documents_par_id = {}
    identifiants_par_position = {}

    for position, element in enumerate(documents):
        if isinstance(element, Document):
            document = element
        elif isinstance(element, dict):
            texte = element.get("text")
            if not isinstance(texte, str) or not texte.strip():
                raise ValueError(
                    f"Texte vide ou invalide pour le document {position}."
                )
            metadata = {
                cle: valeur
                for cle, valeur in element.items()
                if cle != "text"
            }
            document = Document(page_content=texte, metadata=metadata)
        else:
            raise TypeError(
                f"Type de document non pris en charge à la position {position}."
            )

        identifiant = str(document.metadata.get("chunk_id") or "").strip()
        if not identifiant:
            raise ValueError(
                f"Identifiant chunk_id absent à la position {position}."
            )
        if identifiant in documents_par_id:
            raise ValueError(f"chunk_id dupliqué : {identifiant}.")

        documents_par_id[identifiant] = document
        identifiants_par_position[position] = identifiant

    return FAISS(
        embedding_function=embeddings,
        index=index,
        docstore=InMemoryDocstore(documents_par_id),
        index_to_docstore_id=identifiants_par_position,
    )
