import json
import logging
import os
import re
import sys
import unicodedata
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

from src.retrieval.article_reference import (
    extraire_references_articles,
    normaliser_reference_article,
)
from src.retrieval.concept_mapping import trouver_articles_conceptuels
from src.retrieval.faiss_store import charger_index_faiss_sans_pickle


# ============================================================
# 1. CONFIGURATION
# ============================================================

CHUNKS_PATH = ROOT_DIR / "data" / "processed" / "cgi_chunks.jsonl"

RRF_K = 60
TOP_K = 8
FAISS_K = 25
BM25_K = 25
VECTOR_STORE_PATH = ROOT_DIR / "vector_store" / "cgi_2026"
EMBEDDING_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)
LOGGER = logging.getLogger(__name__)

# Mots grammaticaux français ignorés pour BM25 (sans filtrer par longueur
# afin de préserver les sigles fiscaux comme IS, IR, TVA et les numéros)
STOPWORDS_FR = {
    "a", "au", "aux", "avec", "c", "ce", "ces", "cet", "cette", "ci",
    "d", "dans", "de", "des", "du", "elle", "elles", "en", "est", "et",
    "eu", "eue", "eues", "eus", "fait", "faite", "faites", "faits",
    "il", "ils", "j", "je", "l", "la", "le", "les", "leur", "leurs",
    "lui", "m", "ma", "mais", "me", "meme", "memes", "mes", "moi", "mon",
    "n", "ne", "nos", "notre", "nous", "on", "ont", "ou", "par", "pas",
    "pour", "qu", "que", "quel", "quelle", "quelles", "quels", "qui",
    "s", "sa", "sans", "se", "sera", "seront", "ses", "si", "soi",
    "soit", "son", "sont", "sous", "sur", "t", "ta", "te", "tes", "toi",
    "ton", "tous", "tout", "toute", "toutes", "tu", "un", "une", "unes",
    "uns", "vos", "votre", "vous", "y",
}


# ============================================================
# 2. NORMALISATION
# ============================================================


def normaliser_texte(texte):
    texte = str(texte or "").lower()
    texte = texte.replace("â€™", "'")
    texte = unicodedata.normalize("NFKD", texte)

    texte = "".join(
        c for c in texte
        if not unicodedata.combining(c)
    )

    tokens = re.findall(r"\b[\w]+\b", texte)
    return [token for token in tokens if token not in STOPWORDS_FR]


def normaliser_numero(numero):
    return normaliser_reference_article(numero)


def extraire_numeros_articles(question):
    return extraire_references_articles(question)


# ============================================================
# 3. CHARGEMENT DES ARTICLES
# ============================================================


def charger_articles(verbeux=True):
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"Fichier introuvable : {CHUNKS_PATH}")

    articles = []
    identifiants_chunks = set()
    champs_requis = {
        "chunk_id",
        "article_number",
        "article_title",
        "book",
        "text",
    }

    with CHUNKS_PATH.open("r", encoding="utf-8-sig") as fichier:
        for numero_ligne, ligne in enumerate(fichier, start=1):
            if not ligne.strip():
                continue

            try:
                article = json.loads(ligne)
            except json.JSONDecodeError as erreur:
                raise ValueError(
                    f"JSON invalide à la ligne {numero_ligne}: {erreur}"
                ) from erreur

            if not isinstance(article, dict):
                raise ValueError(
                    f"Enregistrement JSON invalide à la ligne {numero_ligne} : "
                    "un objet JSON est attendu."
                )

            champs_absents = champs_requis.difference(article.keys())
            if champs_absents:
                raise ValueError(
                    f"Champs absents à la ligne {numero_ligne}: "
                    f"{', '.join(sorted(champs_absents))}"
                )

            identifiant = str(article.get("chunk_id") or "").strip()
            numero_article = str(article.get("article_number") or "").strip()
            texte = article.get("text")

            if not identifiant or not numero_article:
                raise ValueError(
                    f"chunk_id ou article_number vide à la ligne {numero_ligne}."
                )
            if identifiant in identifiants_chunks:
                raise ValueError(
                    f"chunk_id dupliqué à la ligne {numero_ligne}: {identifiant}."
                )
            if not isinstance(texte, str) or not texte.strip():
                raise ValueError(
                    f"Texte absent ou invalide à la ligne {numero_ligne}."
                )

            identifiants_chunks.add(identifiant)
            article["chunk_id"] = identifiant
            article["text"] = texte
            article["article_number"] = numero_article

            articles.append(article)

    if not articles:
        raise ValueError("Aucun article trouvé dans le fichier JSONL.")

    if verbeux:
        print(f"{len(articles)} chunks chargés.")

    return articles


def articles_vers_documents(articles):
    """Convertit les dictionnaires d'articles en objets Document LangChain."""
    documents = []
    for article in articles:
        metadata = {
            cle: valeur
            for cle, valeur in article.items()
            if cle != "text"
        }
        documents.append(
            Document(
                page_content=article.get("text", ""),
                metadata=metadata,
            )
        )
    return documents


# ============================================================
# 4. CONSTRUCTION DE L'INDEX BM25
# ============================================================


def construire_bm25(articles, verbeux=True):
    if not articles:
        raise ValueError("Impossible de construire BM25 : aucun article.")

    corpus = []

    for article in articles:
        texte_indexe = " ".join(
            [
                str(article.get("article_number", "")),
                str(article.get("article_title", "")),
                str(article.get("book", "")),
                str(article.get("text", "")),
            ]
        )

        tokens = normaliser_texte(texte_indexe)
        if not tokens:
            tokens = ["document"]

        corpus.append(tokens)

    if verbeux:
        print(f"Index BM25 construit sur {len(corpus)} chunks.")

    return BM25Okapi(corpus)


# ============================================================
# 5. RECHERCHE BM25
# ============================================================


def rechercher_bm25(question, articles, bm25, k=BM25_K):
    if bm25 is None or not articles or k <= 0:
        return []

    tokens_question = normaliser_texte(question)
    if not tokens_question:
        return []

    scores = bm25.get_scores(tokens_question)

    indices = sorted(
        range(len(scores)),
        key=lambda i: float(scores[i]),
        reverse=True,
    )

    resultats = []

    for indice in indices:
        score = float(scores[indice])
        if score <= 0:
            continue

        article = articles[indice]
        resultats.append(
            {
                "article": article,
                "score": score,
                "rang": len(resultats) + 1,
            }
        )

        if len(resultats) >= k:
            break

    return resultats


# ============================================================
# 6. RECHERCHE VECTORIELLE FAISS
# ============================================================


def rechercher_faiss(question, vector_store, k=FAISS_K):
    if vector_store is None or k <= 0:
        return []

    try:
        resultats = vector_store.similarity_search_with_score(question, k=k)
    except Exception as erreur:
        LOGGER.exception("Échec de la recherche vectorielle FAISS.")
        raise RuntimeError(
            "La recherche vectorielle FAISS a échoué."
        ) from erreur

    documents = []

    for rang, element in enumerate(resultats, start=1):
        document, distance = element
        metadata = dict(document.metadata or {})

        article = {
            "chunk_id": metadata.get("chunk_id", ""),
            "article_number": str(metadata.get("article_number", "")),
            "article_title": metadata.get("article_title", ""),
            "book": metadata.get("book", ""),
            "source_file": metadata.get("source_file", ""),
            "edition_year": metadata.get("edition_year", ""),
            "document_type": metadata.get("document_type", ""),
            "source_line_start": metadata.get("source_line_start", ""),
            "source_line_end": metadata.get("source_line_end", ""),
            "text": document.page_content,
        }

        documents.append(
            {
                "article": article,
                "distance": float(distance),
                "rang": rang,
            }
        )

    return documents


# ============================================================
# 7. FUSION HYBRIDE : RECIPROCAL RANK FUSION
# ============================================================


def rechercher_hybride(
    question,
    articles,
    bm25,
    vector_store,
    top_k=TOP_K,
    verbeux=True,
):
    if not question or not question.strip():
        return []

    if not articles:
        return []

    # --------------------------------------------------------
    # A. RECHERCHE BM25
    # --------------------------------------------------------

    resultats_bm25 = rechercher_bm25(question, articles, bm25, BM25_K)

    # --------------------------------------------------------
    # B. RECHERCHE FAISS
    # --------------------------------------------------------

    resultats_faiss = rechercher_faiss(question, vector_store, FAISS_K)

    fusion = {}

    def obtenir_cle(article):
        chunk_id = str(article.get("chunk_id", "")).strip()
        if chunk_id:
            return chunk_id

        return (
            normaliser_numero(article.get("article_number", "")),
            str(article.get("article_title", "")).strip(),
        )

    def creer_element_fusion(article):
        return {
            "article": article,
            "rrf_score": 0.0,
            "sources": [],
            "retrieval_details": {},
            "concept_matches": [],
            "concept_added": False,
            "concept_required": False,
            "related_matches": [],
            "related_candidate": False,
            "related_added": False,
            "normal_rrf_rank": None,
        }

    # --------------------------------------------------------
    # C. FUSION DES RÉSULTATS BM25
    # --------------------------------------------------------

    for resultat in resultats_bm25:
        article = resultat["article"]
        cle = obtenir_cle(article)

        if cle not in fusion:
            fusion[cle] = creer_element_fusion(article)

        fusion[cle]["rrf_score"] += 1.0 / (RRF_K + resultat["rang"])
        if "BM25" not in fusion[cle]["sources"]:
            fusion[cle]["sources"].append("BM25")
        fusion[cle]["retrieval_details"]["BM25"] = {
            "rank": resultat["rang"],
            "score": resultat["score"],
        }

    # --------------------------------------------------------
    # D. FUSION DES RÉSULTATS FAISS
    # --------------------------------------------------------

    for resultat in resultats_faiss:
        article = resultat["article"]
        cle = obtenir_cle(article)

        if cle not in fusion:
            fusion[cle] = creer_element_fusion(article)

        fusion[cle]["rrf_score"] += 1.0 / (RRF_K + resultat["rang"])
        if "FAISS" not in fusion[cle]["sources"]:
            fusion[cle]["sources"].append("FAISS")
        fusion[cle]["retrieval_details"]["FAISS"] = {
            "rank": resultat["rang"],
            "distance": resultat["distance"],
        }

    classement_rrf_normal = sorted(
        fusion.values(),
        key=lambda element: element["rrf_score"],
        reverse=True,
    )
    for rang, element in enumerate(classement_rrf_normal, start=1):
        element["normal_rrf_rank"] = rang

    # Indexation par numéro normalisé pour un accès O(1)
    articles_par_numero = {}
    for article in articles:
        num_norm = normaliser_numero(article.get("article_number", ""))
        if num_norm:
            articles_par_numero.setdefault(num_norm, []).append(article)

    # --------------------------------------------------------
    # E. RENFORCEMENT DES ARTICLES EXPLICITEMENT DEMANDÉS
    # --------------------------------------------------------

    numeros_demandes_bruts = extraire_numeros_articles(question)
    numeros_demandes = []
    for num in numeros_demandes_bruts:
        num_norm = normaliser_numero(num)
        if num_norm and num_norm not in numeros_demandes:
            numeros_demandes.append(num_norm)

    if numeros_demandes:
        if verbeux:
            print("\nArticles explicitement demandés :", numeros_demandes)

        for numero_demande in numeros_demandes:
            for article in articles_par_numero.get(numero_demande, []):
                cle = obtenir_cle(article)

                if cle not in fusion:
                    fusion[cle] = creer_element_fusion(article)

                if "NUMERO_ARTICLE" not in fusion[cle]["sources"]:
                    fusion[cle]["sources"].append("NUMERO_ARTICLE")
                    fusion[cle]["rrf_score"] += 0.05

    # --------------------------------------------------------
    # F. AJOUT DES ARTICLES IDENTIFIÉS PAR CONCEPT
    # --------------------------------------------------------

    correspondances = trouver_articles_conceptuels(question)

    for numero, concepts in correspondances.article_concepts.items():
        numero_normalise = normaliser_numero(numero)
        articles_correspondants = articles_par_numero.get(numero_normalise, [])
        if not articles_correspondants:
            LOGGER.warning(
                "Le concept %s référence l'article %s, absent du corpus CGI chargé.",
                ", ".join(concepts),
                numero,
            )
            continue

        for article in articles_correspondants:
            cle = obtenir_cle(article)
            element = fusion.get(cle)

            if element is None:
                element = creer_element_fusion(article)
                fusion[cle] = element
                element["concept_added"] = True

            element["concept_required"] = True
            for concept in concepts:
                if concept not in element["concept_matches"]:
                    element["concept_matches"].append(concept)
            if "CONCEPT_MAPPING" not in element["sources"]:
                element["sources"].append("CONCEPT_MAPPING")

    for numero, concepts in correspondances.related_article_concepts.items():
        numero_normalise = normaliser_numero(numero)
        articles_correspondants = articles_par_numero.get(numero_normalise, [])
        if not articles_correspondants:
            continue

        for article in articles_correspondants:
            cle = obtenir_cle(article)
            element = fusion.get(cle)

            if element is None:
                element = creer_element_fusion(article)
                fusion[cle] = element
                element["related_added"] = True

            element["related_candidate"] = True
            for concept in concepts:
                if concept not in element["related_matches"]:
                    element["related_matches"].append(concept)
            if "CONCEPT_RELATED" not in element["sources"]:
                element["sources"].append("CONCEPT_RELATED")

    # --------------------------------------------------------
    # G. CLASSEMENT FINAL
    # --------------------------------------------------------

    classement = sorted(
        fusion.values(),
        key=lambda element: element["rrf_score"],
        reverse=True,
    )

    elements_selectionnes = []
    cles_selectionnees = set()

    # 1. Les articles explicitement demandés ne sont jamais écartés par TOP_K
    for numero_demande in numeros_demandes:
        for element in classement:
            article = element["article"]
            cle = obtenir_cle(article)
            numero_article = normaliser_numero(article.get("article_number", ""))

            if numero_article != numero_demande:
                continue

            if cle not in cles_selectionnees:
                elements_selectionnes.append(element)
                cles_selectionnees.add(cle)

    # 2. Les articles requis par mapping conceptuel
    for numero_conceptuel in correspondances.required_articles:
        numero_conceptuel_norm = normaliser_numero(numero_conceptuel)
        for element in classement:
            article = element["article"]
            cle = obtenir_cle(article)
            numero_article = normaliser_numero(article.get("article_number", ""))

            if numero_article != numero_conceptuel_norm:
                continue

            if cle not in cles_selectionnees:
                elements_selectionnes.append(element)
                cles_selectionnees.add(cle)

    # 3. Compléter jusqu'à top_k selon le score RRF global
    for element in classement:
        if len(elements_selectionnes) >= top_k:
            break

        cle = obtenir_cle(element["article"])
        if cle not in cles_selectionnees:
            elements_selectionnes.append(element)
            cles_selectionnees.add(cle)

    # 4. Ajouter les articles connexes identifiés par concept
    for element in classement:
        if not element["related_candidate"]:
            continue

        cle = obtenir_cle(element["article"])
        if cle not in cles_selectionnees:
            elements_selectionnes.append(element)
            cles_selectionnees.add(cle)

    documents = []

    for element in elements_selectionnes:
        article = element["article"]

        metadata = {
            cle: valeur
            for cle, valeur in article.items()
            if cle != "text"
        }

        metadata["sources"] = sorted(set(element["sources"]))
        metadata["rrf_score"] = element["rrf_score"]
        metadata["normal_rrf_rank"] = element["normal_rrf_rank"]
        metadata["bm25_rank"] = element["retrieval_details"].get(
            "BM25", {}
        ).get("rank")
        metadata["bm25_score"] = element["retrieval_details"].get(
            "BM25", {}
        ).get("score")
        metadata["faiss_rank"] = element["retrieval_details"].get(
            "FAISS", {}
        ).get("rank")
        metadata["faiss_distance"] = element["retrieval_details"].get(
            "FAISS", {}
        ).get("distance")
        metadata["normal_sources"] = sorted(
            source for source in element["sources"]
            if source in {"BM25", "FAISS"}
        )
        metadata["concept_matches"] = sorted(element["concept_matches"])
        metadata["concept_required"] = element["concept_required"]
        metadata["concept_added"] = element["concept_added"]
        metadata["related_matches"] = sorted(element["related_matches"])
        metadata["related_candidate"] = element["related_candidate"]
        metadata["related_added"] = element["related_added"]

        documents.append(
            {
                "document": {
                    "text": article.get("text", ""),
                    "metadata": metadata,
                },
                "rrf_score": element["rrf_score"],
            }
        )

    # --------------------------------------------------------
    # H. AFFICHAGE DES RÉSULTATS
    # --------------------------------------------------------

    if verbeux:
        print("\n=== RECHERCHE HYBRIDE ===")
        print("Résultats BM25 :", len(resultats_bm25))
        print("Résultats FAISS :", len(resultats_faiss))
        print("Documents fusionnés :", len(fusion))

        for document in documents:
            contenu = document["document"]
            metadata = contenu["metadata"]

            print(
                f"Article {metadata.get('article_number')} | "
                f"RRF : {document['rrf_score']:.6f} | "
                f"Sources : {metadata.get('sources')} | "
                f"Concepts : {metadata.get('concept_matches')}"
            )

    return documents


# ============================================================
# 8. CHARGEMENT COMPLET DU SYSTÈME RAG
# ============================================================


def charger_embeddings():
    """Charge le modèle d'embeddings localement avec repli en ligne."""
    try:
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu", "local_files_only": True},
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception:
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )


def charger_systeme(verbeux=True):
    if verbeux:
        print("\n=== CHARGEMENT DU SYSTEME MOROCCOTAXAI ===")

    articles = charger_articles(verbeux=verbeux)

    if not articles:
        raise ValueError("Aucun article n'a été chargé.")

    bm25 = construire_bm25(articles, verbeux=verbeux)

    if bm25 is None:
        raise ValueError("Impossible de construire l'index BM25.")

    index_path = VECTOR_STORE_PATH / "index.faiss"
    if not index_path.is_file():
        raise FileNotFoundError(f"Index FAISS introuvable : {index_path}")

    embeddings = charger_embeddings()
    documents = articles_vers_documents(articles)

    vector_store = charger_index_faiss_sans_pickle(
        VECTOR_STORE_PATH,
        documents,
        embeddings,
    )

    if verbeux:
        print("Système chargé avec succès.")

    return articles, bm25, vector_store