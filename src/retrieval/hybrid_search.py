
import json
import re
import unicodedata
from pathlib import Path

from rank_bm25 import BM25Okapi
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from src.retrieval.article_reference import (
    extraire_references_articles,
    normaliser_reference_article,
)
from src.retrieval.concept_mapping import trouver_articles_conceptuels


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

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

    return re.findall(r"\b[\w]+\b", texte)


def normaliser_numero(numero):
    return normaliser_reference_article(numero)


def extraire_numeros_articles(question):
    return extraire_references_articles(question)


# ============================================================
# 3. CHARGEMENT DES ARTICLES
# ============================================================

def charger_articles():

    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {CHUNKS_PATH}"
        )

    articles = []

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

            champs_requis = {
                "chunk_id",
                "article_number",
                "article_title",
                "book",
                "text"
            }

            champs_absents = champs_requis.difference(article.keys())

            if champs_absents:
                raise ValueError(
                    f"Champs absents à la ligne {numero_ligne}: "
                    f"{', '.join(sorted(champs_absents))}"
                )

            article["text"] = str(article.get("text") or "")
            article["article_number"] = str(article["article_number"])

            articles.append(article)

    if not articles:
        raise ValueError(
            "Aucun article trouvé dans le fichier JSONL."
        )

    print(f"{len(articles)} chunks chargés.")

    return articles


# ============================================================
# 4. CONSTRUCTION DE L'INDEX BM25
# ============================================================

def construire_bm25(articles):

    if not articles:
        raise ValueError(
            "Impossible de construire BM25 : aucun article."
        )

    corpus = []

    for article in articles:

        texte_indexe = " ".join([
            str(article.get("article_number", "")),
            str(article.get("article_title", "")),
            str(article.get("book", "")),
            str(article.get("text", ""))
        ])

        tokens = normaliser_texte(texte_indexe)

        if not tokens:
            tokens = ["document"]

        corpus.append(tokens)

    print(
        f"Index BM25 construit sur {len(corpus)} chunks."
    )

    return BM25Okapi(corpus)


# ============================================================
# 5. RECHERCHE BM25
# ============================================================

def rechercher_bm25(question, articles, bm25, k=BM25_K):

    tokens_question = normaliser_texte(question)

    if not tokens_question:
        return []

    scores = bm25.get_scores(tokens_question)

    indices = sorted(
        range(len(scores)),
        key=lambda i: float(scores[i]),
        reverse=True
    )

    resultats = []

    for indice in indices:

        score = float(scores[indice])

        if score <= 0:
            continue

        article = articles[indice]

        resultats.append({
            "article": article,
            "score": score,
            "rang": len(resultats) + 1
        })

        if len(resultats) >= k:
            break

    return resultats


# ============================================================
# 6. RECHERCHE VECTORIELLE FAISS
# ============================================================

def rechercher_faiss(question, vector_store, k=FAISS_K):

    if vector_store is None:
        return []

    try:
        resultats = vector_store.similarity_search_with_score(
            question,
            k=k
        )

    except Exception as erreur:
        print(
            f"Attention : recherche FAISS impossible : {erreur}"
        )
        return []

    documents = []

    for rang, element in enumerate(resultats, start=1):

        document, distance = element

        metadata = dict(document.metadata or {})

        article = {
            "chunk_id": metadata.get("chunk_id", ""),
            "article_number": str(
                metadata.get("article_number", "")
            ),
            "article_title": metadata.get("article_title", ""),
            "book": metadata.get("book", ""),
            "source_file": metadata.get("source_file", ""),
            "edition_year": metadata.get("edition_year", ""),
            "document_type": metadata.get("document_type", ""),
            "source_line_start": metadata.get(
                "source_line_start", ""
            ),
            "source_line_end": metadata.get(
                "source_line_end", ""
            ),
            "text": document.page_content
        }

        documents.append({
            "article": article,
            "distance": float(distance),
            "rang": rang
        })

    return documents


# ============================================================
# 7. FUSION HYBRIDE : RECIPROCAL RANK FUSION
# ============================================================

def rechercher_hybride(
    question,
    articles,
    bm25,
    vector_store,
    top_k=TOP_K
):

    if not question or not question.strip():
        return []

    if not articles:
        return []

    # --------------------------------------------------------
    # A. RECHERCHE BM25
    # --------------------------------------------------------

    resultats_bm25 = rechercher_bm25(
        question,
        articles,
        bm25,
        BM25_K
    )

    # --------------------------------------------------------
    # B. RECHERCHE FAISS
    # --------------------------------------------------------

    resultats_faiss = rechercher_faiss(
        question,
        vector_store,
        FAISS_K
    )

    fusion = {}

    def obtenir_cle(article):

        chunk_id = str(
            article.get("chunk_id", "")
        ).strip()

        if chunk_id:
            return chunk_id

        return (
            normaliser_numero(
                article.get("article_number", "")
            ),
            str(
                article.get("article_title", "")
            ).strip()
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

        fusion[cle]["rrf_score"] += (
            1.0 / (RRF_K + resultat["rang"])
        )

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

        fusion[cle]["rrf_score"] += (
            1.0 / (RRF_K + resultat["rang"])
        )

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

    # --------------------------------------------------------
    # E. RENFORCEMENT DES ARTICLES EXPLICITEMENT DEMANDÉS
    # --------------------------------------------------------

    numeros_demandes = extraire_numeros_articles(question)

    if numeros_demandes:

        print(
            "\nArticles explicitement demandés :",
            numeros_demandes
        )

        for numero_demande in numeros_demandes:

            for article in articles:

                numero_article = normaliser_numero(
                    article.get("article_number", "")
                )

                if numero_article != numero_demande:
                    continue

                cle = obtenir_cle(article)

                if cle not in fusion:
                    fusion[cle] = creer_element_fusion(article)

                if "NUMERO_ARTICLE" not in fusion[cle]["sources"]:

                    fusion[cle]["sources"].append(
                        "NUMERO_ARTICLE"
                    )

                    fusion[cle]["rrf_score"] += 0.05

    # --------------------------------------------------------
    # F. AJOUT DES ARTICLES IDENTIFIÉS PAR CONCEPT
    # --------------------------------------------------------

    correspondances = trouver_articles_conceptuels(question)
    articles_par_numero = {
        normaliser_numero(article.get("article_number", "")): article
        for article in articles
    }

    for numero, concepts in correspondances.article_concepts.items():
        numero_normalise = normaliser_numero(numero)
        article = articles_par_numero.get(numero_normalise)
        if article is None:
            raise ValueError(
                f"Le concept {', '.join(concepts)} référence l'article "
                f"{numero}, absent du corpus CGI chargé."
            )

        cle = obtenir_cle(article)
        element = fusion.get(cle)
        article_ajoute = element is None

        if article_ajoute:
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
        article = articles_par_numero.get(numero_normalise)
        if article is None:
            continue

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
        reverse=True
    )

    elements_selectionnes = []
    cles_selectionnees = set()

    # Les articles explicitement demandés ne sont jamais supprimés par TOP_K.
    for numero_demande in numeros_demandes:
        for element in classement:
            article = element["article"]
            cle = obtenir_cle(article)
            numero_article = normaliser_numero(
                article.get("article_number", "")
            )

            if numero_article != numero_demande:
                continue

            if cle not in cles_selectionnees:
                elements_selectionnes.append(element)
                cles_selectionnees.add(cle)
            break

    for numero_conceptuel in correspondances.required_articles:
        for element in classement:
            article = element["article"]
            cle = obtenir_cle(article)
            numero_article = normaliser_numero(
                article.get("article_number", "")
            )

            if numero_article != normaliser_numero(numero_conceptuel):
                continue

            if cle not in cles_selectionnees:
                elements_selectionnes.append(element)
                cles_selectionnees.add(cle)
            break

    for element in classement:
        if len(elements_selectionnes) >= top_k:
            break

        cle = obtenir_cle(element["article"])

        if cle not in cles_selectionnees:
            elements_selectionnes.append(element)
            cles_selectionnees.add(cle)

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

        metadata["sources"] = sorted(
            set(element["sources"])
        )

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
        metadata["concept_matches"] = sorted(
            element["concept_matches"]
        )
        metadata["concept_required"] = element["concept_required"]
        metadata["concept_added"] = element["concept_added"]
        metadata["related_matches"] = sorted(element["related_matches"])
        metadata["related_candidate"] = element["related_candidate"]
        metadata["related_added"] = element["related_added"]

        documents.append({
            "document": {
                "text": article.get("text", ""),
                "metadata": metadata
            },
            "rrf_score": element["rrf_score"]
        })

    # --------------------------------------------------------
    # H. AFFICHAGE DES RÉSULTATS
    # --------------------------------------------------------

    print("\n=== RECHERCHE HYBRIDE ===")

    print(
        "Résultats BM25 :",
        len(resultats_bm25)
    )

    print(
        "Résultats FAISS :",
        len(resultats_faiss)
    )

    print(
        "Documents fusionnés :",
        len(fusion)
    )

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
# 8. CHARGEMENT COMPLET DU SYSTEME RAG
# ============================================================

def charger_systeme():

    print("\n=== CHARGEMENT DU SYSTEME MOROCCOTAXAI ===")

    articles = charger_articles()

    if not articles:
        raise ValueError("Aucun article n'a ete charge.")

    bm25 = construire_bm25(articles)

    if bm25 is None:
        raise ValueError("Impossible de construire l'index BM25.")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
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

    print("Systeme charge avec succes.")

    return articles, bm25, vector_store
