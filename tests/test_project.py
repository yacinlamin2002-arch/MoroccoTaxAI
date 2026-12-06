import logging
import json
import os
from types import SimpleNamespace

import httpx
import pytest

os.environ["PYTHON_DOTENV_DISABLED"] = "1"

from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)
from src.generation.answer_generator import (
    extraire_donnees,
    extraire_numero_article_demande,
    extraire_numero_articles_demandes,
)
from src.retrieval.hybrid_search import (
    extraire_numeros_articles,
    normaliser_numero,
)
from src.retrieval.article_reference import (
    extraire_references_articles,
    normaliser_reference_article,
)
from src.chunking.chunker import extraire_numero_article
from src.retrieval.hybrid_search import rechercher_hybride
from src.generation.answer_generator import (
    verifier_articles_obligatoires,
    generer_reponse,
    generer_reponse_detaillee,
    construire_contexte_detaille,
    construire_prompt_systeme,
    selectionner_documents,
)
from src.retrieval.concept_mapping import trouver_articles_conceptuels
import src.generation.answer_generator as answer_module


def _document_article(numero, texte=None, source="CGI_2026.pdf", edition=2026):
    texte = texte or f"## Article {numero}.- Texte complet de l'article {numero}."
    return {
        "document": {
            "text": texte,
            "metadata": {
                "article_number": numero,
                "article_title": f"Article {numero}.- Titre",
                "book": "Livre II",
                "source_file": source,
                "edition_year": edition,
                "source_line_start": 100,
                "source_line_end": 120,
            },
        },
        "rrf_score": 0.1,
    }


def _article_corpus(numero, titre, texte):
    return {
        "chunk_id": f"CGI2026-{numero}",
        "article_number": numero,
        "article_title": titre,
        "book": "Livre II",
        "text": texte,
        "source_file": "CGI_2026.pdf",
        "edition_year": 2026,
    }


def _texte_article(numero, texte):
    return next(
        source["text"]
        for source in texte["sources_used"]
        if source["article_number"] == numero
    )


def _documents_cgi_2026(*numeros):
    chemin = answer_module.ROOT_DIR / "data" / "processed" / "cgi_chunks.jsonl"
    attendus = {str(numero) for numero in numeros}
    trouves = {}

    with chemin.open(encoding="utf-8") as fichier:
        for ligne in fichier:
            document = json.loads(ligne)
            numero = str(document.get("article_number", ""))
            if numero in attendus:
                document["rrf_score"] = 0.01
                trouves[numero] = document

    assert set(trouves) == attendus
    return trouves


def test_extraire_donnees_format_hybride():
    document = {
        "document": {
            "text": "Texte juridique",
            "metadata": {"article_number": "212"},
        },
        "rrf_score": 0.25,
    }

    texte, metadata = extraire_donnees(document)

    assert texte == "Texte juridique"
    assert metadata["article_number"] == "212"
    assert metadata["rrf_score"] == 0.25


def test_extraire_numero_article_demande():
    assert extraire_numero_article_demande("Que dit l'article 213 bis ?") == "213 bis"
    assert extraire_numero_article_demande("Pouvoir de l'administration") is None


def test_extraire_plusieurs_numeros_articles():
    question = "Explique les articles 210, 212 et 213"

    assert extraire_numeros_articles(question) == ["210", "212", "213"]


def test_normaliser_numero():
    assert normaliser_numero(" 213  BIS ") == "213 bis"


def test_extraire_numero_article_chunker():
    assert extraire_numero_article("## **Article 213 bis.- Exemple**") == "213 bis"


def test_articles_bis_ter_recherche():
    assert extraire_numero_article("## **Article 125 ter.- Exemple**") == "125 ter"
    assert extraire_numero_article("## **Article 47<sup>290</sup>.- Exemple**") == "47"


def test_articles_explicites_ne_sont_pas_supprimes():
    articles = [
        {
            "chunk_id": f"CGI-{numero}",
            "article_number": numero,
            "article_title": f"Article {numero}",
            "book": "Livre II",
            "text": f"Texte de l'article {numero}",
            "edition_year": 2026,
            "source_file": "CGI_2026.pdf",
        }
        for numero in ["210", "212", "213", "214", "215"]
    ]

    class BM25Factice:
        def get_scores(self, tokens):
            return [5.0 if article["article_number"] == "215" else 0.0 for article in articles]

    class VectorielFactice:
        def similarity_search_with_score(self, question, k):
            return []

    documents = rechercher_hybride(
        "Les articles 210, 212 et 213",
        articles,
        BM25Factice(),
        VectorielFactice(),
        top_k=2,
    )

    numeros = {
        resultat["document"]["metadata"]["article_number"]
        for resultat in documents
    }

    assert {"210", "212", "213"} <= numeros


def test_documents_dupliques_selectionnes_une_fois():
    articles = [_document_article("212"), _document_article("212")]

    articles_manquants = verifier_articles_obligatoires(
        "Explique l'article 212",
        articles,
    )

    assert articles_manquants == []
    contexte = construire_contexte_detaille(articles, "Explique l'article 212")
    assert len(contexte["sources_used"]) == 1


def test_article_explicite_absent_est_bloque():
    documents = [_document_article("212")]

    assert verifier_articles_obligatoires(
        "Explique les articles 212 et 213",
        documents,
    ) == ["213"]


def test_generer_reponse_bloque_contexte_incomplet(monkeypatch):
    appels = {"nombre": 0}

    class ClientInterdit:
        pass

    def obtenir_client():
        appels["nombre"] += 1
        return ClientInterdit()

    monkeypatch.setattr(answer_module, "obtenir_client", obtenir_client)

    reponse = generer_reponse(
        "Explique les articles 212 et 213",
        [
            _document_article("212")
        ],
    )

    assert "absents ou incomplets" in reponse
    assert appels["nombre"] == 0


def test_generer_reponse_gere_erreur_api(monkeypatch):
    class ClientErreur:
        class Chat:
            pass

        chat = type("ChatNamespace", (), {"completions": None})()

    def obtenir_client():
        class Completions:
            def create(self, **kwargs):
                raise RuntimeError("service indisponible")

        class Chat:
            completions = Completions()

        class Client:
            chat = Chat()

        return Client()

    monkeypatch.setattr(answer_module, "obtenir_client", obtenir_client)

    reponse = generer_reponse(
        "Explique l'article 212",
        [
            _document_article("212")
        ],
    )

    assert "erreur inattendue" in reponse


def test_recherche_bm25_seule():
    articles = [
        {
            "chunk_id": "CGI-212",
            "article_number": "212",
            "article_title": "Vérification de comptabilité",
            "book": "Livre II",
            "text": "Texte de vérification",
            "edition_year": 2026,
            "source_file": "CGI_2026.pdf",
        }
    ]

    class BM25Factice:
        def get_scores(self, tokens):
            return [8.0]

    class VectorielVide:
        def similarity_search_with_score(self, question, k):
            return []

    documents = rechercher_hybride(
        "Comment fonctionne une vérification de comptabilité",
        articles,
        BM25Factice(),
        VectorielVide(),
    )

    assert len(documents) == 1
    assert "BM25" in documents[0]["document"]["metadata"]["sources"]


def test_recherche_faiss_seule():
    from langchain_core.documents import Document

    articles = [
        {
            "chunk_id": "CGI-213",
            "article_number": "213",
            "article_title": "Pouvoir d'appréciation",
            "book": "Livre II",
            "text": "Texte de l'article 213",
            "edition_year": 2026,
            "source_file": "CGI_2026.pdf",
        }
    ]

    class BM25Vide:
        def get_scores(self, tokens):
            return [0.0]

    class VectorielFactice:
        def similarity_search_with_score(self, question, k):
            return [
                (
                    Document(
                        page_content="Texte de l'article 213",
                        metadata={
                            "chunk_id": "CGI-213",
                            "article_number": "213",
                            "article_title": "Pouvoir d'appréciation",
                            "book": "Livre II",
                            "edition_year": 2026,
                            "source_file": "CGI_2026.pdf",
                        },
                    ),
                    0.2,
                )
            ]

    documents = rechercher_hybride(
        "Pouvoir d'appréciation de l'administration",
        articles,
        BM25Vide(),
        VectorielFactice(),
    )

    assert len(documents) == 1
    assert "FAISS" in documents[0]["document"]["metadata"]["sources"]


def test_fusion_rrf_combine_deux_sources():
    article = {
        "chunk_id": "CGI-212",
        "article_number": "212",
        "article_title": "Vérification de comptabilité",
        "book": "Livre II",
        "text": "Texte 212",
        "edition_year": 2026,
        "source_file": "CGI_2026.pdf",
    }

    class BM25Factice:
        def get_scores(self, tokens):
            return [4.0]

    class VectorielFactice:
        def similarity_search_with_score(self, question, k):
            from langchain_core.documents import Document

            return [
                (
                    Document(
                        page_content="Texte 212",
                        metadata=article,
                    ),
                    0.1,
                )
            ]

    documents = rechercher_hybride(
        "Vérification de comptabilité",
        [article],
        BM25Factice(),
        VectorielFactice(),
    )

    metadata = documents[0]["document"]["metadata"]

    assert set(metadata["sources"]) == {
        "BM25",
        "FAISS",
        "CONCEPT_MAPPING",
    }
    assert metadata["normal_sources"] == ["BM25", "FAISS"]
    assert metadata["concept_required"] is True


def test_correspondances_conceptuelles_couvrent_les_requetes_cibles():
    questions_attendues = {
        "Quelle est la différence entre le droit de constatation et la vérification de comptabilité ?": {
            "210",
            "212",
        },
        "Quels sont les délais applicables à une vérification de comptabilité ?": {
            "212",
        },
        "Quel avis avant une vérification de comptabilité ?": {"212"},
        "Quelles sont les irrégularités graves de comptabilité ?": {"213"},
        "Quelles sont les conditions de rejet de comptabilité ?": {"213"},
        "Quelles sont les obligations comptables prévues par le CGI ?": {"145"},
        "Quelles sont les règles fiscales applicables aux agences de voyage ?": {
            "125 quater",
        },
        "Quelle base imposable pour les agences de voyage ?": {
            "125 quater",
        },
        "Quelle est la durée de conservation des documents comptables ?": {
            "211",
        },
    }

    for question, numeros_attendus in questions_attendues.items():
        correspondances = trouver_articles_conceptuels(question)
        assert set(correspondances.required_articles) == numeros_attendus


def test_mots_generiques_ne_declenchent_pas_de_correspondance_conceptuelle():
    correspondances = trouver_articles_conceptuels(
        "Quel est le taux d'imposition des revenus salariaux ?"
    )

    assert correspondances.concept_ids == ()
    assert correspondances.required_articles == ()


def test_articles_conceptuels_sont_prioritaires_et_provenance_preservee():
    articles = [
        _article_corpus(
            "210",
            "Article 210.- Droit de contrôle",
            "## Article 210.- Droit de contrôle\nTexte CGI article 210.",
        ),
        _article_corpus(
            "212",
            "Article 212.- Vérification de comptabilité",
            "## Article 212.- Vérification de comptabilité\nTexte CGI article 212.",
        ),
        _article_corpus(
            "125 quater",
            "Article 125 quater.- Régimes applicables aux agences de voyage",
            "## Article 125 quater.- Régimes des agences de voyage\n"
            "La différence de marge est inscrite dans la comptabilité.",
        ),
    ]

    class BM25Factice:
        def get_scores(self, tokens):
            return [
                1.0 if article["article_number"] == "210"
                else 5.0 if article["article_number"] == "125 quater"
                else 0.0
                for article in articles
            ]

    class VectorielVide:
        def similarity_search_with_score(self, question, k):
            return []

    question = (
        "Quelle est la différence entre le droit de constatation et la "
        "vérification de comptabilité ?"
    )
    documents = rechercher_hybride(
        question,
        articles,
        BM25Factice(),
        VectorielVide(),
        top_k=1,
    )

    assert [
        result["document"]["metadata"]["article_number"]
        for result in documents
    ] == ["210", "212"]

    metadata_210 = documents[0]["document"]["metadata"]
    metadata_212 = documents[1]["document"]["metadata"]
    assert metadata_210["normal_sources"] == ["BM25"]
    assert metadata_210["bm25_rank"] == 2
    assert "CONCEPT_MAPPING" in metadata_210["sources"]
    assert metadata_212["sources"] == ["CONCEPT_MAPPING"]
    assert metadata_212["normal_sources"] == []
    assert metadata_212["bm25_score"] is None
    assert metadata_212["faiss_distance"] is None
    assert metadata_212["concept_added"] is True
    assert metadata_212["normal_rrf_rank"] is None


def test_agences_voyage_retrouve_125_quater_sans_faux_score_moteur():
    article = _article_corpus(
        "125 quater",
        "Article 125 quater.- Régimes applicables aux agences de voyage",
        "## Article 125 quater.- Régimes applicables aux agences de voyage\n"
        "Texte CGI sur les agences de voyage.",
    )

    class BM25Vide:
        def get_scores(self, tokens):
            return [0.0]

    class VectorielVide:
        def similarity_search_with_score(self, question, k):
            return []

    documents = rechercher_hybride(
        "Quelles sont les règles fiscales applicables aux agences de voyage ?",
        [article],
        BM25Vide(),
        VectorielVide(),
    )

    metadata = documents[0]["document"]["metadata"]
    assert metadata["article_number"] == "125 quater"
    assert metadata["sources"] == ["CONCEPT_MAPPING"]
    assert metadata["normal_sources"] == []
    assert metadata["bm25_score"] is None
    assert metadata["faiss_distance"] is None


def test_reference_explicite_article_213_reste_protegee():
    article = _article_corpus(
        "213",
        "Article 213.- Pouvoir d'appréciation",
        "## Article 213.- Pouvoir d'appréciation\nTexte CGI article 213.",
    )

    class BM25Vide:
        def get_scores(self, tokens):
            return [0.0]

    class VectorielVide:
        def similarity_search_with_score(self, question, k):
            return []

    documents = rechercher_hybride(
        "Que prévoit l'article 213 ?",
        [article],
        BM25Vide(),
        VectorielVide(),
        top_k=1,
    )

    metadata = documents[0]["document"]["metadata"]
    assert metadata["article_number"] == "213"
    assert "NUMERO_ARTICLE" in metadata["sources"]


def test_question_sans_concept_ne_recoit_pas_article_ajoute_artificiellement():
    articles = [
        _article_corpus(
            "210",
            "Article 210.- Droit de contrôle",
            "## Article 210.- Droit de contrôle\nTexte CGI article 210.",
        ),
        _article_corpus(
            "212",
            "Article 212.- Vérification de comptabilité",
            "## Article 212.- Vérification de comptabilité\nTexte CGI article 212.",
        ),
    ]

    class BM25Factice:
        def get_scores(self, tokens):
            return [1.0, 0.0]

    class VectorielVide:
        def similarity_search_with_score(self, question, k):
            return []

    documents = rechercher_hybride(
        "Quel est le taux d'imposition des revenus salariaux ?",
        articles,
        BM25Factice(),
        VectorielVide(),
    )

    assert [
        result["document"]["metadata"]["article_number"]
        for result in documents
    ] == ["210"]
    assert documents[0]["document"]["metadata"]["sources"] == ["BM25"]


def test_selection_conceptuelle_transmet_les_articles_requis_et_ecarte_125_quater():
    articles = [
        _article_corpus(
            "210",
            "Article 210.- Droit de contrôle",
            "## Article 210.- Droit de contrôle\nTexte complet article 210.",
        ),
        _article_corpus(
            "212",
            "Article 212.- Vérification de comptabilité",
            "## Article 212.- Vérification de comptabilité\nTexte complet article 212.",
        ),
        _article_corpus(
            "125 quater",
            "Article 125 quater.- Régimes applicables aux agences de voyage",
            "## Article 125 quater.- Régimes des agences de voyage\n"
            "La différence de marge est inscrite dans la comptabilité.",
        ),
    ]

    class BM25Factice:
        def get_scores(self, tokens):
            return [
                5.0 if article["article_number"] == "125 quater"
                else 1.0 if article["article_number"] == "210"
                else 0.0
                for article in articles
            ]

    class VectorielVide:
        def similarity_search_with_score(self, question, k):
            return []

    question = (
        "Quelle est la différence entre le droit de constatation et la "
        "vérification de comptabilité ?"
    )
    documents = rechercher_hybride(
        question,
        articles,
        BM25Factice(),
        VectorielVide(),
    )
    rapport = construire_contexte_detaille(documents, question)

    assert [
        source["article_number"] for source in rapport["sources_used"]
    ] == ["210", "212"]
    exclusion_125 = next(
        source
        for source in rapport["sources_excluded"]
        if source["article_number"] == "125 quater"
    )
    assert "Pertinence insuffisante" in exclusion_125["reason"]


def test_contexte_article_213_seul():
    texte_213 = (
        "## Article 213.- Pouvoir d'appréciation\n"
        "I.- Irrégularités graves et conditions de reconstitution."
    )
    rapport = construire_contexte_detaille(
        [_document_article("213", texte_213)],
        "Expliquez l'article 213",
    )

    assert rapport["missing_required_articles"] == []
    assert len(rapport["sources_used"]) == 1
    assert rapport["sources_used"][0]["article_number"] == "213"
    assert texte_213 in rapport["context"]


def test_contexte_transmet_completement_210_212_213():
    textes = {
        "210": "## Article 210.- Droit de contrôle\n" + ("texte 210 " * 600),
        "212": "## Article 212.- Vérification de comptabilité\n" + ("texte 212 " * 700),
        "213": "## Article 213.- Pouvoir d'appréciation\n" + ("texte 213 " * 350),
    }
    documents = [_document_article(numero, texte) for numero, texte in textes.items()]
    rapport = construire_contexte_detaille(
        documents,
        "Distinguez les articles 210, 212 et 213",
    )

    assert rapport["error"] == ""
    assert [source["article_number"] for source in rapport["sources_used"]] == [
        "210", "212", "213"
    ]
    for numero, texte in textes.items():
        assert _texte_article(numero, rapport) == texte
        assert texte in rapport["context"]


def test_generation_bloquee_si_article_obligatoire_incomplet(monkeypatch):
    appels = {"nombre": 0}
    monkeypatch.setattr(
        answer_module,
        "obtenir_client",
        lambda: appels.__setitem__("nombre", appels["nombre"] + 1),
    )
    rapport = generer_reponse_detaillee(
        "Expliquez les articles 210 et 212",
        [
            _document_article("210"),
            _document_article("212", "Passage incomplet sans titre d'article"),
        ],
    )

    assert "absents ou incomplets" in rapport["answer"]
    assert rapport["missing_required_articles"] == ["212"]
    assert rapport["sources_used"] == []
    assert appels["nombre"] == 0


def test_budget_insuffisant_bloque_sans_tronquer_article(monkeypatch):
    monkeypatch.setattr(answer_module, "MAX_CONTEXT_CHARS", 500)
    texte = "## Article 213.- Pouvoir d'appréciation\n" + ("texte complet " * 100)
    rapport = construire_contexte_detaille(
        [_document_article("213", texte)],
        "Expliquez l'article 213",
    )

    assert rapport["context"] == ""
    assert rapport["sources_used"] == []
    assert "dépasse le budget" in rapport["error"]


def test_sources_affichees_correspondent_au_prompt_groq(monkeypatch):
    textes = {
        "210": "## Article 210.- Droit de contrôle\nTexte 210 intégral.",
        "212": "## Article 212.- Vérification de comptabilité\nTexte 212 intégral.",
        "213": "## Article 213.- Pouvoir d'appréciation\nTexte 213 intégral.",
    }
    capture = {}

    class Completions:
        def create(self, **kwargs):
            capture.update(kwargs)

            class Reponse:
                choices = [
                    type(
                        "Choix",
                        (),
                        {
                            "message": type(
                                "Message", (), {"content": "Réponse simulée"}
                            )(),
                            "finish_reason": "stop",
                        },
                    )()
                ]

            return Reponse()

    monkeypatch.setattr(
        answer_module,
        "obtenir_client",
        lambda: type(
            "Client",
            (),
            {"chat": type("Chat", (), {"completions": Completions()})()},
        )(),
    )

    rapport = generer_reponse_detaillee(
        "Distinguez les articles 210, 212 et 213",
        [_document_article(numero, texte) for numero, texte in textes.items()],
    )
    prompt = capture["messages"][1]["content"]

    displayed_article_numbers = [
        source["article_number"] for source in rapport["sources_used"]
    ]
    prompt_article_numbers = [
        numero for numero, texte in textes.items() if texte in prompt
    ]

    assert displayed_article_numbers == prompt_article_numbers == [
        "210", "212", "213"
    ]
    assert rapport["context"] in prompt
    assert capture["max_completion_tokens"] == 4096


def test_prompt_interdit_assimiler_delai_article_210_a_saisie_des_locaux():
    prompt = " ".join(construire_prompt_systeme().casefold().split())

    assert "huit jours ouvrables" in prompt
    assert "ne présente jamais" in prompt
    assert "saisie des locaux" in prompt
    assert "n'affirme un tel pouvoir que si une disposition transmise l'énonce explicitement" in prompt


def test_prompt_preserve_le_caractere_de_la_liste_article_213_et_distinction_des_regimes():
    prompt = " ".join(construire_prompt_systeme().casefold().split())

    assert "sept irrégularités graves" in prompt
    assert "sans la qualifier de non exhaustive" in prompt
    assert "distingue clairement le régime" in prompt
    assert "aucune des irrégularités énumérées n'est constatée" in prompt


def test_prompt_ne_presente_pas_synthese_partielle_article_212_comme_exhaustive():
    prompt = " ".join(construire_prompt_systeme().casefold().split())

    assert "article 212" in prompt
    assert "synthèse partielle" in prompt
    assert "analyse exhaustive" in prompt
    assert "signale les limites" in prompt


def test_prompt_exige_comparaison_concise_complete_et_finie():
    prompt = " ".join(construire_prompt_systeme().casefold().split())

    assert "différences et leurs liens" in prompt
    assert "sans omettre les règles" in prompt
    assert "ne répète pas la même information" in prompt
    assert "se termine par une phrase complète" in prompt
    assert "catégorie a, b, c, d" in prompt
    assert "n'invente pas de catégories" in prompt


def test_resultats_bm25_ordonnes_par_score():
    from src.retrieval.hybrid_search import rechercher_bm25

    articles = [
        {"article_number": str(numero), "text": "texte"}
        for numero in (210, 212, 213)
    ]

    class BM25Factice:
        def get_scores(self, tokens):
            return [1.0, 7.0, 3.0]

    resultats = rechercher_bm25(
        "question",
        articles,
        BM25Factice(),
        k=3,
    )

    assert [item["article"]["article_number"] for item in resultats] == [
        "212", "213", "210"
    ]
    assert [item["rang"] for item in resultats] == [1, 2, 3]
    assert [item["score"] for item in resultats] == [7.0, 3.0, 1.0]


def test_resultats_faiss_gardent_ordre_et_distances():
    from langchain_core.documents import Document
    from src.retrieval.hybrid_search import rechercher_faiss

    class VectorielFactice:
        def similarity_search_with_score(self, question, k):
            return [
                (Document(page_content="a", metadata={"article_number": "212"}), 0.1),
                (Document(page_content="b", metadata={"article_number": "213"}), 0.4),
            ]

    resultats = rechercher_faiss("question", VectorielFactice(), k=2)

    assert [item["article"]["article_number"] for item in resultats] == [
        "212", "213"
    ]
    assert [item["rang"] for item in resultats] == [1, 2]
    assert [item["distance"] for item in resultats] == [0.1, 0.4]


def _client_groq_factice(resultat=None, erreur=None):
    class Completions:
        def create(self, **kwargs):
            if erreur is not None:
                raise erreur
            return resultat

    return SimpleNamespace(
        chat=SimpleNamespace(completions=Completions()),
        max_retries=2,
    )


def _erreur_http_groq(classe, status, body=None, headers=None):
    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions",
    )
    response = httpx.Response(
        status,
        headers=headers or {},
        request=request,
    )
    return classe(
        f"Error code: {status}",
        response=response,
        body=body or {"error": {"message": "provider error"}},
    )


@pytest.mark.parametrize(
    ("exception_class", "status", "answer_fragment"),
    (
        (BadRequestError, 400, "requête"),
        (AuthenticationError, 401, "authentification"),
        (PermissionDeniedError, 403, "refuse l’accès"),
        (NotFoundError, 404, "introuvable"),
        (RateLimitError, 429, "quota Groq"),
        (InternalServerError, 500, "erreur serveur"),
    ),
)
def test_erreurs_http_groq_sont_classees_et_messagees(
    monkeypatch,
    caplog,
    exception_class,
    status,
    answer_fragment,
):
    erreur = _erreur_http_groq(exception_class, status)
    client = _client_groq_factice(erreur=erreur)
    monkeypatch.setattr(answer_module, "obtenir_client", lambda: client)
    caplog.set_level(logging.ERROR, logger=answer_module.LOGGER.name)

    rapport = generer_reponse_detaillee(
        "Expliquez l'article 212.",
        [_document_article("212")],
    )

    assert answer_fragment in rapport["answer"]
    assert rapport["error_details"]["http_status"] == status
    assert rapport["error_details"]["exception_type"] == exception_class.__name__
    assert rapport["error_details"]["model"] == answer_module.MODEL_NAME
    assert rapport["error_details"]["max_retries_configured"] == 2
    assert f"http_status={status}" in caplog.text


def test_erreur_api_status_non_classee_garde_son_code_http(monkeypatch, caplog):
    erreur = _erreur_http_groq(APIStatusError, 418)
    monkeypatch.setattr(
        answer_module,
        "obtenir_client",
        lambda: _client_groq_factice(erreur=erreur),
    )
    caplog.set_level(logging.ERROR, logger=answer_module.LOGGER.name)

    rapport = generer_reponse_detaillee(
        "Expliquez l'article 212.",
        [_document_article("212")],
    )

    assert rapport["error_details"]["http_status"] == 418
    assert "HTTP 418" in rapport["answer"]
    assert "exception_type=APIStatusError" in caplog.text


def test_erreur_429_journalise_retry_et_limites_sans_corps_brut(
    monkeypatch,
    caplog,
):
    secret = "gsk_test_secret_value_123456"
    bearer_secret = "bearer_test_secret_123456"
    erreur = _erreur_http_groq(
        RateLimitError,
        429,
        body={
            "error": {
                "message": (
                    f"Rate limited for key {secret}; "
                    f"Authorization: Bearer {bearer_secret}; "
                    "GROQ_API_KEY=another_secret_value"
                ),
                "debug": "raw-body-must-not-be-logged",
            }
        },
        headers={
            "x-groq-request-id": "req-test-123",
            "retry-after": "2",
            "x-ratelimit-remaining-requests": "0",
            "x-ratelimit-reset-requests": "1m30s",
        },
    )
    monkeypatch.setenv("GROQ_API_KEY", secret)
    monkeypatch.setattr(
        answer_module,
        "obtenir_client",
        lambda: _client_groq_factice(erreur=erreur),
    )
    caplog.set_level(logging.ERROR, logger=answer_module.LOGGER.name)

    rapport = generer_reponse_detaillee(
        "Expliquez l'article 212.",
        [_document_article("212")],
    )

    details = rapport["error_details"]
    assert details["request_id"] == "req-test-123"
    assert details["retry_after_seconds"] == "2"
    assert details["rate_limit_headers"] == {
        "x-ratelimit-remaining-requests": "0",
        "x-ratelimit-reset-requests": "1m30s",
    }
    assert "[REDACTED]" in details["message"]
    assert secret not in caplog.text
    assert bearer_secret not in caplog.text
    assert "another_secret_value" not in caplog.text
    assert secret not in str(details)
    assert bearer_secret not in str(details)
    assert "another_secret_value" not in str(details)
    assert "raw-body-must-not-be-logged" not in caplog.text


def test_erreur_429_conserve_un_retry_after_au_format_date(
    monkeypatch,
):
    retry_date = "Tue, 02 Jan 2024 03:04:05 GMT"
    erreur = _erreur_http_groq(
        RateLimitError,
        429,
        headers={"retry-after": retry_date},
    )
    monkeypatch.setattr(
        answer_module,
        "obtenir_client",
        lambda: _client_groq_factice(erreur=erreur),
    )

    rapport = generer_reponse_detaillee(
        "Expliquez l'article 212.",
        [_document_article("212")],
    )

    assert rapport["error_details"]["retry_after_date"] == retry_date
    assert rapport["error_details"]["retry_after_seconds"] is None


def test_erreur_connexion_groq_est_distincte(monkeypatch, caplog):
    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions",
    )
    erreur = APIConnectionError(message="Connection error", request=request)
    monkeypatch.setattr(
        answer_module,
        "obtenir_client",
        lambda: _client_groq_factice(erreur=erreur),
    )
    caplog.set_level(logging.ERROR, logger=answer_module.LOGGER.name)

    rapport = generer_reponse_detaillee(
        "Expliquez l'article 212.",
        [_document_article("212")],
    )

    assert "connexion à Groq" in rapport["answer"]
    assert rapport["error_details"]["exception_type"] == "APIConnectionError"
    assert rapport["error_details"]["http_status"] is None
    assert rapport["error_details"]["message"] == "Connection error"
    assert "http_status=None" in caplog.text


def test_exception_inattendue_est_journalisee_sans_message_brut(
    monkeypatch,
    caplog,
):
    secret = "gsk_unexpected_secret_123456"
    monkeypatch.setenv("GROQ_API_KEY", secret)
    monkeypatch.setattr(
        answer_module,
        "obtenir_client",
        lambda: _client_groq_factice(
            erreur=RuntimeError(f"unexpected secret {secret}")
        ),
    )
    caplog.set_level(logging.ERROR, logger=answer_module.LOGGER.name)

    rapport = generer_reponse_detaillee(
        "Expliquez l'article 212.",
        [_document_article("212")],
    )

    assert "erreur inattendue" in rapport["answer"]
    assert rapport["error_details"]["exception_type"] == "RuntimeError"
    assert secret not in caplog.text
    assert "unexpected secret" not in caplog.text


def test_erreur_encodage_n_est_pas_classee_comme_erreur_api(
    monkeypatch,
    caplog,
):
    erreur = UnicodeEncodeError(
        "cp1252",
        "\u202f",
        0,
        1,
        "character maps to <undefined>",
    )
    monkeypatch.setattr(
        answer_module,
        "obtenir_client",
        lambda: _client_groq_factice(erreur=erreur),
    )
    caplog.set_level(logging.ERROR, logger=answer_module.LOGGER.name)

    rapport = generer_reponse_detaillee(
        "Expliquez l'article 212.",
        [_document_article("212")],
    )

    assert "encodage locale" in rapport["answer"]
    assert rapport["error_details"]["exception_type"] == "UnicodeEncodeError"
    assert rapport["error_details"]["http_status"] is None
    assert "HTTP" not in rapport["answer"]
    assert "Groq request failed" in caplog.text


def test_generation_garde_les_caracteres_unicode_sans_erreur_api(
    monkeypatch,
    caplog,
):
    texte_reponse = "Réponse fiscale — العربية\u202f."
    resultat = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=texte_reponse),
                finish_reason="stop",
            )
        ]
    )
    monkeypatch.setattr(
        answer_module,
        "obtenir_client",
        lambda: _client_groq_factice(resultat=resultat),
    )
    caplog.set_level(logging.ERROR, logger=answer_module.LOGGER.name)

    rapport = generer_reponse_detaillee(
        "Expliquez l'article 212.",
        [_document_article("212")],
    )

    assert rapport["answer"] == texte_reponse
    assert rapport["error_details"] is None
    assert "Groq request failed" not in caplog.text


def test_articles_210_212_contiennent_les_regles_cibles_du_cgi():
    documents = _documents_cgi_2026("210", "212")
    article_210 = documents["210"]["text"]
    article_212 = documents["212"]["text"]

    clauses_210 = (
        "huit (8) jours ouvrables",
        "avis de clôture de ladite opération, signé par les deux parties",
        "dans les trente (30) jours suivant l’expiration du délai précité",
        "délai de huit (8) jours suivant la date de réception du procès-verbal",
        "délai de trente (30) jours à compter de la date de réception de la demande",
        "Ce délai peut être prorogé jusqu’à la fin de la période de contrôle.",
        "sanctions prévues à l’article 191-I",
    )
    clauses_212 = (
        "au moins (15) quinze jours avant la date fixée",
        "cinq (5) jours ouvrables à compter de la date fixée",
        "accompagné de la charte du contribuable",
        "plus de trois (3)<sup>1436</sup> mois",
        "plus de six (6)<sup>1437</sup> mois",
        "au titre des exercices soumis à vérification, est inférieur ou égal à cinquante (50) millions de dirhams hors taxe sur la valeur ajoutée",
        "au titre de l’un des exercices soumis à vérification, est supérieur à cinquante (50) millions de dirhams hors taxe sur la valeur ajoutée",
        "les suspensions dues à l’application de la procédure prévue à l’article 229",
        "dans la limite de cent quatre vingt (180) jours",
        "un échange oral et contradictoire",
        "un conseil de son choix",
        "la procédure prévue aux articles 220 ou 221",
    )

    assert all(clause in article_210 for clause in clauses_210)
    assert "saisie" not in article_210.casefold()
    assert all(clause in article_212 for clause in clauses_212)


def test_contextes_des_dix_questions_transmettent_les_articles_complets():
    documents = _documents_cgi_2026("210", "212")
    scenarios = (
        (
            "Comparez le droit de constatation et la vérification de comptabilité.",
            ("210", "212"),
        ),
        ("Quelle est la durée maximale du droit de constatation ?", ("210",)),
        (
            "Quelles sont les formalités de clôture et le délai d'observations du droit de constatation ?",
            ("210",),
        ),
        ("Le droit de constatation autorise-t-il la saisie des documents ou des locaux ?", ("210",)),
        ("Quel préavis avant vérification de comptabilité ?", ("212",)),
        ("Quand doit commencer la vérification de comptabilité ?", ("212",)),
        (
            "Quelle durée maximale de vérification de comptabilité selon le chiffre d'affaires ?",
            ("212",),
        ),
        (
            "Comment les suspensions agissent-elles sur la durée de vérification de comptabilité ?",
            ("212",),
        ),
        (
            "Le contribuable peut-il se faire assister lors de la vérification de comptabilité ?",
            ("212",),
        ),
        (
            "Quel échange contradictoire précède la clôture de la vérification de comptabilité ?",
            ("212",),
        ),
    )

    for question, numeros_attendus in scenarios:
        rapport = construire_contexte_detaille(
            [documents[numero] for numero in numeros_attendus],
            question,
        )

        assert rapport["error"] == "", question
        assert [
            source["article_number"] for source in rapport["sources_used"]
        ] == list(numeros_attendus), question
        for numero in numeros_attendus:
            assert documents[numero]["text"] in rapport["context"], question


def test_prompt_couvre_les_distinctions_juridiques_210_212():
    prompt = answer_module.normaliser_texte(construire_prompt_systeme())
    instructions_attendues = (
        "pouvoir general de saisie de documents ou de locaux",
        "la demande de copies",
        "ne generalise pas les regles particulieres",
        "huit (8) jours ouvrables",
        "avis de cloture",
        "trente (30) jours suivant l expiration de la periode",
        "huit (8) jours apres reception du proces-verbal",
        "delai accorde pendant une verification",
        "article 191-i",
        "au moins quinze (15) jours",
        "cinq (5) jours ouvrables",
        "ne la qualifie pas de complete par defaut",
        "chiffre d affaires declare au compte de produits et charges",
        "cinquante (50) millions de dirhams hors tva",
        "les suspensions visees par l article 212-i ne sont pas comptees",
        "duree calendaire totale ne peut pas etre prolongee",
        "relevent de l article 212-i",
        "relevent de l article 212-ii",
        "ne les attribue pas a l article 212-ii",
        "echange oral et contradictoire",
        "conseil de son choix",
        "articles 220 ou 221",
        "pas etablie par les passages transmis",
    )

    assert all(
        answer_module.normaliser_texte(instruction) in prompt
        for instruction in instructions_attendues
    )


def test_generation_simulee_transmet_le_contexte_et_le_prompt_210_212(monkeypatch):
    documents = _documents_cgi_2026("210", "212")
    question = (
        "Comparez le droit de constatation et la vérification de comptabilité."
    )
    capture = {}
    reponse_simulee = "Réponse simulée pour vérifier le transport du prompt."

    class Completions:
        def create(self, **kwargs):
            capture.update(kwargs)
            return type(
                "Reponse",
                (),
                {
                    "choices": [
                        type(
                            "Choix",
                            (),
                            {
                                "message": type(
                                    "Message",
                                    (),
                                    {"content": reponse_simulee},
                                )(),
                                "finish_reason": "stop",
                            },
                        )()
                    ]
                },
            )()

    client = type(
        "Client",
        (),
        {
            "chat": type(
                "Chat",
                (),
                {"completions": Completions()},
            )(),
        },
    )()
    monkeypatch.setattr(answer_module, "obtenir_client", lambda: client)

    rapport = generer_reponse_detaillee(
        question,
        [documents["210"], documents["212"]],
    )

    messages = capture["messages"]
    system_prompt = messages[0]["content"]
    user_prompt = messages[1]["content"]
    assert rapport["answer"] == reponse_simulee
    assert [
        source["article_number"] for source in rapport["sources_used"]
    ] == ["210", "212"]
    assert rapport["context"] in user_prompt
    assert documents["210"]["text"] in user_prompt
    assert documents["212"]["text"] in user_prompt
    assert "ne transpose pas un délai" in " ".join(user_prompt.casefold().split())


@pytest.mark.parametrize(
    ("reference", "reference_normalisee"),
    (
        ("221", "221"),
        ("221 bis", "221 bis"),
        ("221bis", "221 bis"),
        ("221-BIS", "221 bis"),
        ("191bis", "191 bis"),
        ("125 bis", "125 bis"),
        ("191 bis", "191 bis"),
        ("125quater", "125 quater"),
        ("213bis", "213 bis"),
        ("213 bis", "213 bis"),
        ("213ter", "213 ter"),
        ("213 ter", "213 ter"),
        ("213quater", "213 quater"),
        ("213 quater", "213 quater"),
        ("213quinquies", "213 quinquies"),
        ("213 quinquies", "213 quinquies"),
        ("213sexies", "213 sexies"),
        ("213 sexies", "213 sexies"),
        ("213septies", "213 septies"),
        ("213 septies", "213 septies"),
    ),
)
def test_normaliser_reference_article_preserve_tous_les_suffixes(
    reference,
    reference_normalisee,
):
    assert normaliser_reference_article(reference) == reference_normalisee
    assert normaliser_numero(reference) == reference_normalisee


def test_extracteurs_partagent_les_references_accolees_et_les_plages():
    question = (
        "Explique les articles 221bis, 191 bis, 125quater et 213sexies."
    )
    attendus = ["221 bis", "191 bis", "125 quater", "213 sexies"]

    assert extraire_references_articles(question) == attendus
    assert extraire_numeros_articles(question) == attendus
    assert extraire_numero_articles_demandes(question) == attendus
    assert extraire_numero_article_demande("article 125quater") == "125 quater"
    assert extraire_references_articles("Articles 210 à 212") == [
        "210",
        "211",
        "212",
    ]


@pytest.mark.parametrize(
    ("question", "numeros_articles", "attendu"),
    (
        ("Explique l'article 221.", ("221", "221 bis"), "221"),
        ("Explique l'article 221bis.", ("221", "221 bis"), "221 bis"),
        ("Explique l'article 191.", ("191", "191 bis"), "191"),
        ("Explique l'article 191bis.", ("191", "191 bis"), "191 bis"),
        (
            "Explique l'article 125bis.",
            ("125 bis", "125 quater"),
            "125 bis",
        ),
        (
            "Explique l'article 125quater.",
            ("125 bis", "125 quater"),
            "125 quater",
        ),
        ("Explique l'article 213bis.", ("213", "213 bis"), "213 bis"),
    ),
)
def test_selection_ne_confond_pas_les_articles_suffixes(
    question,
    numeros_articles,
    attendu,
):
    articles = [
        _article_corpus(
            numero,
            f"Article {numero}.- Titre",
            f"## Article {numero}.- Titre\nTexte juridique complet {numero}.",
        )
        for numero in numeros_articles
    ]

    class BM25Vide:
        def get_scores(self, tokens):
            return [0.0] * len(articles)

    class VectorielVide:
        def similarity_search_with_score(self, texte, k):
            return []

    documents = rechercher_hybride(
        question,
        articles,
        BM25Vide(),
        VectorielVide(),
        top_k=1,
    )
    rapport = construire_contexte_detaille(documents, question)

    assert [
        source["article_number"] for source in rapport["sources_used"]
    ] == [attendu]
    assert rapport["missing_required_articles"] == []


def test_titre_article_base_ne_valide_pas_un_article_suffixe():
    document = _document_article(
        "221",
        "## Article 221 bis.- Procédure\nTexte distinct.",
    )

    assert verifier_articles_obligatoires(
        "Explique l'article 221.",
        [document],
    ) == ["221"]

    document_premier = _document_article(
        "1",
        "## Article 1 bis.- Disposition distincte\nTexte distinct.",
    )
    assert verifier_articles_obligatoires(
        "Explique l'article 1.",
        [document_premier],
    ) == ["1"]


@pytest.mark.parametrize(
    ("question", "articles_attendus"),
    (
        ("Quels sont les délais de constatation ?", {"210"}),
        ("Que contient le procès-verbal de constatation fiscale ?", {"210"}),
        ("Comment s'applique le droit de constatation ?", {"210"}),
        (
            "Des documents manquent pendant une vérification : quel délai ?",
            {"210"},
        ),
        ("Que faire en cas de perte de documents comptables ?", {"211"}),
        ("Que faire si des documents comptables sont perdus ?", {"211"}),
        ("Combien de temps conserver les pièces comptables ?", {"211"}),
        (
            "Comment rectifier les bénéfices transférés entre entreprises liées ?",
            {"213", "214"},
        ),
    ),
)
def test_formulations_alternatives_declenchent_les_concepts_centraux(
    question,
    articles_attendus,
):
    correspondances = trouver_articles_conceptuels(question)
    assert articles_attendus <= set(correspondances.required_articles)


def test_articles_complementaires_ne_sont_pas_obligatoires_par_defaut():
    question = "Quelle base imposable pour les agences de voyage ?"
    correspondances = trouver_articles_conceptuels(question)
    document = _document_article("125 quater")

    assert correspondances.required_articles == ("125 quater",)
    assert correspondances.related_articles == ("96",)
    assert verifier_articles_obligatoires(question, [document]) == []


def test_selection_trace_les_articles_transmis_et_ecartes():
    question = (
        "Quelles suites si l’administration envisage des rectifications "
        "ou n’en retient pas ?"
    )
    documents = [
        _document_article("212"),
        _document_article("220"),
        _document_article("221 bis"),
        _document_article("242"),
    ]
    documents[1]["document"]["metadata"].update({
        "related_candidate": True,
        "related_matches": ["suites_verification_rectification"],
    })

    rapport = construire_contexte_detaille(documents, question)

    assert [
        source["article_number"] for source in rapport["sources_used"]
    ] == ["212", "220"]
    assert all(
        source["selection_reason"]
        for source in rapport["sources_used"]
    )
    assert "non obligatoire" in rapport["sources_used"][1]["selection_reason"]
    exclus = {
        source["article_number"]: source["reason"]
        for source in rapport["sources_excluded"]
    }
    assert {"221 bis", "242"} <= set(exclus)
    assert all("Pertinence insuffisante" in exclus[numero]
               for numero in ("221 bis", "242"))


_EVALUATION_20_CASES = (
    {
        "number": 1,
        "question": "Différence entre droit de constatation et vérification de comptabilité : modalités, délais et suites ?",
        "required": ("210", "212"),
        "transmitted": ("210", "212"),
        "distractors": ("221 bis", "145", "125 bis"),
    },
    {
        "number": 2,
        "question": "Quels documents et éléments matériels les agents peuvent-ils examiner dans le cadre du droit de constatation ?",
        "required": ("210",),
        "transmitted": ("210",),
        "distractors": ("246", "80", "250"),
    },
    {
        "number": 3,
        "question": "Quels sont les délais de constatation, de procès-verbal et d’observations ?",
        "required": ("210",),
        "transmitted": ("210",),
        "distractors": ("212", "215", "216"),
    },
    {
        "number": 4,
        "question": "Que se passe-t-il si des documents manquent pendant une vérification, et quel est le délai pour les produire ?",
        "required": ("210",),
        "transmitted": ("210", "219"),
        "distractors": ("229", "230 quater", "221 bis"),
    },
    {
        "number": 5,
        "question": "Quels documents les entreprises liées à l’étranger doivent-elles mettre à disposition au début de la vérification ?",
        "required": ("214",),
        "transmitted": ("214", "210"),
        "distractors": ("147", "230 quater", "270"),
    },
    {
        "number": 6,
        "question": "Quel avis précède une vérification de comptabilité, dans quel délai, et que doit-il préciser ?",
        "required": ("212",),
        "transmitted": ("212",),
        "distractors": ("221 bis", "210", "231"),
    },
    {
        "number": 7,
        "question": "Comment la durée maximale de vérification dépend-elle du chiffre d’affaires et des suspensions ?",
        "required": ("212",),
        "transmitted": ("212", "214", "229"),
        "distractors": ("43", "104", "270"),
    },
    {
        "number": 8,
        "question": "Quelles garanties précèdent la clôture : échange contradictoire et assistance ?",
        "required": ("212",),
        "transmitted": ("212",),
        "distractors": ("214", "242", "20 bis"),
    },
    {
        "number": 9,
        "question": "Quelles suites si l’administration envisage des rectifications ou n’en retient pas ?",
        "required": ("212",),
        "transmitted": ("212", "220"),
        "distractors": ("221 bis", "242", "213"),
    },
    {
        "number": 10,
        "question": "Quelles obligations générales de comptabilité, d’inventaire et de format électronique le CGI prévoit-il ?",
        "required": ("145",),
        "transmitted": ("145",),
        "distractors": ("270", "210", "230 quater"),
    },
    {
        "number": 11,
        "question": "Quelles mentions figurent sur les factures et quand le système informatique est-il requis ?",
        "required": ("145",),
        "transmitted": ("145", "119"),
        "distractors": ("211", "125 bis", "210"),
    },
    {
        "number": 12,
        "question": "Quelles règles comptables s’appliquent aux assujettis à la TVA ayant des activités soumises à des règles différentes ?",
        "required": ("118",),
        "transmitted": ("118", "145"),
        "distractors": ("229", "210"),
    },
    {
        "number": 13,
        "question": "Combien de temps conserver les documents comptables et que faire en cas de perte ?",
        "required": ("211",),
        "transmitted": ("211",),
        "distractors": ("229", "230 quater", "191 bis"),
    },
    {
        "number": 14,
        "question": "Quelles sont les sept irrégularités graves mettant en cause la valeur probante ?",
        "required": ("213",),
        "transmitted": ("213",),
        "distractors": ("65", "54", "221 bis"),
    },
    {
        "number": 15,
        "question": "Si aucune irrégularité grave énumérée n’est constatée, quand l’administration peut-elle remettre en cause la comptabilité ?",
        "required": ("213",),
        "transmitted": ("213",),
        "distractors": ("221 bis", "234 ter", "228 bis"),
    },
    {
        "number": 16,
        "question": "Quelles étapes suivent la non-présentation de documents avant une éventuelle taxation d’office ?",
        "required": ("229",),
        "transmitted": ("229", "191"),
        "distractors": ("191 bis", "228 bis", "228", "210"),
    },
    {
        "number": 17,
        "question": "Comment l’administration peut-elle rectifier les bénéfices transférés entre entreprises liées par leurs prix ?",
        "required": ("213", "214"),
        "transmitted": ("213", "214"),
        "distractors": ("65", "125 bis", "70"),
    },
    {
        "number": 18,
        "question": "Un contribuable perd des pièces puis ne les présente pas durant le contrôle : quels délais et suites ?",
        "required": ("211", "210", "229"),
        "transmitted": ("211", "210", "229", "191"),
        "distractors": ("242", "191 bis", "212"),
    },
    {
        "number": 19,
        "question": "Comment les agences de voyage déterminent-elles la base de TVA en régime commun et sous le régime de la marge ?",
        "required": ("125 quater",),
        "transmitted": ("125 quater", "96"),
        "distractors": ("125 bis", "289", "291"),
    },
    {
        "number": 20,
        "question": "Comment se déroule l’examen de la situation fiscale globale d’une personne physique et quelles sont ses limites de durée ?",
        "required": ("216",),
        "transmitted": ("216", "29"),
        "distractors": ("70 bis", "210", "30"),
    },
)


@pytest.fixture(scope="module")
def systeme_recherche_evaluation():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from src.retrieval.hybrid_search import charger_systeme

    return charger_systeme()


@pytest.mark.parametrize(
    "cas",
    _EVALUATION_20_CASES,
    ids=lambda cas: f"question-{cas['number']:02d}",
)
def test_recherche_reelle_et_selection_sur_les_20_questions(
    cas,
    systeme_recherche_evaluation,
):
    from src.retrieval.hybrid_search import rechercher_hybride

    articles, bm25, vector_store = systeme_recherche_evaluation
    documents = rechercher_hybride(
        cas["question"],
        articles,
        bm25,
        vector_store,
    )
    contexte = construire_contexte_detaille(documents, cas["question"])
    references_retrouvees = {
        normaliser_reference_article(
            resultat["document"]["metadata"].get("article_number", "")
        ): resultat["document"]["metadata"]
        for resultat in documents
    }
    references_transmises = {
        normaliser_reference_article(source["article_number"])
        for source in contexte["sources_used"]
    }
    articles_obligatoires = {
        normaliser_reference_article(numero)
        for numero in cas["required"]
    }
    articles_transmis_attendus = {
        normaliser_reference_article(numero)
        for numero in cas["transmitted"]
    }
    distracteurs = {
        normaliser_reference_article(numero)
        for numero in cas["distractors"]
    }

    assert articles_obligatoires <= set(references_retrouvees), cas["question"]
    for numero in articles_obligatoires:
        metadata = references_retrouvees[numero]
        assert (
            metadata.get("normal_rrf_rank") is not None
            or metadata.get("concept_required")
        ), cas["question"]
    assert articles_transmis_attendus <= references_transmises, cas["question"]
    assert not (distracteurs & references_transmises), cas["question"]
    assert contexte["missing_required_articles"] == [], cas["question"]
    assert verifier_articles_obligatoires(cas["question"], documents) == []
    assert all(
        source["selection_reason"]
        for source in contexte["sources_used"]
    ), cas["question"]
