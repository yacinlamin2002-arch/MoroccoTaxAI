import logging
import json
import os
from types import SimpleNamespace

import httpx
import pytest

os.environ["PYTHON_DOTENV_DISABLED"] = "1"

from groq import (
    APIConnectionError,
    APIError,
    APIStatusError,
    AuthenticationError,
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
from src.chunking.chunker import est_titre_article, extraire_numero_article
from src.retrieval.hybrid_search import rechercher_hybride
from src.generation.answer_generator import (
    verifier_articles_obligatoires,
    generer_reponse,
    generer_reponse_detaillee,
    construire_contexte_detaille,
    construire_prompt_systeme,
)
from src.retrieval.concept_mapping import trouver_articles_conceptuels
import src.generation.answer_generator as answer_module


def _document_article(numero, texte=None, source="CGI_2026.pdf", edition=2026):
    if texte is None:
        texte = (
            f"## Article {numero}.- Titre de test\n"
            f"Disposition juridique fictive de test pour l'article {numero}."
        )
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


def test_configuration_groq_utilise_un_chemin_dotenv_explicite(
    tmp_path,
    monkeypatch,
):
    env_file = tmp_path / "test.env"
    env_file.write_text(
        "GROQ_API_KEY=fake-test-groq-key\n"
        "GROQ_MODEL=openai/gpt-oss-120b\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(answer_module, "DOTENV_PATH", env_file)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.setattr(
        "dotenv.main.find_dotenv",
        lambda: pytest.fail("find_dotenv ne doit pas être appelé."),
    )

    cle, modele = answer_module.charger_configuration_groq()

    assert answer_module.DOTENV_PATH == env_file
    assert cle == "fake-test-groq-key"
    assert modele == "openai/gpt-oss-120b"


def test_configuration_groq_utilise_le_modele_stable_par_defaut(
    tmp_path,
    monkeypatch,
):
    env_file = tmp_path / "test.env"
    env_file.write_text(
        "GROQ_API_KEY=dotenv_test_key\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(answer_module, "DOTENV_PATH", env_file)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    _, modele = answer_module.charger_configuration_groq()

    assert modele == "openai/gpt-oss-120b"


def test_configuration_groq_preserve_priorite_des_variables_processus(
    tmp_path,
    monkeypatch,
):
    env_file = tmp_path / "test.env"
    env_file.write_text(
        "GROQ_API_KEY=dotenv_test_key\nGROQ_MODEL=dotenv-model\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(answer_module, "DOTENV_PATH", env_file)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "process_test_key")
    monkeypatch.setenv("GROQ_MODEL", "process-model")

    cle, modele = answer_module.charger_configuration_groq()

    assert cle == "process_test_key"
    assert modele == "process-model"


def test_obtenir_client_refuse_une_cle_groq_absente(tmp_path, monkeypatch):
    monkeypatch.setattr(answer_module, "DOTENV_PATH", tmp_path / "missing.env")
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.setattr(
        answer_module,
        "Groq",
        lambda **kwargs: pytest.fail("Le client ne doit pas être créé."),
    )

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        answer_module.obtenir_client()


def test_client_groq_charge_dotenv_si_variables_processus_vides(
    tmp_path,
    monkeypatch,
):
    env_file = tmp_path / "test.env"
    env_file.write_text(
        "GROQ_API_KEY=fake-test-groq-key\n"
        "GROQ_MODEL=fake-test-model\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(answer_module, "DOTENV_PATH", env_file)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("GROQ_MODEL", "")

    clients = []
    expected_client = object()

    def create_client(*, api_key):
        clients.append(api_key)
        return expected_client

    monkeypatch.setattr(answer_module, "Groq", create_client)

    cle, modele = answer_module.charger_configuration_groq()
    client = answer_module.obtenir_client()

    assert cle == "fake-test-groq-key"
    assert modele == "fake-test-model"
    assert client is expected_client
    assert clients == ["fake-test-groq-key"]


def test_client_groq_est_cree_apres_chargement_configuration(monkeypatch):
    appels = []
    monkeypatch.setenv("GROQ_API_KEY", "fake-test-groq-key")

    def load_dotenv(*, dotenv_path, override):
        appels.append(("dotenv", dotenv_path, override))

    def client_groq(*, api_key):
        appels.append(("client", api_key))
        return object()

    monkeypatch.setattr(answer_module, "load_dotenv", load_dotenv)
    monkeypatch.setattr(answer_module, "Groq", client_groq)

    client = answer_module.obtenir_client()

    assert client is not None
    assert appels[0] == ("dotenv", answer_module.DOTENV_PATH, False)
    assert appels[1][0] == "client"
    assert appels[1][1] == "fake-test-groq-key"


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
    assert extraire_numero_article_demande("Que dit l'article premier ?") == "1"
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


@pytest.mark.parametrize(
    ("titre", "numero"),
    (
        ("## **Article 160 bis <sup>1148</sup>.- Titre**", "160 bis"),
        ("## **Article 230 bis**<sup>1653</sup>**- Titre**", "230 bis"),
        ("## **Article 247 bis**<sup>**1819**</sup>", "247 bis"),
    ),
)
def test_titres_articles_bis_avec_notes_sont_detectes(titre, numero):
    assert est_titre_article(titre)
    assert extraire_numero_article(titre) == numero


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


def test_article_premier_est_retrouve_comme_article_un():
    articles = [
        _article_corpus(
            "1",
            "Article premier.- Définition",
            "## Article premier.- Définition\nTexte de l'article premier.",
        )
    ]

    class BM25Vide:
        def get_scores(self, tokens):
            return [0.0]

    class VectorielVide:
        def similarity_search_with_score(self, question, k):
            return []

    documents = rechercher_hybride(
        "Que dit l'article premier ?",
        articles,
        BM25Vide(),
        VectorielVide(),
    )
    contexte = construire_contexte_detaille(
        documents,
        "Que dit l'article premier ?",
    )

    assert extraire_references_articles("article premier") == ["1"]
    assert contexte["missing_required_articles"] == []
    assert [source["article_number"] for source in contexte["sources_used"]] == [
        "1"
    ]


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


def test_article_premier_reste_complet_si_le_debut_cite_dautres_articles():
    texte = (
        "## **Article premier.- Champ d'application**\n"
        "Les règles mentionnées aux articles 4, 8 et 2 s'appliquent."
    )

    assert answer_module._article_est_complet(texte, "1")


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
    monkeypatch.setattr(
        answer_module,
        "obtenir_client",
        lambda: _client_groq_factice(
            erreur=RuntimeError("service indisponible")
        ),
    )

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
        "210": "## Article 210.- Droit de contrôle\n" + ("texte 210 " * 600).rstrip() + ".",
        "212": "## Article 212.- Vérification de comptabilité\n" + ("texte 212 " * 700).rstrip() + ".",
        "213": "## Article 213.- Pouvoir d'appréciation\n" + ("texte 213 " * 350).rstrip() + ".",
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


def test_contexte_transmet_tous_les_articles_pertinents_dans_le_budget():
    question = (
        "Décrivez le coefficient de dispersion zeta dans les déclarations."
    )
    documents = []
    for numero in range(10, 18):
        document = _document_article(
            str(numero),
            (
                f"## Article {numero}.- Dispositions fiscales\n"
                "Le coefficient de dispersion zeta figure dans les "
                "déclarations et précise le calcul applicable."
            ),
        )
        document["rrf_score"] = 0.25
        documents.append(document)

    rapport = construire_contexte_detaille(documents, question)

    assert rapport["error"] == ""
    assert len(rapport["sources_used"]) == 8
    assert {source["article_number"] for source in rapport["sources_used"]} == {
        str(numero) for numero in range(10, 18)
    }


def test_contexte_reduit_les_sources_secondaires_selon_le_budget(monkeypatch):
    monkeypatch.setattr(answer_module, "MAX_CONTEXT_CHARS", 2000)
    question = (
        "Explique l'article 213 et le coefficient de dispersion zeta "
        "dans les déclarations."
    )
    article_demande = _document_article(
        "213",
        "## Article 213.- Pouvoir d'appréciation\nTexte juridique ciblé.",
    )
    documents = [article_demande]
    for numero in range(10, 17):
        document = _document_article(
            str(numero),
            (
                f"## Article {numero}.- Dispositions fiscales\n"
                + (
                    "Le coefficient de dispersion zeta figure dans les "
                    "déclarations et précise le calcul applicable. "
                )
                * 12
            ),
        )
        document["rrf_score"] = 0.25
        documents.append(document)

    rapport = construire_contexte_detaille(documents, question)

    numeros_transmis = {
        source["article_number"] for source in rapport["sources_used"]
    }
    assert rapport["error"] == ""
    assert "213" in numeros_transmis
    assert len(numeros_transmis) > 1
    assert len(numeros_transmis) < len(documents)
    exclusions_budget = [
        source for source in rapport["sources_excluded"]
        if "Budget restant insuffisant" in source["reason"]
    ]
    assert exclusions_budget


def test_exclusion_secondaire_indique_le_score_et_la_cause():
    document = _document_article(
        "125 quater",
        "## Article 125 quater.- Régimes des agences de voyage\n"
        "Texte juridique sur la marge.",
    )
    rapport = construire_contexte_detaille(
        [document],
        "Décrivez le coefficient de dispersion zeta.",
    )

    exclusion = rapport["sources_excluded"][0]
    assert exclusion["article_number"] == "125 quater"
    assert "Pertinence insuffisante : score" in exclusion["reason"]
    assert "<" in exclusion["reason"]


def test_generation_bloque_une_citation_absente_des_sources(monkeypatch):
    client = _client_groq_factice(
        resultat=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Selon l'article 999, la règle s'applique."
                    ),
                    finish_reason="stop",
                )
            ]
        )
    )
    monkeypatch.setattr(answer_module, "obtenir_client", lambda: client)

    rapport = generer_reponse_detaillee(
        "Explique l'article 212.",
        [_document_article("212")],
    )

    assert "Réponse bloquée" in rapport["answer"]
    assert "999" in rapport["answer"]
    assert rapport["error_details"]["type"] == "citation_validation"
    assert rapport["error_details"]["unauthorized_articles"] == ["999"]
    assert [source["article_number"] for source in rapport["sources_used"]] == [
        "212"
    ]


def test_generation_article_212_seul_bloque_les_references_non_transmises(
    monkeypatch,
):
    references_interdites = ("214", "219", "220", "229")
    contenu = (
        "Les règles des articles "
        + ", ".join(references_interdites[:-1])
        + f" et {references_interdites[-1]} s'appliquent."
    )
    capture = {}
    client = _client_groq_factice(
        resultat=_reponse_groq(contenu),
        capture=capture,
    )
    monkeypatch.setattr(answer_module, "obtenir_client", lambda: client)

    rapport = generer_reponse_detaillee(
        "Selon le seul article 212 du CGI 2026, explique les règles relatives "
        "à la vérification de comptabilité.",
        [_document_article("212")],
    )

    prompt_systeme = capture["messages"][0]["content"]
    assert "ARTICLES AUTORISÉS À CITER :\n- Article 212" in prompt_systeme
    assert rapport["error_details"]["type"] == "citation_validation"
    assert rapport["error_details"]["unauthorized_articles"] == list(
        references_interdites
    )
    assert all(numero in rapport["answer"] for numero in references_interdites)


def test_renvoi_non_transmis_n_est_pas_dans_la_liste_blanche(monkeypatch):
    texte = (
        "## Article 212.- Vérification de comptabilité\n"
        "Le texte renvoie aux articles 214 et 229 pour des dispositions "
        "complémentaires."
    )
    capture = {}
    reponse = (
        "Le texte transmis renvoie à des dispositions complémentaires dont "
        "le contenu n'est pas reproduit ici."
    )
    client = _client_groq_factice(
        resultat=_reponse_groq(reponse),
        capture=capture,
    )
    monkeypatch.setattr(answer_module, "obtenir_client", lambda: client)

    rapport = generer_reponse_detaillee(
        "Explique l'article 212.",
        [_document_article("212", texte)],
    )

    prompt_systeme = capture["messages"][0]["content"]
    assert "ARTICLES AUTORISÉS À CITER :\n- Article 212" in prompt_systeme
    assert "Nombre de renvois internes non transmis" in prompt_systeme
    assert "Article 214" not in prompt_systeme
    assert "Article 229" not in prompt_systeme
    assert "article 214" not in prompt_systeme.casefold()
    assert "article 229" not in prompt_systeme.casefold()
    assert rapport["answer"] == reponse
    assert rapport["error_details"] is None


def test_references_numeriques_sans_marqueur_article_ne_sont_pas_bloquees():
    texte = (
        "Le délai est de 15 jours à compter du 12/03/2026, le montant "
        "est de 50 000 dirhams et le taux est de 20 %."
    )

    assert answer_module._references_non_autorisees(texte, ["212"]) == []


def test_generation_accepte_une_reponse_sans_reference_juridique(monkeypatch):
    reponse = "La procédure prévoit un avis préalable au contribuable."
    client = _client_groq_factice(resultat=_reponse_groq(reponse))
    monkeypatch.setattr(answer_module, "obtenir_client", lambda: client)

    rapport = generer_reponse_detaillee(
        "Explique l'article 212.",
        [_document_article("212")],
    )

    assert rapport["answer"] == reponse
    assert rapport["error_details"] is None


def test_contexte_insuffisant_produit_une_reponse_prudente_sans_appel(
    monkeypatch,
):
    monkeypatch.setattr(
        answer_module,
        "obtenir_client",
        lambda: pytest.fail("Aucun appel au modèle ne doit être effectué."),
    )

    rapport = generer_reponse_detaillee(
        "Quelle règle fiscale générale s'applique ?",
        [],
    )

    assert "pas trouvé suffisamment d'informations" in rapport["answer"]
    assert rapport["sources_used"] == []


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
    texte = "## Article 213.- Pouvoir d'appréciation\n" + ("texte complet " * 100).rstrip() + "."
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

    def create(**kwargs):
        capture.update(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Réponse simulée"),
                    finish_reason="stop",
                )
            ]
        )

    monkeypatch.setattr(
        answer_module,
        "obtenir_client",
        lambda: SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=create)
            )
        ),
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
    assert capture["messages"][0]["content"] == construire_prompt_systeme(
        ["210", "212", "213"],
        [],
    )
    assert capture["max_completion_tokens"] == 2048
    assert capture["temperature"] == 0.1


def test_prompt_interdit_assimiler_delai_article_210_a_saisie_des_locaux():
    prompt = " ".join(construire_prompt_systeme(articles_autorises=['210']).casefold().split())

    assert "huit jours ouvrables" in prompt
    assert "ne présente jamais" in prompt
    assert "saisie des locaux" in prompt
    assert "n'affirme un tel pouvoir que si une disposition transmise l'énonce explicitement" in prompt


def test_prompt_preserve_le_caractere_de_la_liste_article_213_et_distinction_des_regimes():
    prompt = " ".join(construire_prompt_systeme(articles_autorises=['213']).casefold().split())

    assert "sept irrégularités graves" in prompt
    assert "sans la qualifier de non exhaustive" in prompt
    assert "distingue clairement le régime" in prompt
    assert "aucune des irrégularités énumérées n'est constatée" in prompt


def test_prompt_ne_presente_pas_synthese_partielle_article_212_comme_exhaustive():
    prompt = " ".join(construire_prompt_systeme(articles_autorises=['212']).casefold().split())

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


def test_resultats_bm25_sont_vides_si_limite_nulle_ou_negative():
    from src.retrieval.hybrid_search import rechercher_bm25

    class BM25Factice:
        def get_scores(self, tokens):
            return [1.0]

    articles = [{"article_number": "210", "text": "texte"}]
    assert rechercher_bm25("question", articles, BM25Factice(), k=0) == []
    assert rechercher_bm25("question", articles, BM25Factice(), k=-1) == []


def test_recherche_bm25_legacy_ignore_questions_vides_et_scores_nuls():
    from rank_bm25 import BM25Okapi
    from src.retrieval.bm25_search import rechercher_bm25

    articles = [
        {
            "article_number": "210",
            "book": "Livre II",
            "article_title": "Article 210",
            "text": "alpha",
        },
        {
            "article_number": "212",
            "book": "Livre II",
            "article_title": "Article 212",
            "text": "beta",
        },
    ]
    bm25 = BM25Okapi([["alpha"], ["beta"]])

    assert rechercher_bm25(bm25, articles, "") == []
    assert rechercher_bm25(bm25, articles, "inconnu") == []
    assert rechercher_bm25(bm25, articles, "alpha", k=0) == []


def test_charger_articles_rejette_un_enregistrement_json_non_objet(
    tmp_path,
    monkeypatch,
):
    import src.retrieval.hybrid_search as retrieval

    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text("[]\n", encoding="utf-8")
    monkeypatch.setattr(retrieval, "CHUNKS_PATH", chunks_path)

    with pytest.raises(ValueError, match="objet JSON est attendu"):
        retrieval.charger_articles()


def test_charger_documents_faiss_rejette_un_enregistrement_non_objet(
    tmp_path,
    monkeypatch,
):
    from src.embeddings import build_vector_store

    chunks_path = tmp_path / "chunks.jsonl"
    chunks_path.write_text("[]\n", encoding="utf-8")
    monkeypatch.setattr(build_vector_store, "INPUT_PATH", chunks_path)

    with pytest.raises(ValueError, match="objet JSON est attendu"):
        build_vector_store.charger_documents()


def test_auditer_extraction_compte_les_titres_et_garde_un_schema_stable(
    tmp_path,
    monkeypatch,
):
    from src.ingestion import pdf_parser

    markdown_path = tmp_path / "CGI_2026.md"
    monkeypatch.setattr(pdf_parser, "OUTPUT_PATH", markdown_path)

    resultat_absent = pdf_parser.auditer_extraction()
    assert resultat_absent == {
        "existe": False,
        "caracteres": 0,
        "livres": 0,
        "titres_article": 0,
        "vide": True,
    }

    markdown_path.write_text(
        "# LIVRE PREMIER\n"
        "## ARTICLE 1.- Premier article\n"
        "Le texte renvoie à l'article 2 et à l'article 3.\n"
        "# LIVRE II\n"
        "## ARTICLE 210.- Contrôle\n",
        encoding="utf-8",
    )

    resultat_present = pdf_parser.auditer_extraction()
    assert resultat_present == {
        "existe": True,
        "caracteres": len(markdown_path.read_text(encoding="utf-8")),
        "vide": False,
        "livres": 2,
        "titres_article": 2,
    }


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


def test_erreur_faiss_est_remontee_au_lieu_dun_resultat_vide():
    from src.retrieval.hybrid_search import rechercher_faiss

    class VectorielEnErreur:
        def similarity_search_with_score(self, question, k):
            raise OSError("index inaccessible")

    with pytest.raises(RuntimeError, match="recherche vectorielle FAISS a échoué"):
        rechercher_faiss("question", VectorielEnErreur())


def test_charger_index_faiss_reconstruit_le_docstore_sans_pickle(tmp_path):
    import faiss
    import numpy as np
    from langchain_core.embeddings import Embeddings
    from src.retrieval.faiss_store import charger_index_faiss_sans_pickle

    class EmbeddingsFactices(Embeddings):
        def embed_documents(self, texts):
            return [[0.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [0.0, 0.0]

    index = faiss.IndexFlatL2(2)
    index.add(np.asarray([[0.0, 0.0]], dtype="float32"))
    faiss.write_index(index, str(tmp_path / "index.faiss"))
    (tmp_path / "index.pkl").write_bytes(b"not a pickle")

    documents = [
        {
            "chunk_id": "CGI2026_0001",
            "article_number": "210",
            "article_title": "Article 210",
            "text": "Texte juridique.",
        }
    ]
    store = charger_index_faiss_sans_pickle(
        tmp_path,
        documents,
        EmbeddingsFactices(),
    )

    resultats = store.similarity_search_with_score("question", k=1)
    assert len(resultats) == 1
    assert resultats[0][0].metadata["article_number"] == "210"
    assert resultats[0][0].page_content == "Texte juridique."


def test_charger_index_faiss_refuse_un_nombre_de_vecteurs_incoherent(tmp_path):
    import faiss
    from langchain_core.embeddings import Embeddings
    from src.retrieval.faiss_store import charger_index_faiss_sans_pickle

    class EmbeddingsFactices(Embeddings):
        def embed_documents(self, texts):
            return []

        def embed_query(self, text):
            return [0.0, 0.0]

    index = faiss.IndexFlatL2(2)
    faiss.write_index(index, str(tmp_path / "index.faiss"))
    documents = [
        {
            "chunk_id": "CGI2026_0001",
            "article_number": "210",
            "article_title": "Article 210",
            "text": "Texte juridique.",
        }
    ]

    with pytest.raises(ValueError, match="Index FAISS incohérent"):
        charger_index_faiss_sans_pickle(
            tmp_path,
            documents,
            EmbeddingsFactices(),
        )


def test_construire_base_vectorielle_ecrit_un_index_natif_sans_pickle(
    tmp_path,
    monkeypatch,
):
    import faiss
    import numpy as np
    from src.embeddings import build_vector_store

    input_path = tmp_path / "chunks.jsonl"
    input_path.write_text(
        json.dumps(
            {
                "chunk_id": "CGI2026_0001",
                "article_number": "210",
                "article_title": "Article 210",
                "book": "Livre II",
                "text": "Texte juridique.",
                "source_file": "CGI_2026.pdf",
                "edition_year": 2026,
                "document_type": "cgi_main",
                "source_line_start": 1,
                "source_line_end": 2,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    index = faiss.IndexFlatL2(2)
    index.add(np.asarray([[0.0, 0.0]], dtype="float32"))
    monkeypatch.setattr(build_vector_store, "INPUT_PATH", input_path)
    monkeypatch.setattr(
        build_vector_store,
        "VECTOR_STORE_PATH",
        tmp_path / "vector_store",
    )
    monkeypatch.setattr(
        build_vector_store,
        "HuggingFaceEmbeddings",
        lambda **kwargs: object(),
    )
    monkeypatch.setattr(
        build_vector_store.FAISS,
        "from_documents",
        staticmethod(lambda **kwargs: SimpleNamespace(index=index)),
    )

    build_vector_store.construire_base_vectorielle()

    output_path = tmp_path / "vector_store" / "index.faiss"
    assert output_path.is_file()
    assert faiss.read_index(str(output_path)).ntotal == 1
    assert not (tmp_path / "vector_store" / "index.faiss.tmp").exists()
    assert not (tmp_path / "vector_store" / "index.pkl").exists()


def _client_groq_factice(resultat=None, erreur=None, capture=None):
    def create(**kwargs):
        if capture is not None:
            capture.update(kwargs)
        if erreur is not None:
            raise erreur
        return resultat

    return SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=create)
        )
    )


def _reponse_groq(contenu, finish_reason="stop"):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=contenu),
                finish_reason=finish_reason,
            )
        ]
    )


@pytest.mark.parametrize(
    "reponse",
    (
        SimpleNamespace(choices=[]),
        _reponse_groq(None),
        _reponse_groq("  "),
    ),
)
def test_generation_rejette_une_reponse_groq_vide(monkeypatch, reponse):
    monkeypatch.setattr(
        answer_module,
        "obtenir_client",
        lambda: _client_groq_factice(resultat=reponse),
    )

    rapport = generer_reponse_detaillee(
        "Expliquez l'article 212.",
        [_document_article("212")],
    )

    assert rapport["answer"] == "Le modèle n'a retourné aucun résultat exploitable."


def _erreur_api_groq(status, message):
    request = httpx.Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions",
    )
    response = httpx.Response(
        status,
        request=request,
        json={"error": {"message": message}},
    )
    body = response.json()

    if status == 401:
        return AuthenticationError(
            message,
            response=response,
            body=body,
        )
    if status == 429:
        return RateLimitError(
            message,
            response=response,
            body=body,
        )
    return APIStatusError(
        message,
        response=response,
        body=body,
    )


def test_client_groq_est_ferme_apres_generation(monkeypatch):
    ferme = []
    client = _client_groq_factice(
        resultat=_reponse_groq("Réponse sourcée.")
    )
    client.close = lambda: ferme.append(True)
    monkeypatch.setattr(answer_module, "obtenir_client", lambda: client)

    rapport = generer_reponse_detaillee(
        "Explique l'article 212",
        [_document_article("212")],
    )

    assert rapport["answer"] == "Réponse sourcée."
    assert ferme == [True]


@pytest.mark.parametrize(
    ("status", "answer_fragment", "exception_type"),
    (
        (400, "requête", "APIStatusError"),
        (401, "authentification", "AuthenticationError"),
        (403, "refuse l’accès", "APIStatusError"),
        (404, "introuvable", "APIStatusError"),
        (429, "quota Groq", "RateLimitError"),
        (500, "erreur serveur", "APIStatusError"),
    ),
)
def test_erreurs_http_groq_sont_classees_et_messagees(
    monkeypatch,
    caplog,
    status,
    answer_fragment,
    exception_type,
):
    erreur = _erreur_api_groq(status, "provider error")
    client = _client_groq_factice(erreur=erreur)
    monkeypatch.setattr(answer_module, "obtenir_client", lambda: client)
    caplog.set_level(logging.ERROR, logger=answer_module.LOGGER.name)

    rapport = generer_reponse_detaillee(
        "Expliquez l'article 212.",
        [_document_article("212")],
    )

    assert answer_fragment in rapport["answer"]
    assert rapport["error_details"]["http_status"] == status
    assert rapport["error_details"]["exception_type"] == exception_type
    assert rapport["error_details"]["model"] == answer_module.MODEL_NAME
    assert f"http_status={status}" in caplog.text


def test_erreur_api_groq_non_classee_garde_son_code_http(monkeypatch, caplog):
    erreur = _erreur_api_groq(418, "teapot")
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


def test_erreur_api_groq_sans_statut_est_classee_comme_http_non_classifie(
    monkeypatch,
    caplog,
):
    erreur = APIError(
        "provider error",
        request=httpx.Request(
            "POST",
            "https://api.groq.com/openai/v1/chat/completions",
        ),
        body={"error": "provider error"},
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

    assert rapport["error_details"]["exception_type"] == "APIError"
    assert rapport["error_details"]["http_status"] is None
    assert "erreur HTTP non classifiée" in rapport["answer"]


def test_cle_groq_invalide_est_classee_comme_erreur_authentification(
    monkeypatch,
):
    erreur = _erreur_api_groq(401, "invalid_api_key")
    monkeypatch.setattr(
        answer_module,
        "obtenir_client",
        lambda: _client_groq_factice(erreur=erreur),
    )

    rapport = generer_reponse_detaillee(
        "Expliquez l'article 212.",
        [_document_article("212")],
    )

    assert "authentification auprès de Groq" in rapport["answer"]
    assert rapport["error_details"]["http_status"] == 401


def test_erreur_groq_ne_journalise_pas_les_secrets_fournis(
    monkeypatch,
    caplog,
):
    secret = "gsk_test_fake_secret_key_123456789012345"
    autre_secret = "gsk_another_fake_secret_123456789012345"
    bearer_secret = "bearer_test_secret_123456"
    erreur = _erreur_api_groq(
        429,
        (
            f"Quota exceeded for key {secret}; "
            f"Leaked key {autre_secret}; "
            f"Authorization: Bearer {bearer_secret}; "
            "GROQ_API_KEY=another_secret_value"
        ),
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
    assert "[REDACTED]" in details["message"]
    assert secret not in caplog.text
    assert autre_secret not in caplog.text
    assert bearer_secret not in caplog.text
    assert "another_secret_value" not in caplog.text
    assert secret not in str(details)
    assert autre_secret not in str(details)
    assert bearer_secret not in str(details)
    assert "another_secret_value" not in str(details)


def test_erreur_connexion_groq_est_distincte(monkeypatch, caplog):
    erreur = APIConnectionError(
        message="Connection error",
        request=httpx.Request(
            "POST",
            "https://api.groq.com/openai/v1/chat/completions",
        ),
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

    assert "connexion à Groq" in rapport["answer"]
    assert rapport["error_details"]["exception_type"] == "APIConnectionError"
    assert rapport["error_details"]["http_status"] is None
    assert "Groq request failed" in caplog.text
    assert "http_status=None" in caplog.text


def test_exception_inattendue_est_journalisee_sans_message_brut(
    monkeypatch,
    caplog,
):
    secret = "gsk_unexpected_fake_secret_123456789012345"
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
    resultat = _reponse_groq(texte_reponse)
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


def test_generation_signale_une_reponse_groq_tronquee(monkeypatch):
    reponse = _reponse_groq("Réponse partielle.", finish_reason="length")
    monkeypatch.setattr(
        answer_module,
        "obtenir_client",
        lambda: _client_groq_factice(resultat=reponse),
    )

    rapport = generer_reponse_detaillee(
        "Expliquez l'article 212.",
        [_document_article("212")],
    )

    assert rapport["answer"].startswith("Réponse partielle.")
    assert "limite de génération a été atteinte" in rapport["answer"]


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
    prompt_brut = construire_prompt_systeme(
        articles_autorises=["210", "212"]
    )

    prompt = answer_module.normaliser_texte(prompt_brut)

    instructions_attendues = (
        "pouvoir general de saisie de documents ou de locaux",
        "la demande de copies",
        "ne generalise pas les regles particulieres",
        "huit (8) jours ouvrables",
        "avis de cloture",
        "trente (30) jours suivant l expiration de la periode",
        "huit (8) jours apres reception",
        "observations du contribuable",
        "ne pas confondre avec le delai de production",
        "des documents comptables manquants",
        "au moins quinze (15) jours",
        "cinq (5) jours ouvrables",
        "ne la qualifie pas de complete par defaut",
        "chiffre d affaires declare au compte de produits et charges",
        "cinquante (50) millions de dirhams hors tva",
        "exclusions du decompte legal",
        "article 212-i",
        "duree calendaire totale ne peut pas etre prolongee",
        "article 212-ii",
        "ne pas attribuer",
        "echange oral et contradictoire",
        "conseil de son choix",
        "disposition de renvoi non transmise",
        "procedure de rectification",
    )

    manquantes = [
        instruction
        for instruction in instructions_attendues
        if answer_module.normaliser_texte(instruction) not in prompt
    ]

    assert not manquantes, manquantes

    references = set(
        extraire_references_articles(prompt_brut)
    )

    assert references <= {"210", "212"}

    assert "article 191" not in prompt_brut.casefold()
    assert "article 220" not in prompt_brut.casefold()
    assert "article 221" not in prompt_brut.casefold()


def test_generation_simulee_transmet_le_contexte_et_le_prompt_210_212(monkeypatch):
    documents = _documents_cgi_2026("210", "212")

    question = (
        "Comparez le droit de constatation "
        "et la verification de comptabilite."
    )

    question = (
        question.replace("verification", "v\u00e9rification")
        .replace("comptabilite", "comptabilit\u00e9")
    )

    appels = []

    reponses = [
        "Analyse individuelle fictive du droit de constatation.",
        "Analyse individuelle fictive de la verification.",
        "Synthese comparative fictive des deux analyses.",
    ]

    def create(**kwargs):
        appels.append(kwargs)

        index = len(appels) - 1
        assert index < len(reponses)

        return _reponse_groq(reponses[index])

    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=create)
        )
    )

    monkeypatch.setattr(
        answer_module,
        "obtenir_client",
        lambda: client,
    )

    rapport = generer_reponse_detaillee(
        question,
        [documents["210"], documents["212"]],
    )

    assert rapport["answer"] == reponses[2]
    assert rapport["error_details"] is None
    assert rapport["multi_call_used"] is True
    assert len(appels) == 3

    assert [
        source["article_number"]
        for source in rapport["sources_used"]
    ] == ["210", "212"]

    assert [
        analyse["article_number"]
        for analyse in rapport["article_analyses"]
    ] == ["210", "212"]

    for index, numero in enumerate(("210", "212")):
        appel = appels[index]

        system_prompt = appel["messages"][0]["content"]
        user_prompt = appel["messages"][1]["content"]

        from src.generation.answer_generator import (
            _neutraliser_renvois_individuels,
            _references_non_autorisees,
        )

        texte_original = documents[numero]["text"]

        texte_prepare = _neutraliser_renvois_individuels(
            texte_original, numero
        )

        assert texte_prepare in user_prompt

        assert not _references_non_autorisees(
            texte_prepare, [numero]
        )

        assert documents[numero]["text"] == texte_original

        references = set(
            extraire_references_articles(system_prompt)
        )

        assert references <= {numero}

        assert 0 < appel["max_completion_tokens"] <= (
            answer_module.MAX_SINGLE_ARTICLE_ANALYSIS_TOKENS
        )

    synthese = appels[2]

    system_prompt = synthese["messages"][0]["content"]
    user_prompt = synthese["messages"][1]["content"]

    assert reponses[0] in user_prompt
    assert reponses[1] in user_prompt

    references = set(
        extraire_references_articles(system_prompt)
    )

    assert references <= {"210", "212"}

    assert 0 < synthese["max_completion_tokens"] <= (
        answer_module.MAX_SYNTHESIS_COMPLETION_TOKENS
    )

    for appel in appels:
        assert appel["model"] == answer_module.MODEL_NAME
        assert appel["temperature"] == 0.1

        if "gpt-oss" in appel["model"].lower():
            assert appel["include_reasoning"] is False
            assert "reasoning_format" not in appel

    assert len(rapport["request_metrics"]) == 3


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
    "texte",
    (
        "Quelle est la période de 3 à 5 ans ?",
        "Quels taux varient de 19 à 20 % ?",
        "Que couvrent les exercices de 2024 à 2026 ?",
    ),
)
def test_plages_numeriques_sans_marqueur_ne_sont_pas_des_articles(texte):
    assert extraire_references_articles(texte) == []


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
