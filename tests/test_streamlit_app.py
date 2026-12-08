from pathlib import Path


def test_streamlit_app_initial_state(monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path, default_timeout=30).run()

    assert not app.exception
    assert app.title[0].value == "MoroccoTaxAI"


def test_app_charge_la_cle_dotenv_si_la_variable_processus_est_vide(
    tmp_path,
    monkeypatch,
):
    env_file = tmp_path / "test.env"
    env_file.write_text(
        "GROQ_API_KEY=fake-test-groq-key\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("GROQ_API_KEY", "")

    import src.generation.answer_generator as generation
    import src.retrieval.hybrid_search as retrieval
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(generation, "DOTENV_PATH", env_file)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    retrieval_calls = []
    monkeypatch.setattr(retrieval, "charger_systeme", lambda: ([], None, None))
    monkeypatch.setattr(
        retrieval,
        "rechercher_hybride",
        lambda question, *_: retrieval_calls.append(question) or [],
    )

    st.cache_resource.clear()
    try:
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(app_path, default_timeout=30).run()
        app.text_area[0].set_value("Question de test")
        next(
            bouton for bouton in app.button
            if bouton.label == "Générer la réponse"
        ).click().run()

        assert not app.exception
        assert retrieval_calls == ["Question de test"]
        assert (
            generation.charger_configuration_groq()[0]
            == "fake-test-groq-key"
        )
    finally:
        st.cache_resource.clear()


def test_duplicate_history_questions_have_unique_keys(monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path, default_timeout=30).run()
    question = "Repeated history question"

    app.session_state["chat_history"] = [question, question]
    app.run()

    assert not app.exception
    assert app.session_state["chat_history"] == [question, question]
    history_buttons = [
        app.button(key="history_0"),
        app.button(key="history_1"),
    ]
    assert [button.key for button in history_buttons] == [
        "history_0",
        "history_1",
    ]
    assert [button.label for button in history_buttons] == [question, question]

    history_buttons[1].click().run()

    assert not app.exception
    assert app.session_state["messages"][0]["content"] == question
    assert app.session_state["chat_history"] == [question, question, question]


def test_app_affiche_erreur_si_la_recherche_documentaire_echoue(monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-used")

    import src.retrieval.hybrid_search as retrieval
    from streamlit.testing.v1 import AppTest

    def charger_systeme_en_erreur():
        raise RuntimeError("index absent")

    monkeypatch.setattr(
        retrieval,
        "charger_systeme",
        charger_systeme_en_erreur,
    )
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path, default_timeout=30).run()

    app.text_area[0].set_value("Question de test")
    next(
        bouton for bouton in app.button
        if bouton.label == "Générer la réponse"
    ).click().run()

    assert not app.exception
    assert any(
        "La base documentaire n'a pas pu être chargée" in element.value
        for element in app.error
    )


def test_app_affiche_les_erreurs_groq_comme_alertes(monkeypatch):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-used")

    import src.generation.answer_generator as generation
    import src.retrieval.hybrid_search as retrieval
    from streamlit.testing.v1 import AppTest

    metadata = {
        "article_number": "212",
        "article_title": "Article de test",
        "sources": ["BM25"],
        "normal_sources": ["BM25"],
        "source_file": "CGI_2026.pdf",
        "edition_year": 2026,
    }
    documents = [{
        "document": {"text": "Contenu de test", "metadata": metadata},
        "rrf_score": 0.1,
    }]
    rapport = {
        "answer": "L’authentification auprès de Groq a échoué.",
        "sources_used": [{
            "article_number": "212",
            "article_title": "Article de test",
            "metadata": metadata,
            "text": "Contenu de test",
        }],
        "sources_excluded": [],
        "missing_required_articles": [],
        "error_details": {"http_status": 401},
    }

    monkeypatch.setattr(retrieval, "charger_systeme", lambda: ([], None, None))
    monkeypatch.setattr(retrieval, "rechercher_hybride", lambda *args: documents)
    monkeypatch.setattr(
        generation,
        "generer_reponse_detaillee",
        lambda *args: rapport,
    )

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path, default_timeout=30).run()
    app.text_area[0].set_value("Question de test")
    next(
        bouton for bouton in app.button
        if bouton.label == "Générer la réponse"
    ).click().run()

    assert not app.exception
    assert any(
        "authentification auprès de Groq" in element.value
        for element in app.error
    )
