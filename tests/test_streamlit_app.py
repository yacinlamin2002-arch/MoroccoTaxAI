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
