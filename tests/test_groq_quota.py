
from types import SimpleNamespace

import pytest

from src.generation.answer_generator import (
    _delai_retry_groq,
    _categorie_erreur_groq,
    _message_utilisateur_erreur_groq,
)
from src.generation.rate_limiter import QuotaLocalError


def erreur(code=429, valeur=None):
    headers = {}

    if valeur is not None:
        headers["retry-after"] = valeur

    return SimpleNamespace(
        status_code=code,
        response=SimpleNamespace(headers=headers),
    )


def test_retry_after_valide():
    assert _delai_retry_groq(erreur(valeur="12")) == 12


def test_retry_after_decimal():
    assert _delai_retry_groq(erreur(valeur="2.5")) == 2.5


def test_retry_after_absent():
    assert _delai_retry_groq(erreur()) is None


@pytest.mark.parametrize(
    "valeur",
    ["abc", "-5", "nan", "inf"],
)
def test_retry_after_invalide(valeur):
    assert _delai_retry_groq(erreur(valeur=valeur)) is None


def test_pas_de_relance_413():
    assert _delai_retry_groq(
        erreur(code=413, valeur="10")
    ) is None


def test_quota_local_categorie():
    assert _categorie_erreur_groq(
        QuotaLocalError("Quota atteint")
    ) == "local_quota"


def test_quota_local_message():
    message = _message_utilisateur_erreur_groq(
        "local_quota", None
    )
    assert "Groq" in message
    assert "limite locale" in message
