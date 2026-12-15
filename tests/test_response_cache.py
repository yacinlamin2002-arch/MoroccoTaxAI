
from src.features.response_cache import (
    TTL,
    MAX_ENTRIES,
    lire_cache,
    enregistrer_cache,
)


def resultat_valide():
    return {
        "answer": "Le taux normal est de 20 %.",
        "sources_used": [{"article_number": "19"}],
        "missing_required_articles": [],
        "error_details": None,
    }


def test_cache_reponse_valide():
    cache = {}
    resultat = resultat_valide()

    assert enregistrer_cache(cache, "q1", resultat, [])
    assert lire_cache(cache, "q1")["resultat"] == resultat


def test_cache_erreur_429():
    cache = {}
    resultat = resultat_valide()
    resultat["error_details"] = {"type": "rate_limit"}

    assert not enregistrer_cache(cache, "q1", resultat, [])
    assert lire_cache(cache, "q1") is None


def test_cache_sans_source():
    cache = {}
    resultat = resultat_valide()
    resultat["sources_used"] = []

    assert not enregistrer_cache(cache, "q1", resultat, [])


def test_cache_article_manquant():
    cache = {}
    resultat = resultat_valide()
    resultat["missing_required_articles"] = ["212"]

    assert not enregistrer_cache(cache, "q1", resultat, [])


def test_cache_expiration():
    cache = {}

    enregistrer_cache(
        cache, "q1", resultat_valide(), [], maintenant=100
    )

    assert lire_cache(cache, "q1", maintenant=101)
    assert lire_cache(cache, "q1", maintenant=100 + TTL) is None


def test_cache_capacite():
    cache = {}

    for i in range(MAX_ENTRIES + 1):
        enregistrer_cache(
            cache,
            str(i),
            resultat_valide(),
            [],
            maintenant=i,
        )

    assert len(cache) == MAX_ENTRIES
    assert "0" not in cache


def test_cache_isolation():
    cache = {}
    resultat = resultat_valide()

    enregistrer_cache(cache, "q1", resultat, [])

    copie = lire_cache(cache, "q1")
    copie["resultat"]["answer"] = "Modification"

    assert lire_cache(cache, "q1")["resultat"] == resultat
