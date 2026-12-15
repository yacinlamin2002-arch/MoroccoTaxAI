
from decimal import Decimal
import pandas as pd
import pytest

from src.features.advanced_tools import (
    calculer_ir,
    calculer_is_avance,
    calculer_tva_nette,
    analyser_journal,
    generer_pdf,
)


@pytest.mark.parametrize("revenu, attendu", [
    (0, 0),
    (40000, 0),
    (60000, 2000),
    (80000, 6000),
    (100000, 12000),
    (120000, 18800),
    (180000, 39200),
    (200000, 46600),
])
def test_bareme_ir(revenu, attendu):
    assert calculer_ir(revenu)[0] == Decimal(attendu)


def test_is_normal():
    assert calculer_is_avance(
        500000, 20, 2000000
    ) == (
        Decimal("100000"),
        Decimal("5000"),
        Decimal("100000")
    )


def test_is_deficitaire():
    assert calculer_is_avance(
        -10000, 20, 0
    )[2] == Decimal("3000")


def test_is_exonere_cm():
    assert calculer_is_avance(
        -10000, 20, 0, exonere_cm=True
    )[2] == 0


def test_tva_due():
    assert calculer_tva_nette(
        20000, 12000, 1000
    ) == (7000, 0)


def test_tva_credit():
    assert calculer_tva_nette(
        10000, 15000
    ) == (0, 5000)


def test_journal():
    df = pd.DataFrame({
        "Piece": ["A", "A", "B"],
        "Debit": [100, 0, 50],
        "Credit": [0, 100, 0]
    })

    resultat = analyser_journal(
        df, "Debit", "Credit", "Piece"
    )

    assert resultat["debit"] == 150
    assert resultat["credit"] == 100
    assert list(resultat["desequilibres"].index) == ["B"]


def test_pdf():
    assert generer_pdf(
        ["Rapport de test"]
    ).startswith(b"%PDF")
