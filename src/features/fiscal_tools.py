
import json
import unicodedata
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data/processed/cgi_chunks.jsonl"


def normaliser(texte):
    return "".join(
        c for c in unicodedata.normalize(
            "NFKD", str(texte).casefold()
        )
        if not unicodedata.combining(c)
    )


@st.cache_data(show_spinner=False)
def charger_cgi(version):
    articles = []

    with CORPUS.open(encoding="utf-8") as fichier:
        for ligne in fichier:
            if not ligne.strip():
                continue

            article = json.loads(ligne)

            if (
                str(article.get("edition_year")) == "2026"
                and article.get("source_file") == "CGI_2026.pdf"
            ):
                articles.append(article)

    return articles


def obtenir_cgi():
    return charger_cgi(CORPUS.stat().st_mtime_ns)


def montant(valeur):
    return f"{valeur:,.2f}".replace(",", " ") + " DH"


def arrondir(valeur):
    return valeur.quantize(
        Decimal("0.01"),
        rounding=ROUND_HALF_UP
    )


def calculer_tva(base, taux):
    base = Decimal(str(base))
    taux = Decimal(str(taux))

    if base < 0 or not 0 <= taux <= 100:
        raise ValueError("Montant ou taux invalide.")

    taxe = arrondir(base * taux / 100)

    return taxe, arrondir(base + taxe)


def calculer_is(benefice, taux):
    benefice = Decimal(str(benefice))
    taux = Decimal(str(taux))

    if not 0 <= taux <= 100:
        raise ValueError("Taux invalide.")

    return arrondir(max(benefice, Decimal("0")) * taux / 100)


def afficher_dashboard():
    st.title("Tableau de bord fiscal")
    st.caption("MoroccoTaxAI 2.0")

    articles = obtenir_cgi()

    a, b, c, d = st.columns(4)

    a.metric("Blocs documentaires", len(articles))
    b.metric("Edition CGI", "2026")
    c.metric("Recherche", "Hybride")
    d.metric("Fournisseur IA", "Groq")

    st.divider()

    st.subheader("Services disponibles")

    gauche, droite = st.columns(2)

    with gauche:
        st.info(
            "**Assistant IA**\n\n"
            "Questions fiscales et recherche documentaire."
        )
        st.info(
            "**Explorateur CGI**\n\n"
            "Consultation directe des articles juridiques."
        )

    with droite:
        st.info(
            "**Simulateurs fiscaux**\n\n"
            "Calculs indicatifs de TVA et IS."
        )
        st.info(
            "**Audit fiscal**\n\n"
            "Diagnostic preliminaire des points de vigilance."
        )

    st.caption(
        "Les outils ne remplacent pas une validation fiscale professionnelle."
    )


def afficher_explorateur():
    st.title("Explorateur du CGI 2026")

    articles = obtenir_cgi()

    recherche = st.text_input(
        "Numero, titre ou mot-cle",
        placeholder="Exemple : 212, TVA, verification"
    )

    terme = normaliser(recherche.strip())

    resultats = []

    for article in articles:
        numero = str(article.get("article_number", ""))
        titre = article.get("article_title", "")
        texte = article.get("text", "")

        if terme.isdigit():
            correspondance = numero == terme
        else:
            correspondance = terme in normaliser(
                f"{numero} {titre} {texte}"
            )

        if correspondance:
            resultats.append(article)

    st.caption(f"{len(resultats)} blocs trouves")

    if not resultats:
        st.warning("Aucun article correspondant.")
        return

    index = st.selectbox(
        "Choisir un article",
        options=list(range(len(resultats))),
        format_func=lambda i: (
            f"Article {resultats[i].get('article_number', '')}"
            f" - {resultats[i].get('article_title', '')}"
        )
    )

    article = resultats[index]
    texte = article.get("text", "")

    st.caption("Source : CGI_2026.pdf - Edition 2026")
    st.markdown(texte)

    st.download_button(
        "Telecharger le texte",
        data=texte,
        file_name=(
            f"CGI2026_Article_"
            f"{article.get('article_number', '')}.txt"
        ),
        mime="text/plain"
    )


def afficher_simulateurs():
    st.title("Simulateurs fiscaux")

    st.warning(
        "Calculs indicatifs a taux saisi manuellement. "
        "Verifiez le taux et les conditions dans le CGI."
    )

    tva, is_tab = st.tabs(["TVA", "IS"])

    with tva:
        base = st.number_input(
            "Montant hors taxe (DH)",
            min_value=0.0,
            value=10000.0,
            step=100.0
        )

        taux = st.number_input(
            "Taux de TVA (%)",
            min_value=0.0,
            max_value=100.0,
            value=20.0,
            key="taux_tva"
        )

        taxe, ttc = calculer_tva(base, taux)

        a, b, c = st.columns(3)

        a.metric("Montant HT", montant(base))
        b.metric("TVA", montant(taxe))
        c.metric("Montant TTC", montant(ttc))

        st.latex(r"TVA = HT \times \frac{Taux}{100}")

        st.caption(
            "TVA sur une operation uniquement. "
            "Ne calcule pas la TVA nette a reverser."
        )

    with is_tab:
        benefice = st.number_input(
            "Resultat fiscal imposable (DH)",
            value=100000.0,
            step=1000.0
        )

        taux_is = st.number_input(
            "Taux IS applicable (%)",
            min_value=0.0,
            max_value=100.0,
            value=20.0,
            key="taux_is"
        )

        impot = calculer_is(benefice, taux_is)

        a, b = st.columns(2)

        a.metric("IS brut indicatif", montant(impot))
        b.metric(
            "Resultat fiscal apres IS brut",
            montant(Decimal(str(benefice)) - impot)
        )

        st.latex(
            r"IS_{brut} = \max(0, ResultatFiscal)"
            r"\times \frac{Taux}{100}"
        )

        st.caption(
            "Hors cotisation minimale, credits d'impot, "
            "acomptes, regimes particuliers et regularisations."
        )


def afficher_audit():
    st.title("Diagnostic d'audit fiscal")

    st.caption(
        "Questionnaire preliminaire de controle interne fiscal."
    )

    controles = [
        ("Declarations fiscales deposees dans les delais",
         "Verifier les echeances et preuves de depot."),
        ("Factures et pieces justificatives disponibles",
         "Controler la documentation des operations."),
        ("Rapprochement comptabilite et declarations TVA",
         "Analyser les ecarts entre comptabilite et declarations."),
        ("Resultat fiscal rapproche du resultat comptable",
         "Verifier les reintegrations et deductions fiscales."),
        ("Documents comptables correctement conserves",
         "Examiner les procedures d'archivage."),
        ("Operations avec parties liees documentees",
         "Examiner les justificatifs des transactions concernees."),
        ("Paiements fiscaux rapproches des declarations",
         "Controler les preuves de paiement."),
        ("Anomalies fiscales identifiees et suivies",
         "Mettre en place un plan de correction.")
    ]

    with st.form("diagnostic_fiscal"):
        reponses = []

        for i, (question, recommandation) in enumerate(controles):
            reponse = st.radio(
                question,
                ["Non evalue", "Conforme", "A verifier"],
                horizontal=True,
                key=f"audit_{i}"
            )

            reponses.append(reponse)

        soumis = st.form_submit_button(
            "Generer le diagnostic",
            type="primary"
        )

    if soumis:
        st.session_state["audit_resultats"] = reponses

    resultats = st.session_state.get("audit_resultats")

    if resultats is None:
        return

    conformes = resultats.count("Conforme")
    risques = resultats.count("A verifier")
    inconnus = resultats.count("Non evalue")

    a, b, c = st.columns(3)

    a.metric("Conformes declares", conformes)
    b.metric("Points a verifier", risques)
    c.metric("Non evalues", inconnus)

    st.progress(conformes / len(controles))

    rapport = [
        "MOROCCOTAXAI - DIAGNOSTIC PRELIMINAIRE",
        "",
        "Autoevaluation non certifiee.",
        ""
    ]

    for (question, recommandation), reponse in zip(
        controles, resultats
    ):
        rapport.append(f"{question} : {reponse}")

        if reponse != "Conforme":
            st.warning(f"{question} : {recommandation}")
            rapport.append(recommandation)

        rapport.append("")

    st.download_button(
        "Telecharger le rapport de diagnostic",
        data="\n".join(rapport),
        file_name="diagnostic_fiscal.txt",
        mime="text/plain"
    )

    st.caption(
        "Ce questionnaire ne constitue ni un audit certifie "
        "ni une mesure statistique du risque fiscal."
    )
