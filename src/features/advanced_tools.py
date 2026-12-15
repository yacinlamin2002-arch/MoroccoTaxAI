
import io
from decimal import Decimal, ROUND_HALF_UP
from xml.sax.saxutils import escape

import pandas as pd
import plotly.express as px
import streamlit as st

from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer
)
from reportlab.lib.styles import getSampleStyleSheet


D = Decimal

BAREME_IR = [
    (40000, 0),
    (60000, 10),
    (80000, 20),
    (100000, 30),
    (180000, 34),
    (None, 37),
]


def nombre(valeur):
    resultat = D(str(valeur))

    if not resultat.is_finite():
        raise ValueError("Nombre invalide.")

    return resultat


def arrondir(valeur):
    return valeur.quantize(
        D("0.01"), rounding=ROUND_HALF_UP
    )


def dh(valeur):
    return f"{valeur:,.2f}".replace(",", " ") + " DH"


def calculer_ir(revenu):
    revenu = max(D("0"), nombre(revenu))
    precedent = D("0")
    total = D("0")
    details = []

    for plafond, taux in BAREME_IR:
        limite = revenu if plafond is None else D(plafond)
        base = max(
            D("0"), min(revenu, limite) - precedent
        )

        impot = base * D(taux) / 100
        total += impot

        details.append({
            "Tranche": f"{precedent} - {plafond or 'Plus'}",
            "Base imposable": float(base),
            "Taux (%)": taux,
            "IR": float(arrondir(impot)),
        })

        if plafond is None:
            break

        precedent = D(plafond)

    return arrondir(total), details


def calculer_is_avance(
    benefice, taux, base_cm,
    taux_cm=0.25, exonere_cm=False
):
    benefice = nombre(benefice)
    taux = nombre(taux)
    base_cm = nombre(base_cm)
    taux_cm = nombre(taux_cm)

    if taux not in {D("20"), D("35"), D("40")}:
        raise ValueError("Taux IS non pris en charge.")

    if base_cm < 0:
        raise ValueError("Base CM negative.")

    if taux_cm not in {D("0.25"), D("0.15")}:
        raise ValueError("Taux CM non pris en charge.")

    is_brut = arrondir(
        max(D("0"), benefice) * taux / 100
    )

    cm = D("0")

    if not exonere_cm:
        cm = arrondir(
            max(D("3000"), base_cm * taux_cm / 100)
        )

    return is_brut, cm, max(is_brut, cm)


def calculer_tva_nette(
    collectee, deductible, credit_anterieur=0
):
    valeurs = [
        nombre(collectee),
        nombre(deductible),
        nombre(credit_anterieur),
    ]

    if any(v < 0 for v in valeurs):
        raise ValueError("Montant negatif.")

    solde = arrondir(
        valeurs[0] - valeurs[1] - valeurs[2]
    )

    return max(D("0"), solde), max(D("0"), -solde)


def afficher_ir():
    st.subheader("Impot sur le revenu")

    revenu = st.number_input(
        "Revenu net imposable annuel (DH)",
        min_value=0.0,
        value=120000.0,
        step=1000.0,
        key="ir_revenu"
    )

    impot, details = calculer_ir(revenu)

    a, b, c = st.columns(3)

    a.metric("IR annuel brut", dh(impot))
    b.metric("Equivalent mensuel", dh(impot / 12))
    c.metric(
        "Taux moyen",
        f"{float(impot) / revenu * 100:.2f}%"
        if revenu else "0%"
    )

    tableau = pd.DataFrame(details)

    st.dataframe(tableau, hide_index=True)

    figure = px.bar(
        tableau,
        x="Tranche",
        y="IR",
        title="Impot par tranche",
        text_auto=".2f"
    )

    st.plotly_chart(figure, width="stretch")

    st.info("Reference : CGI 2026, article 73-I.")

    st.caption(
        "IR brut selon le bareme general. "
        "Hors reductions, credits et regimes specifiques. "
        "Le revenu saisi doit deja etre net imposable."
    )


def afficher_is_avance():
    st.subheader("Impot sur les societes")

    benefice = st.number_input(
        "Resultat fiscal imposable (DH)",
        value=500000.0,
        step=10000.0,
        key="is_av_benefice"
    )

    regime = st.selectbox(
        "Regime fiscal applicable, a confirmer",
        [
            "Taux normal applicable : 20%",
            "Taux de 35% applicable",
            "Etablissements vises au taux de 40%",
        ]
    )

    taux = [20, 35, 40][[
        "Taux normal applicable : 20%",
        "Taux de 35% applicable",
        "Etablissements vises au taux de 40%",
    ].index(regime)]

    if taux == 20 and benefice >= 100000000:
        st.warning(
            "Verifier les conditions d'exclusion du taux de 35%."
        )

    if taux == 35 and benefice < 100000000:
        st.warning(
            "Verifier la regle des trois exercices "
            "consecutifs et ses exceptions."
        )

    base_cm = st.number_input(
        "Base legale de cotisation minimale (DH HT)",
        min_value=0.0,
        value=2000000.0,
        step=10000.0
    )

    taux_cm = st.selectbox(
        "Taux CM applicable a la base saisie (%)",
        [0.25, 0.15]
    )

    exonere = st.checkbox(
        "Exoneration de CM juridiquement confirmee"
    )

    confirme = st.checkbox(
        "Je confirme le regime IS et les conditions "
        "de cotisation minimale selectionnes."
    )

    if not confirme:
        st.info("Confirmez les hypotheses pour calculer.")
        return

    brut, cm, total = calculer_is_avance(
        benefice, taux, base_cm, taux_cm, exonere
    )

    a, b, c = st.columns(3)

    a.metric("IS brut", dh(brut))
    b.metric("Cotisation minimale", dh(cm))
    c.metric("Imposition indicative", dh(total))

    st.info("References : CGI 2026, articles 19 et 144.")

    st.caption(
        "Cas simplifie avec une base CM homogene. "
        "Hors acomptes, credits, retenues, bases mixtes, "
        "regimes forfaitaires et situations particulieres."
    )


def afficher_tva_nette():
    st.subheader("Liquidation indicative de TVA")

    collectee = st.number_input(
        "TVA exigible de la periode",
        min_value=0.0,
        value=20000.0
    )

    deductible = st.number_input(
        "TVA deductible eligible",
        min_value=0.0,
        value=12000.0
    )

    credit = st.number_input(
        "Credit de TVA anterieur imputable",
        min_value=0.0,
        value=0.0
    )

    due, report = calculer_tva_nette(
        collectee, deductible, credit
    )

    a, b = st.columns(2)

    a.metric("TVA a reverser", dh(due))
    b.metric("Credit indicatif a reporter", dh(report))

    st.info(
        "References : CGI 2026, articles 96, 99, 101 et 104."
    )

    st.caption(
        "Les montants saisis doivent respecter "
        "les regles d'exigibilite et de deduction. "
        "Le prorata et les regularisations ne sont pas automatises."
    )


def afficher_simulateurs_avances():
    st.title("Simulateurs fiscaux avances")

    ir, is_tab, tva = st.tabs([
        "IR progressif",
        "IS et cotisation minimale",
        "TVA nette"
    ])

    with ir:
        afficher_ir()

    with is_tab:
        afficher_is_avance()

    with tva:
        afficher_tva_nette()


def analyser_journal(df, debit, credit, piece):
    d = pd.to_numeric(df[debit], errors="coerce")
    c = pd.to_numeric(df[credit], errors="coerce")

    import numpy as np

    invalides = (
        d.isna() | c.isna()
        | ~np.isfinite(d) | ~np.isfinite(c)
    )

    d = d.where(np.isfinite(d))
    c = c.where(np.isfinite(c))

    negatifs = (d < 0) | (c < 0)
    doubles = df.duplicated(keep=False)

    pieces = df[piece].astype("string").str.strip()

    pieces_vides = (
        pieces.isna() | pieces.eq("").fillna(False)
    )

    zero = (d == 0) & (c == 0)

    valides = ~(invalides | pieces_vides)

    mouvements = pd.DataFrame({
        "Piece": pieces[valides],
        "Debit": d[valides],
        "Credit": c[valides],
    })

    # A piece number must identify one accounting entry.
    soldes = mouvements.groupby("Piece")[
        ["Debit", "Credit"]
    ].sum()

    soldes["Ecart"] = (
        soldes["Debit"] - soldes["Credit"]
    )

    desequilibres = soldes[
        soldes["Ecart"].abs() > 0.01
    ]

    anomalies = pd.DataFrame({
        "Montant invalide": invalides,
        "Montant negatif": negatifs,
        "Doublon potentiel": doubles,
        "Piece manquante": pieces_vides,
        "Mouvement nul": zero,
    }).fillna(False)

    return {
        "lignes": len(df),
        "debit": float(d.sum()),
        "credit": float(c.sum()),
        "anomalies": anomalies,
        "desequilibres": desequilibres,
        "invalides": int(invalides.sum()),
    }


def generer_pdf(rapport):
    buffer = io.BytesIO()

    document = SimpleDocTemplate(buffer)
    styles = getSampleStyleSheet()

    contenu = [
        Paragraph(
            "MoroccoTaxAI - Rapport de diagnostic",
            styles["Title"]
        ),
        Spacer(1, 16),
        Paragraph(
            "Analyse preliminaire non certifiee",
            styles["Heading2"]
        ),
    ]

    for ligne in rapport:
        contenu.append(
            Paragraph(
                escape(str(ligne)),
                styles["BodyText"]
            )
        )
        contenu.append(Spacer(1, 7))

    document.build(contenu)

    return buffer.getvalue()


def afficher_analyse_comptable():
    st.title("Analyse intelligente des journaux comptables")

    st.caption(
        "Controle automatise local, sans transmission "
        "des fichiers comptables a Groq."
    )

    exemple = (
        "Piece,Compte,Debit,Credit\n"
        "P001,3421,1200,0\n"
        "P001,7111,0,1000\n"
        "P001,4455,0,200\n"
        "P002,5141,500,0\n"
    )

    st.download_button(
        "Telecharger un journal exemple",
        exemple,
        "journal_exemple.csv",
        "text/csv"
    )

    fichier = st.file_uploader(
        "Importer un journal comptable",
        type=["xlsx", "csv"]
    )

    if fichier is None:
        return

    if fichier.size > 10 * 1024 * 1024:
        st.error("Taille maximale : 10 Mo.")
        return

    try:
        if fichier.name.lower().endswith(".xlsx"):
            df = pd.read_excel(
                fichier, engine="openpyxl"
            )
        else:
            df = pd.read_csv(
                fichier, sep=None, engine="python"
            )
    except Exception:
        st.error("Impossible de lire le fichier.")
        return

    if df.empty or len(df.columns) < 3:
        st.warning("Journal vide ou colonnes insuffisantes.")
        return

    if len(df) > 100000:
        st.error("Limite : 100 000 lignes.")
        return

    st.dataframe(df.head(100), hide_index=True)

    colonnes = list(df.columns)

    def choisir(nom, defaut):
        index = next(
            (
                i for i, c in enumerate(colonnes)
                if str(c).casefold() == defaut.casefold()
            ),
            0
        )

        return st.selectbox(nom, colonnes, index=index)

    debit = choisir("Colonne Debit", "Debit")
    credit = choisir("Colonne Credit", "Credit")
    piece = choisir("Identifiant unique de l'ecriture", "Piece")

    if len({debit, credit, piece}) != 3:
        st.warning("Selectionnez trois colonnes distinctes.")
        return

    st.caption(
        "Les montants doivent etre numeriques. "
        "Utilisez un identifiant unique par ecriture, "
        "pas un numero de piece reutilise."
    )

    resultat = analyser_journal(
        df, debit, credit, piece
    )

    anomalies = resultat["anomalies"]
    comptes = anomalies.sum()
    masque = anomalies.any(axis=1)

    a, b, c = st.columns(3)

    a.metric("Lignes analysees", len(df))
    b.metric("Lignes a verifier", int(masque.sum()))
    c.metric(
        "Ecritures potentiellement desequilibrees",
        len(resultat["desequilibres"])
    )

    if resultat["invalides"]:
        st.warning(
            "Des montants invalides ont ete exclus des totaux. "
            "Les resultats sont partiels."
        )

    st.metric(
        "Ecart global debit-credit",
        dh(resultat["debit"] - resultat["credit"])
    )

    graphique = pd.DataFrame({
        "Controle": comptes.index,
        "Nombre": comptes.values
    })

    st.plotly_chart(
        px.bar(
            graphique,
            x="Controle",
            y="Nombre",
            title="Points de vigilance comptable"
        ),
        width="stretch"
    )

    st.subheader("Lignes a examiner")

    st.dataframe(
        pd.concat(
            [df.add_prefix("Source : "), anomalies],
            axis=1
        ).loc[masque],
        hide_index=True
    )

    st.subheader("Desequilibres par ecriture")
    st.dataframe(resultat["desequilibres"])

    rapport = [
        "Nombre de lignes : " + str(len(df)),
        "Total debit exploitable : " + dh(resultat["debit"]),
        "Total credit exploitable : " + dh(resultat["credit"]),
        "Montants invalides : " + str(resultat["invalides"]),
        "Lignes a verifier : " + str(int(masque.sum())),
        "Ecritures potentiellement desequilibrees : "
        + str(len(resultat["desequilibres"])),
        "",
        "DETAIL DES CONTROLES",
    ]

    for nom, total in comptes.items():
        rapport.append(f"{nom} : {total}")

    rapport.extend([
        "",
        "RECOMMANDATIONS",
        "Verifier les justificatifs des doublons potentiels.",
        "Completer les identifiants manquants.",
        "Corriger ou justifier les montants atypiques.",
        "Rapprocher les debits et credits par ecriture.",
        "",
        "LIMITES",
        "Ces alertes ne prouvent pas une irregularite fiscale.",
        "Les ecritures incompletes peuvent fausser les soldes.",
        "Aucun controle de conformite fiscale exhaustif.",
    ])

    st.download_button(
        "Exporter le rapport PDF",
        data=generer_pdf(rapport),
        file_name="MoroccoTaxAI_Rapport_Audit.pdf",
        mime="application/pdf"
    )

    st.download_button(
        "Exporter les anomalies CSV",
        data=pd.concat(
            [df.add_prefix("Source : "), anomalies],
            axis=1
        ).loc[masque].to_csv(index=False).encode("utf-8-sig"),
        file_name="MoroccoTaxAI_Anomalies.csv",
        mime="text/csv"
    )
