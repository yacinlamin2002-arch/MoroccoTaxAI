import logging
import uuid

import streamlit as st

from src.generation.answer_generator import (
    charger_configuration_groq,
    generer_reponse_detaillee,
)
from src.retrieval.hybrid_search import charger_systeme, rechercher_hybride


st.set_page_config(
    page_title="MoroccoTaxAI",
    page_icon="⚖",
    layout="wide",
)

from src.features.ui_style import (
    appliquer_style,
    afficher_marque,
    afficher_banniere_assistant,
)

LOGGER = logging.getLogger(__name__)

appliquer_style()
afficher_marque()


@st.cache_resource(show_spinner=False)
def charger_rag():
    return charger_systeme()


from src.features.conversation_export import (
    extraire_sources_export,
    generer_pdf_conversation,
)


def initialiser_historique():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


def afficher_sources_recuperees(documents):
    if not documents:
        return

    with st.expander(f"Articles récupérés par la recherche ({len(documents)})"):
        for rang, resultat in enumerate(documents, start=1):
            contenu = resultat["document"]
            metadata = contenu["metadata"]
            st.markdown(
                f"**{rang}. Article {metadata.get('article_number', 'Non identifié')}** — "
                f"{metadata.get('article_title', '')}"
            )
            sources = metadata.get("sources", [])
            sources_normales = metadata.get(
                "normal_sources",
                [source for source in sources if source in {"BM25", "FAISS"}],
            )
            concepts = metadata.get("concept_matches", [])

            if sources_normales:
                origine = f"Recherche normale : {', '.join(sources_normales)}"
                if concepts:
                    origine += " • priorisé par concept : " + ", ".join(
                        concept.replace("_", " ") for concept in concepts
                    )
            elif "NUMERO_ARTICLE" in sources:
                origine = "Ajout par référence explicite au numéro d'article"
            elif concepts and metadata.get("concept_added"):
                origine = (
                    "Ajout conceptuel • absent des résultats BM25/FAISS "
                    "transmis à la fusion"
                )
            else:
                origine = "Origine de récupération non précisée"

            details = [origine]
            if metadata.get("normal_rrf_rank") is not None:
                details.append(
                    f"rang RRF normal {metadata['normal_rrf_rank']}"
                )
                details.append(f"RRF {resultat['rrf_score']:.6f}")
            if metadata.get("bm25_score") is not None:
                details.append(
                    f"BM25 {metadata['bm25_score']:.3f} "
                    f"(rang {metadata['bm25_rank']})"
                )
            if metadata.get("faiss_distance") is not None:
                details.append(
                    f"distance FAISS {metadata['faiss_distance']:.4f} "
                    f"(rang {metadata['faiss_rank']})"
                )
            details.extend([
                metadata.get("source_file", "source inconnue"),
                f"édition {metadata.get('edition_year', 'inconnue')}",
            ])
            st.caption(" • ".join(details))


def afficher_sources_transmises(sources):
    st.subheader(f"Articles transmis au modèle ({len(sources)})")
    for rang, source in enumerate(sources, start=1):
        metadata = source["metadata"]
        numero = metadata.get("article_number", "Non identifié")
        titre = metadata.get("article_title", "")

        with st.expander(f"Article {numero} — {titre}", expanded=False):
            st.caption(
                f"{metadata.get('edition_year', 2026)} • "
                f"{metadata.get('source_file', 'CGI_2026.pdf')} • "
                f"Source {rang}"
            )
            st.markdown(source["text"])


def afficher_sources_ecartees(sources):
    if not sources:
        return

    with st.expander(f"Articles écartés ({len(sources)})"):
        for source in sources:
            st.markdown(
                f"**Article {source.get('article_number', 'Non identifié')}** — "
                f"{source.get('article_title', '')}"
            )
            st.caption(source["reason"])


from src.features.response_cache import (
    cle_cache,
    lire_cache,
    enregistrer_cache,
)


def traiter_question(question):
    question = question.strip()
    if not question:
        return

    st.session_state.messages.append(
        {"id": uuid.uuid4().hex, "role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        documents = []
        resultat_generation = {
            "answer": "",
            "sources_used": [],
            "sources_excluded": [],
        }

        api_key, modele = charger_configuration_groq()

        cache = st.session_state.setdefault("response_cache", {})
        cle = None
        entree_cache = None

        try:
            cle = cle_cache(question, modele)
            entree_cache = lire_cache(cache, cle)
        except OSError:
            LOGGER.warning("Cache documentaire indisponible.")

        if entree_cache is not None:
            resultat_generation = entree_cache["resultat"]
            documents = entree_cache["documents"]

            st.caption("Reponse retrouvee dans le cache de session.")
            st.markdown(resultat_generation["answer"])

        elif not api_key:
            resultat_generation["answer"] = (
                "La clé GROQ_API_KEY n'est pas configurée. "
                "Ajoutez-la dans le fichier .env."
            )
            st.error(resultat_generation["answer"])
        else:
            with st.status("Recherche documentaire...", expanded=False) as status:
                try:
                    articles, bm25, vector_store = charger_rag()
                    documents = rechercher_hybride(
                        question,
                        articles,
                        bm25,
                        vector_store,
                    )
                    status.update(
                        label=f"{len(documents)} sources retrouvées",
                        state="complete",
                    )
                except Exception:
                    LOGGER.exception(
                        "Échec du chargement documentaire ou de la recherche hybride."
                    )
                    documents = []
                    status.update(
                        label="Échec du chargement documentaire",
                        state="error",
                    )
                    resultat_generation["answer"] = (
                        "La base documentaire n'a pas pu être chargée. "
                        "Vérifiez les fichiers CGI, FAISS et la configuration."
                    )
                    st.error(resultat_generation["answer"])

            if documents:
                resultat_generation = generer_reponse_detaillee(
                    question,
                    documents,
                )
                reponse = resultat_generation["answer"]
                if (
                    resultat_generation["missing_required_articles"]
                    or resultat_generation.get("error_details")
                ):
                    st.error(reponse)
                elif not resultat_generation["sources_used"]:
                    st.warning(reponse)
                else:
                    st.markdown(reponse)

                    if cle is not None:
                        enregistrer_cache(
                            cache,
                            cle,
                            resultat_generation,
                            documents,
                        )

            elif not resultat_generation["answer"]:
                resultat_generation["answer"] = (
                    "Aucune source juridique pertinente n'a été retrouvée."
                )
                st.warning(resultat_generation["answer"])

        afficher_sources_recuperees(documents)
        if resultat_generation["sources_used"]:
            afficher_sources_transmises(resultat_generation["sources_used"])
        else:
            st.info("Aucun article n'a été transmis au modèle.")
        afficher_sources_ecartees(resultat_generation["sources_excluded"])

        reponse = resultat_generation["answer"]

    message_assistant = {
        "id": uuid.uuid4().hex,
        "role": "assistant",
        "content": reponse,
        "sources": extraire_sources_export(
            resultat_generation.get("sources_used", [])
        ),
        "generation_error": bool(
            resultat_generation.get("error_details")
            or resultat_generation.get("missing_required_articles")
            or not resultat_generation.get("sources_used")
        ),
    }
    st.session_state.messages.append(message_assistant)
    st.session_state.chat_history.insert(0, question)
    st.session_state.chat_history = st.session_state.chat_history[:20]



from src.features.fiscal_tools import (
    afficher_dashboard,
    afficher_explorateur,
    afficher_simulateurs,
    afficher_audit,
)

from src.features.advanced_tools import (
    afficher_simulateurs_avances,
    afficher_analyse_comptable,
)

labels_navigation = {
    "Assistant IA": "Assistant IA",
    "Tableau de bord": "Tableau de bord",
    "Explorateur CGI": "Bibliotheque CGI",
    "Simulateurs fiscaux": "Calculs rapides",
    "Audit fiscal": "Diagnostic fiscal",
    "Simulateurs avances": "Simulations IS / IR / TVA",
    "Analyse comptable": "Analyse comptable",
}

page = st.sidebar.radio(
    "Navigation",
    [
        "Assistant IA",
        "Tableau de bord",
        "Explorateur CGI",
        "Simulateurs fiscaux",
        "Audit fiscal",
        "Simulateurs avances",
        "Analyse comptable",
    ],
    key="navigation_v2",
    format_func=lambda page: labels_navigation[page],
)

pages = {
    "Tableau de bord": afficher_dashboard,
    "Explorateur CGI": afficher_explorateur,
    "Simulateurs fiscaux": afficher_simulateurs,
    "Audit fiscal": afficher_audit,
    "Simulateurs avances": afficher_simulateurs_avances,
    "Analyse comptable": afficher_analyse_comptable,
}

if page in pages:
    try:
        pages[page]()
    except (OSError, ValueError) as erreur:
        st.error("Impossible de charger ce module.")
        LOGGER.exception("Erreur module fiscal")
    st.stop()


initialiser_historique()


with st.sidebar:
    st.caption("CGI 2026 | Version 2.0")
    st.divider()

    if st.button("Nouvelle conversation", icon=":material/edit_square:", width="stretch"):
        st.session_state.messages = []
        st.session_state.pop("conversation_pdf", None)
        st.rerun()

    st.subheader("Historique")
    if st.session_state.chat_history:
        for index, question in enumerate(st.session_state.chat_history):
            if st.button(question[:55], key=f"history_{index}", type="tertiary"):
                traiter_question(question)
    else:
        st.caption("Aucune question récente.")

    st.divider()
    st.warning(
        "Assistant documentaire. Les réponses doivent être vérifiées "
        "avant toute décision juridique ou fiscale."
    )

st.title("MoroccoTaxAI")
afficher_banniere_assistant()

if st.session_state.messages:
    with st.expander("Exporter la conversation"):
        if st.button(
            "Preparer le rapport PDF",
            key="prepare_conversation_pdf",
        ):
            try:
                st.session_state["conversation_pdf"] = {
                    "data": generer_pdf_conversation(
                        st.session_state.messages
                    ),
                    "message_ids": [
                        m.get("id")
                        for m in st.session_state.messages
                    ],
                }
            except Exception:
                LOGGER.exception("Erreur export PDF.")
                st.error("Impossible de generer le rapport.")

        export = st.session_state.get("conversation_pdf")

        if export and export["message_ids"] == [
            m.get("id")
            for m in st.session_state.messages
        ]:
            st.download_button(
                label="Telecharger le rapport PDF",
                data=export["data"],
                file_name="MoroccoTaxAI_Consultation.pdf",
                mime="application/pdf",
                key="download_conversation_pdf",
            )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if not st.session_state.messages:
    suggestion = st.pills(
        "Questions suggérées",
        [
            "Comment se déroule une vérification de comptabilité ?",
            "Quel est le taux normal de l'impôt sur les sociétés selon le CGI 2026 ?",
            "Qu'est-ce que le droit de contrôle fiscal ?",
        ],
        key="suggestions",
    )
else:
    suggestion = None

with st.form("question_form", clear_on_submit=True):
    question = st.text_area(
        "Votre question fiscale",
        placeholder="Exemple : Quelles sont les procédures de vérification de comptabilité ?",
        height=110,
    )
    submitted = st.form_submit_button(
        "Générer la réponse",
        type="primary",
        width="stretch",
    )

if submitted:
    traiter_question(question)
elif suggestion:
    traiter_question(suggestion)
