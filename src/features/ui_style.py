
import streamlit as st


def appliquer_style():
    st.markdown(
        '''
        <style>

        .block-container {
            max-width: 1250px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        [data-testid="stSidebar"] {
            border-right: 1px solid #29475C;
        }

        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #FFFFFF;
        }

        [data-testid="stSidebar"] [role="radiogroup"] {
            gap: 0.35rem;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label {
            padding: 0.55rem;
            border-radius: 8px;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background-color: #1C3B50;
        }

        [data-testid="stMetric"] {
            background: #FFFFFF;
            padding: 20px;
            border: 1px solid #DFE7EF;
            border-radius: 14px;
            box-shadow: 0 3px 12px rgba(16,43,64,0.05);
        }

        [data-testid="stMetricValue"] {
            color: #087F70;
        }

        [data-testid="stForm"] {
            background: #FFFFFF;
            border: 1px solid #DFE7EF;
            border-radius: 16px;
            padding: 22px;
        }

        [data-testid="stChatMessage"] {
            border: 1px solid #E3EAF1;
            border-radius: 14px;
            padding: 18px;
            background: #FFFFFF;
        }

        [data-testid="stExpander"] {
            background: #FFFFFF;
            border-radius: 10px;
        }

        .stButton button,
        .stDownloadButton button,
        .stFormSubmitButton button {
            border-radius: 9px;
            min-height: 42px;
            font-weight: 600;
        }

        .tax-brand {
            font-size: 1.35rem;
            font-weight: 800;
            color: #FFFFFF;
            margin-bottom: 5px;
        }

        .tax-brand-sub {
            color: #A9C8D8;
            font-size: 0.72rem;
            letter-spacing: 1.5px;
            margin-bottom: 16px;
        }

        .tax-hero {
            background: linear-gradient(
                120deg, #102B40, #125F61
            );
            color: #FFFFFF;
            padding: 30px;
            border-radius: 18px;
            margin-bottom: 20px;
        }

        .tax-hero-title {
            font-size: clamp(1.4rem, 3vw, 2rem);
            font-weight: 750;
            margin: 10px 0;
        }

        .tax-hero-label {
            color: #8DE1CD;
            font-size: 0.75rem;
            letter-spacing: 2px;
        }

        .tax-hero-description {
            color: #DCECF0;
            font-size: 0.95rem;
        }

        .tax-tag {
            display: inline-block;
            border: 1px solid #D8E4E9;
            border-radius: 20px;
            background: #FFFFFF;
            color: #087F70;
            padding: 5px 12px;
            margin: 0 5px 8px 0;
            font-size: 0.78rem;
            font-weight: 600;
        }

        </style>
        ''',
        unsafe_allow_html=True,
    )


def afficher_marque():
    st.sidebar.markdown(
        '''
        <div class="tax-brand">MoroccoTaxAI</div>
        <div class="tax-brand-sub">
            FISCAL INTELLIGENCE
        </div>
        ''',
        unsafe_allow_html=True,
    )


def afficher_banniere_assistant():
    st.markdown(
        '''
        <div class="tax-hero">
            <div class="tax-hero-label">
                INTELLIGENCE FISCALE
            </div>
            <div class="tax-hero-title">
                Votre assistant fiscal marocain
            </div>
            <div class="tax-hero-description">
                Consultation et analyse documentaire
                du Code General des Impots 2026.
            </div>
        </div>

        <span class="tax-tag">CGI 2026</span>
        <span class="tax-tag">RAG hybride</span>
        <span class="tax-tag">Sources juridiques</span>
        ''',
        unsafe_allow_html=True,
    )
