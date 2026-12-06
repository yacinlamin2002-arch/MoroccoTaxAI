# MoroccoTaxAI
Assistant RAG en français pour interroger le Code Général des Impôts marocain 2026.

## Installation

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
.\venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Renseignez `GROQ_API_KEY` dans `.env`. `LLAMA_CLOUD_API_KEY` est nécessaire uniquement pour ré-extraire le PDF avec LlamaCloud.

## Construction de la base

```powershell
.\venv\Scripts\python.exe run_pipeline.py
```

Le pipeline découpe le CGI et construit l'index vectoriel FAISS.

## Application Streamlit

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

L'ancien point d'entrée `streamlit_app.py` reste disponible pour compatibilité.

## Tests

```powershell
.\venv\Scripts\python.exe -m pytest -q
.\venv\Scripts\python.exe test_extraction.py
.\venv\Scripts\python.exe test_contexte.py
```

## Architecture

- `src/ingestion` : extraction du PDF par LlamaCloud.
- `src/chunking` : découpage juridique et métadonnées des articles.
- `src/embeddings` : construction de l'index FAISS.
- `src/retrieval` : recherche BM25, FAISS et fusion RRF.
- `src/generation` : contexte, contrôles juridiques et génération Groq.
- `app.py` : interface utilisateur principale Streamlit.
- `tests` : tests automatisés du RAG et de l'interface.

## Fiabilité

MoroccoTaxAI utilise uniquement les données CGI 2026 présentes dans
`data/processed/cgi_chunks.jsonl`. Une réponse ne doit pas être considérée comme
un avis juridique. Les articles explicitement demandés sont vérifiés avant la
génération, et une source absente bloque la réponse concernée.
