# MoroccoTaxAI V2.0

### Assistant intelligent en fiscalité marocaine — CGI 2026

![Version](https://img.shields.io/badge/Version-2.0-blue)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![RAG](https://img.shields.io/badge/Architecture-RAG-green)
![Tests](https://img.shields.io/badge/Tests-197_passed-success)
![CGI](https://img.shields.io/badge/CGI-2026-orange)

## 1. Présentation

MoroccoTaxAI est une application académique d'intelligence artificielle
spécialisée dans la fiscalité marocaine et l'exploitation du Code
général des impôts (CGI), édition 2026.

Le projet repose sur une architecture RAG (Retrieval-Augmented
Generation) combinant recherche documentaire hybride et intelligence
artificielle générative.

La version 2.0 enrichit l'assistant conversationnel avec des outils
de simulation fiscale, d'analyse comptable, de diagnostic et
d'exportation de rapports.

## 2. Contexte académique

- Auteur : Yacin Ait Lhaj Lamine
- Établissement : ENCG Agadir
- Filière : Audit et Contrôle de Gestion (ACG)
- Module : Audit fiscal
- Année universitaire : 2026-2027
- Nature : Projet académique

## 3. Objectifs

- Faciliter la consultation du CGI marocain 2026.
- Accélérer la recherche des dispositions fiscales pertinentes.
- Produire des réponses documentées et traçables.
- Faciliter les simulations fiscales.
- Accompagner les travaux pédagogiques d'audit fiscal.
- Explorer les applications de l'intelligence artificielle
  dans les métiers de l'audit et de la fiscalité.

## 4. Fonctionnalités

| Module | Description |
|---|---|
| Assistant IA | Questions-réponses fondées sur le corpus fiscal |
| Tableau de bord | Présentation des ressources documentaires |
| Bibliothèque CGI | Consultation et recherche des articles |
| Calculs rapides | Calculs fiscaux simplifiés |
| Diagnostic fiscal | Questionnaire d'autoévaluation |
| Simulations fiscales | Estimations IS, IR, TVA et cotisation minimale |
| Analyse comptable | Contrôles de journaux CSV et Excel |
| Export PDF | Export des consultations et rapports |
| Cache de session | Réutilisation des réponses acceptées |
| Gestion des quotas | Régulation locale des appels Groq |

Les simulations reposent sur les paramètres renseignés par
l'utilisateur et ne constituent pas une liquidation fiscale officielle.

## 5. Architecture technique

```mermaid
flowchart TD
    A[PDF CGI 2026] --> B[LlamaCloud Parse]
    B --> C[Document Markdown]
    C --> D[Découpage juridique]
    D --> E[Corpus JSONL]
    E --> F[Recherche BM25]
    E --> G[Embeddings multilingues]
    G --> H[Index FAISS]
    F --> I[Fusion RRF]
    H --> I
    I --> J[Sélection du contexte]
    J --> K[Groq GPT-OSS 120B]
    K --> L[Validation des références]
    L --> M[Interface Streamlit]
    M --> N[Export PDF]
```

### Recherche hybride

Le moteur combine :

- BM25 pour la recherche lexicale.
- FAISS pour la recherche vectorielle.
- Reciprocal Rank Fusion (RRF) pour fusionner les classements.
- Détection des références explicites aux articles.
- Correspondances conceptuelles fiscales.
- Sélection et contrôle du contexte documentaire.

### Paramètres documentaires

| Paramètre | Valeur de référence |
|---|---|
| Corpus | CGI marocain 2026 |
| Chunks locaux | 372 |
| RRF_K | 60 |
| Candidats BM25 | 25 |
| Candidats FAISS | 25 |
| Résultats standard | 8 |
| Budget maximal du contexte | 30 000 caractères |
| Modèle d'embeddings | paraphrase-multilingual-MiniLM-L12-v2 |
| Modèle génératif par défaut | openai/gpt-oss-120b |

## 6. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python | Développement |
| Streamlit | Interface web |
| GroqCloud | Génération des réponses |
| GPT-OSS 120B | Modèle de langage par défaut |
| LlamaCloud | Extraction du PDF |
| LangChain | Intégration documentaire |
| Sentence Transformers | Embeddings multilingues |
| FAISS | Recherche vectorielle |
| Rank-BM25 | Recherche lexicale |
| Pandas | Traitement des données |
| NumPy | Calcul numérique |
| OpenPyXL | Lecture des fichiers Excel |
| Plotly | Visualisation |
| ReportLab | Génération PDF |
| Pytest | Tests automatisés |

## 7. Structure du projet

```text
MoroccoTaxAI/
├── app.py
├── streamlit_app.py
├── run_pipeline.py
├── requirements.txt
├── .env.example
├── .streamlit/
│   └── config.toml
├── data/
│   ├── raw/
│   │   └── CGI_2026.pdf
│   └── processed/
│       ├── CGI_2026.md
│       ├── cgi_chunks.jsonl
│       └── articles_inventory.txt
├── vector_store/
│   └── cgi_2026/
│       └── index.faiss
├── src/
│   ├── ingestion/
│   ├── chunking/
│   ├── embeddings/
│   ├── retrieval/
│   │   ├── article_reference.py
│   │   ├── concept_mapping.py
│   │   ├── bm25_search.py
│   │   ├── faiss_store.py
│   │   └── hybrid_search.py
│   ├── generation/
│   │   ├── answer_generator.py
│   │   └── rate_limiter.py
│   └── features/
│       ├── fiscal_tools.py
│       ├── advanced_tools.py
│       ├── response_cache.py
│       ├── conversation_export.py
│       └── ui_style.py
├── tests/
└── README.md
```

Les dossiers de données dérivées et d'index vectoriel sont
générés localement et ne sont pas suivis par Git.

## 8. Installation sous Windows

```powershell
git clone https://github.com/yacinlamin2002-arch/MoroccoTaxAI.git
cd MoroccoTaxAI
py -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

Les dépendances ne sont pas épinglées à des versions précises.
Leur compatibilité doit être vérifiée selon l'environnement Python.

## 9. Configuration des API

Configurer le fichier `.env` :

```dotenv
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
LLAMA_CLOUD_API_KEY=your_llamacloud_api_key
```

- Groq : https://console.groq.com/keys
- LlamaCloud : https://cloud.llamaindex.ai/

La clé Groq est nécessaire à la génération des réponses.
La clé LlamaCloud est nécessaire uniquement à l'extraction du PDF.

Ne jamais publier les véritables clés API sur GitHub.

## 10. Préparation du corpus

Après un nouveau clonage, les données dérivées doivent être
préparées avant le lancement de l'assistant.

Extraction du PDF si le Markdown n'existe pas :

```powershell
python -m src.ingestion.pdf_parser
```

Cette opération transmet le PDF à LlamaCloud et peut consommer
le quota du service.

Construction du corpus et de l'index FAISS :

```powershell
python run_pipeline.py
```

Le pipeline régénère les artefacts documentaires locaux.
Il ne doit pas être relancé inutilement si les fichiers sont
déjà disponibles et valides.

## 11. Lancement

```powershell
.\venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

Adresse locale :

http://localhost:8501

## 12. Exemples de questions

- Quel est le taux normal de l'impôt sur les sociétés ?
- Quel est le barème de l'impôt sur le revenu ?
- Quel est l'objet de l'article 212 du CGI ?
- Quel est le taux normal de la TVA ?
- Qu'est-ce que le droit de contrôle fiscal ?

## 13. Tests et validation

Dernière validation locale enregistrée après intégration
de l'export PDF :

| Indicateur | Résultat |
|---|---|
| Tests réussis | 197 |
| Tests échoués | 0 |
| Avertissements | 18 |
| Durée | 42,25 secondes |

Exécution hors ligne des tests :

```powershell
$env:PYTHON_DOTENV_DISABLED = "1"
$env:GROQ_API_KEY = ""
$env:GROQ_MODEL = ""
$env:LLAMA_CLOUD_API_KEY = ""
$env:MOROCCOTAXAI_ALLOW_GROQ_DIAGNOSTIC = ""
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

python -m pytest -q -p no:cacheprovider
```

Les tests nécessitant le corpus et les embeddings supposent
que les ressources locales ont été préparées.

Les tests automatisés ne constituent pas une certification
juridique ni une validation exhaustive des réponses réelles.

## 14. Sécurité et confidentialité

- Clés API stockées hors du code source.
- Filtrage documentaire selon l'édition du CGI.
- Contrôle des références citées par le modèle.
- Blocage de certaines réponses non conformes.
- Cache limité à la session utilisateur.
- Régulation locale de la consommation Groq.
- Chargement de l'index FAISS natif.

Les questions et les extraits documentaires sélectionnés
sont transmis à Groq lors de la génération.

Éviter de transmettre des données personnelles, fiscales
ou comptables confidentielles à l'assistant distant.

## 15. Limites du projet

- Corpus limité au CGI 2026 préparé localement.
- Couverture non exhaustive des annexes et dispositions transitoires.
- Provenance et exhaustivité du PDF non certifiées par l'application.
- Dépendance à la disponibilité et aux quotas de Groq.
- Possibilité d'erreurs de récupération ou de génération.
- Certaines questions complexes portant sur plusieurs articles
  peuvent être bloquées par le contrôle des références.
- Simulations fiscales simplifiées et non exhaustives.
- Déploiement public non confirmé.
- Compatibilité des dépendances à vérifier selon l'environnement.

MoroccoTaxAI constitue un outil pédagogique d'aide à la
recherche fiscale. Il ne remplace ni le CGI officiel,
ni un expert-comptable, ni un conseiller fiscal.

## 16. Perspectives

- Amélioration de la validation des réponses multi-articles.
- Évaluation juridique approfondie des réponses.
- Actualisation du corpus lors des nouvelles éditions du CGI.
- Optimisation des performances et de la consommation API.
- Déploiement web après validation technique.

## 17. Auteur

**Yacin Ait Lhaj Lamine**

Étudiant en Audit et Contrôle de Gestion — ENCG Agadir.

Projet académique associant fiscalité marocaine, audit,
intelligence artificielle et recherche documentaire.

---

**MoroccoTaxAI V2.0 — CGI 2026**
