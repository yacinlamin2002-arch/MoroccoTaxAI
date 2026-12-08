# MoroccoTaxAI

Assistant conversationnel expérimental qui recherche des dispositions dans le
Code général des impôts (CGI) marocain, édition 2026, puis construit une réponse
à partir des passages retrouvés. La génération utilise le SDK officiel Groq
pour envoyer le contexte sélectionné à un modèle disponible sur GroqCloud.

## Présentation du projet

MoroccoTaxAI est un prototype académique de système de questions-réponses
juridiques fondé sur la génération augmentée par récupération (RAG,
*Retrieval-Augmented Generation*).

La consultation manuelle d'un code fiscal volumineux peut rendre difficile la
localisation rapide des articles utiles à une question. Le projet vise à
explorer comment une recherche lexicale et une recherche vectorielle peuvent
retrouver des passages du CGI, puis fournir à un modèle de langage un contexte
documentaire limité et traçable.

- **Objectif :** produire des réponses en français appuyées sur les articles
  retrouvés dans le corpus indexé.
- **Public visé :** étudiants, enseignants et personnes souhaitant explorer le
  CGI dans un cadre pédagogique.
- **Contexte :** projet académique destiné à être présenté à l'ENCG.
- **Périmètre documentaire :** le corpus applicatif est limité au CGI marocain
  2026 préparé par le projet. Il ne comprend pas de corpus fiscal externe.

Le découpage actuel cible les articles des trois livres principaux et s'arrête
aux marqueurs des dispositions transitoires ou des annexes. La présence d'un
PDF dans le dépôt ne constitue pas, à elle seule, une vérification de sa
provenance officielle ni de son exhaustivité.

## Fonctionnalités disponibles

- Saisie de questions en français dans une interface Streamlit.
- Recherche lexicale BM25 et recherche vectorielle FAISS, fusionnées dans le
  moteur principal.
- Recherche de références explicites à des articles, y compris plusieurs
  références et des suffixes tels que *bis*, *ter* ou *quater*.
- Correspondances conceptuelles codées pour certaines formulations et certains
  articles.
- Sélection de passages attribués au CGI 2026 avant leur transmission au
  générateur.
- Génération avec Groq via l'API Chat Completions, avec des consignes de
  prudence et de citation.
- Affichage séparé des articles récupérés, transmis au modèle et écartés.
- Historique des 20 questions récentes dans l'état de session Streamlit; cet
  historique n'est pas une persistance en base de données.
- Messages pour les sources insuffisantes, les articles obligatoires absents,
  les erreurs de chargement et les erreurs de génération.

Ces fonctionnalités ne garantissent pas que chaque résultat de recherche soit
juridiquement pertinent ni que chaque réponse générée soit correcte.

## Architecture

### Étapes du traitement

1. **Extraction du document.** `src/ingestion/pdf_parser.py` envoie
   `data/raw/CGI_2026.pdf` à LlamaCloud Parse et écrit le résultat Markdown dans
   `data/processed/CGI_2026.md`. Cette étape est distincte du pipeline de
   construction décrit plus bas.
2. **Découpage juridique.** `src/chunking/chunker.py` repère les trois livres
   principaux et leurs titres d'articles; le contenu de chaque article devient
   un chunk.
3. **Métadonnées.** Les chunks enregistrent notamment leur numéro et titre
   d'article, leur livre, leur texte, leur édition, leur fichier source, leur
   identifiant et leurs lignes de début et de fin.
4. **Embeddings.** `src/embeddings/build_vector_store.py` utilise le modèle
   `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, via les
   intégrations Hugging Face de LangChain, sur CPU.
5. **Index vectoriel.** Les documents sont écrits dans l'index FAISS situé sous
   `vector_store/cgi_2026/`.
6. **Recherche lexicale.** À l'initialisation du moteur, BM25 est construit en
   mémoire à partir des chunks; il n'est pas chargé depuis un index BM25
   persistant.
7. **Recherche hybride.** Le moteur interroge BM25 et FAISS, puis combine leurs
   résultats.
8. **Fusion RRF.** La Reciprocal Rank Fusion additionne les contributions de
   classement des deux recherches. Le moteur utilise `RRF_K = 60`, jusqu'à 25
   candidats de chaque recherche et une sélection standard de 8 résultats;
   les articles explicitement demandés ou requis par les règles conceptuelles
   peuvent être conservés au-delà de cette limite.
9. **Construction du contexte.** Le générateur filtre les documents selon
   l'édition 2026 et le fichier source attendus, retire les doublons, vérifie
   les articles obligatoires et construit un contexte plafonné à 30 000
   caractères. Il bloque la génération lorsque des articles obligatoires sont
   absents, incomplets ou ne peuvent être inclus intégralement.
10. **Génération.** Le contexte et la question sont envoyés au modèle Groq
    configuré dans `src/generation/answer_generator.py`. Le prompt demande de
    ne pas compléter les dispositions avec des connaissances externes et
    d'associer les affirmations importantes aux références disponibles.
11. **Présentation.** L'application affiche la réponse, les sources et, le cas
    échéant, les articles écartés ou les erreurs.

```text
PDF CGI 2026
    └─ LlamaCloud Parse ─> CGI_2026.md
          └─ chunker ─> cgi_chunks.jsonl
                ├─ BM25 (construit en mémoire)
                └─ Sentence Transformers ─> FAISS
                       └─ recherche hybride + RRF
                             └─ sélection et contrôle du contexte
                                   └─ Groq Chat Completions
                                         └─ réponse et sources dans Streamlit
```

### Technologies

| Technologie | Rôle observé dans le projet |
|---|---|
| Python | Langage de l'application, du pipeline et des tests. Aucune version minimale n'est déclarée. |
| Streamlit | Interface web, état de session, formulaire et affichage des sources. |
| GroqCloud API | Fournisseur distant de génération des réponses. |
| Groq Python SDK (`groq`) | Client officiel utilisé pour créer les complétions de chat. |
| OpenAI GPT-OSS 120B (`openai/gpt-oss-120b`) | Modèle Groq par défaut, actuellement listé dans la documentation comme modèle de production avec génération de texte et capacités multilingues. `GROQ_MODEL` permet de le remplacer. |
| FAISS | Index et recherche vectorielle persistants. |
| `rank-bm25` | Recherche lexicale BM25. |
| RRF | Fusion des classements BM25 et FAISS, implémentée dans le moteur du projet. |
| Sentence Transformers | Production des vecteurs avec `paraphrase-multilingual-MiniLM-L12-v2`. |
| LangChain | Objets documents, embeddings Hugging Face et intégration du magasin FAISS. |
| LlamaCloud | Extraction distante du PDF uniquement; cette opération requiert une clé LlamaCloud et transmet le PDF au service. |
| Pytest | Tests unitaires et tests Streamlit avec `AppTest`. |

Les dépendances de `requirements.txt` ne sont pas épinglées. L'environnement
local observé lors de la rédaction utilisait Streamlit 1.68.0; cette version
n'est pas imposée par le fichier des dépendances.

## Installation sous Windows

Dans PowerShell, depuis le dossier où vous souhaitez cloner le dépôt :

```powershell
git clone https://github.com/yacinlamin2002-arch/MoroccoTaxAI.git
Set-Location MoroccoTaxAI

py -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
}
notepad .env
```

Le dépôt ne fixe pas de version Python minimale ou maximale. L'utilisation de
`py -m venv` dépend de la version Python installée et sélectionnée par le
Python Launcher. Si l'activation PowerShell est indisponible, utilisez
directement `.\venv\Scripts\python.exe` dans les commandes ci-dessous.

### Variables d'environnement de l'implémentation actuelle

Le modèle de configuration fourni est `.env.example`. Pour le code présent,
les noms utilisés sont :

| Variable | Utilisation |
|---|---|
| `GROQ_API_KEY` | Nécessaire pour créer le client Groq. |
| `GROQ_MODEL` | Facultative; identifiant par défaut : `openai/gpt-oss-120b`. |
| `LLAMA_CLOUD_API_KEY` | Nécessaire uniquement pour lancer l'extraction distante du PDF. |

Utilisez l'identifiant API exact dans `GROQ_MODEL`, et non le nom d'affichage.
`openai/gpt-oss-120b` figure dans la
[liste officielle des modèles Groq](https://console.groq.com/docs/models) et
dans la documentation [GPT-OSS 120B](https://console.groq.com/docs/model/openai/gpt-oss-120b)
consultées le 7 décembre 2026. La disponibilité effective pour une clé ou un
compte donné n'a pas été vérifiée par un appel API.

Le fichier `.env` est exclu par `.gitignore`. Gardez-y vos secrets localement
et ne le publiez pas, ne le commitez pas et ne copiez jamais sa valeur dans le
README ou dans les journaux.

## Préparation du corpus et construction des index

Le PDF attendu se trouve à `data/raw/CGI_2026.pdf`. Il est présent dans l'état
du dépôt audité. Le processus d'extraction lit ce fichier et produit
`data/processed/CGI_2026.md` :

```powershell
.\venv\Scripts\python.exe -m src.ingestion.pdf_parser
```

Cette commande appelle réellement LlamaCloud, nécessite `LLAMA_CLOUD_API_KEY`
et téléverse le PDF pour traitement. Elle n'est pas appelée par
`run_pipeline.py`. Si le Markdown extrait existe déjà et est contrôlé, il n'est
pas nécessaire de relancer cette extraction.

Une fois le Markdown disponible, le pipeline de construction peut être lancé :

```powershell
.\venv\Scripts\python.exe run_pipeline.py
```

`run_pipeline.py` exécute successivement le découpage et la construction de
l'index FAISS. Il ne télécharge pas le PDF et ne lance pas LlamaCloud. La
construction de l'index n'appelle pas le fournisseur de génération. Le modèle
d'embeddings doit être disponible localement ou téléchargeable par Hugging Face.

**Attention :** cette commande régénère et remplace les artefacts de
`data/processed/` et `vector_store/cgi_2026/`. Ne l'exécutez que si vous
souhaitez réellement reconstruire ces fichiers. Dans le dépôt audité,
`data/processed/` et `vector_store/` sont ignorés par Git; après un clonage,
ces données dérivées doivent donc être préparées localement. Le corpus local
reconstruit contient 372 chunks.

L'application charge le fichier natif `index.faiss` et reconstruit le docstore
en mémoire à partir des chunks validés. Les constructions récentes écrivent
uniquement cet index natif; un éventuel fichier `index.pkl` hérité est ignoré.

## Lancement de l'application

Depuis la racine du dépôt :

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

`streamlit_app.py` reste un point d'entrée de compatibilité qui résout `app.py`
à partir de son propre emplacement, indépendamment du répertoire courant. Il
peut être lancé ainsi :

```powershell
.\venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

L'application met le système RAG en cache via `st.cache_resource`. La
génération est conditionnée à la présence de `GROQ_API_KEY`; sans cette
variable, elle affiche un message de configuration au lieu d'appeler le
générateur.

## Tests et diagnostics

Lancer la suite Pytest depuis la racine :

```powershell
$env:PYTHON_DOTENV_DISABLED = "1"
$env:GROQ_API_KEY = ""
$env:GROQ_MODEL = ""
$env:LLAMA_CLOUD_API_KEY = ""
$env:MOROCCOTAXAI_ALLOW_GROQ_DIAGNOSTIC = ""
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
.\venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

Le dépôt contient des tests de normalisation des références, de sélection de
sources, de fusion RRF, de construction du contexte, de gestion des erreurs
Groq simulées et de l'interface Streamlit. Le test de l'historique duplique
deux questions et vérifie notamment les clés `history_0` et `history_1`.

La suite comprend 20 cas paramétrés de recherche réelle sur le corpus et FAISS.
Les artefacts locaux et le modèle d'embeddings doivent être disponibles.
Les diagnostics racine `test_contexte.py`, `test_sources.py` et
`test_signature.py` sont protégés par un point d'entrée explicite : leur
import pendant la collecte Pytest ne lance pas de recherche.

**Validation locale du 7 décembre 2026 :** `146 passed` en 53,09 secondes,
avec 18 avertissements. La suite a été exécutée avec les variables Groq et
LlamaCloud neutralisées, les diagnostics distants désactivés et les accès
Hugging Face hors ligne. Les tests Groq utilisent des clients factices; aucun
appel Groq réel n'a été effectué.

Les scripts `test_extraction.py`, `test_contexte.py`, `test_sources.py` et
`src/retrieval/test_retrieval.py` sont des diagnostics locaux qui peuvent
charger les chunks, le modèle d'embeddings ou FAISS lorsqu'ils sont lancés
explicitement. `test_generation.py`, `src/generation/test_groq.py` et
`src/generation/integration_check.py` nécessitent
`MOROCCOTAXAI_ALLOW_GROQ_DIAGNOSTIC=1` avant tout appel à Groq.

## Structure du projet

```text
MoroccoTaxAI/
├── app.py
├── streamlit_app.py
├── run_pipeline.py
├── diagnostic_articles.py
├── requirements.txt
├── .env.example
├── data/
│   ├── raw/
│   │   └── CGI_2026.pdf
│   └── processed/                 # Généré localement, ignoré par Git
│       ├── CGI_2026.md
│       ├── cgi_chunks.jsonl
│       └── articles_inventory.txt
├── vector_store/                  # Index local, ignoré par Git
│   └── cgi_2026/
│       ├── index.faiss
│       └── index.pkl                 # Héritage éventuel, non chargé
├── src/
│   ├── ingestion/
│   │   └── pdf_parser.py
│   ├── chunking/
│   │   └── chunker.py
│   ├── embeddings/
│   │   └── build_vector_store.py
│   ├── retrieval/
│   │   ├── article_reference.py
│   │   ├── bm25_search.py
│   │   ├── concept_mapping.py
│   │   ├── hybrid_search.py
│   │   ├── inspect_articles.py
│   │   └── test_retrieval.py
│   └── generation/
│       ├── answer_generator.py
│       ├── integration_check.py
│       └── test_groq.py
├── tests/
│   ├── test_project.py
│   └── test_streamlit_app.py
├── test_*.py                       # Scripts de diagnostic à la racine
└── README.md
```

Il n'existe pas de dossier `src/extraction/` dans la version examinée :
l'extraction est implémentée dans `src/ingestion/`. Les fichiers générés
indiqués sous `data/processed/` et `vector_store/` sont présents dans le
workspace audité, mais ne sont pas suivis par Git selon `.gitignore`.

## Fiabilité, sécurité et limites

- Les documents fournis au générateur sont filtrés selon les métadonnées
  `source_file=CGI_2026.pdf` et `edition_year=2026`. Le périmètre repose sur
  les fichiers locaux préparés; le dépôt ne certifie pas la provenance
  officielle du PDF.
- Le corpus découpé vise les articles des livres principaux et ne doit pas
  être interprété comme couvrant automatiquement toutes les annexes ou toutes
  les dispositions transitoires.
- La recherche peut retourner des passages incomplets, indirects ou hors sujet.
  BM25 mesure notamment un recoupement lexical; ce score ne constitue pas une
  validation juridique.
- Le contrôle de contexte peut refuser un article obligatoire plutôt que de
  l'envoyer tronqué. Dans le snapshot audité, certains articles dépassent le
  budget de 30 000 caractères; les requêtes correspondantes peuvent être
  bloquées.
- Le contrôle de complétude présente une limite connue pour « Article
  premier » : les références numériques citées dans son texte peuvent être
  confondues avec son propre numéro et faire rejeter la source comme
  incomplète.
- Les consignes du prompt réduisent certaines dérives, mais ne garantissent ni
  l'absence d'erreurs du modèle ni l'exactitude des citations. Vérifiez chaque
  référence et chaque règle dans le document officiel applicable.
- Une réponse générée est une aide documentaire et ne constitue pas un avis
  juridique ou fiscal officiel.
- La génération dépend de GroqCloud et de l'accès au modèle configuré.
  Les tests automatisés simulent le fournisseur; ils ne garantissent pas la
  validité de la clé, les quotas ou la disponibilité du modèle pour un compte
  donné.

## Captures d'écran

Aucune capture n'est fournie dans le dépôt à la date de rédaction. Emplacements
à compléter après réalisation des captures :

1. **Page d'accueil de MoroccoTaxAI** — capture à ajouter.
2. **Saisie d'une question** — capture à ajouter.
3. **Exemple de réponse générée** — capture à ajouter.
4. **Références aux articles du CGI** — capture à ajouter.

## Auteur et contexte académique

**Auteur :** à renseigner par le propriétaire du dépôt.

**Contexte :** projet académique MoroccoTaxAI destiné à une présentation à
l'ENCG. Aucun nom de professeur, diplôme, résultat académique ou partenariat
n'est indiqué ici faute d'information vérifiée.
