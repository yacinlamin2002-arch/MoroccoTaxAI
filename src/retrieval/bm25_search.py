import json
import re
import sys
import unicodedata
from pathlib import Path

from rank_bm25 import BM25Okapi


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

CHUNKS_PATH = ROOT_DIR / "data" / "processed" / "cgi_chunks.jsonl"

# Mots grammaticaux français à ignorer (sans filtrer par longueur pour
# conserver les sigles fiscaux courts : IS, IR, etc. et les numéros)
STOPWORDS_FR = {
    "a", "au", "aux", "avec", "c", "ce", "ces", "cet", "cette", "ci",
    "d", "dans", "de", "des", "du", "elle", "elles", "en", "est", "et",
    "eu", "eue", "eues", "eus", "fait", "faite", "faites", "faits",
    "il", "ils", "j", "je", "l", "la", "le", "les", "leur", "leurs",
    "lui", "m", "ma", "mais", "me", "meme", "memes", "mes", "moi", "mon",
    "n", "ne", "nos", "notre", "nous", "on", "ont", "ou", "par", "pas",
    "pour", "qu", "que", "quel", "quelle", "quelles", "quels", "qui",
    "s", "sa", "sans", "se", "sera", "seront", "ses", "si", "soi",
    "soit", "son", "sont", "sous", "sur", "t", "ta", "te", "tes", "toi",
    "ton", "tous", "tout", "toute", "toutes", "tu", "un", "une", "unes",
    "uns", "vos", "votre", "vous", "y",
}


# ============================================================
# 2. NORMALISATION ET TOKENISATION
# ============================================================


def normaliser_texte(texte):
    """
    Normalise un texte juridique français pour BM25 :
    - passage en minuscules ;
    - suppression des signes diacritiques (accents, cédilles) ;
    - découpage en mots/nombres en retirant les mots outils français
      tout en conservant les numéros d'articles et sigles (IS, IR, TVA).
    """
    if not isinstance(texte, str) or not texte.strip():
        return []

    texte = texte.lower()

    # Normalisation des accents
    texte = unicodedata.normalize("NFKD", texte)
    texte = "".join(
        caractere
        for caractere in texte
        if not unicodedata.combining(caractere)
    )

    # Extraction des mots et nombres
    tokens_bruts = re.findall(r"\b\w+\b", texte)

    return [
        token
        for token in tokens_bruts
        if token not in STOPWORDS_FR
    ]


# ============================================================
# 3. CHARGEMENT DES ARTICLES
# ============================================================


def charger_articles(chemin_chunks=CHUNKS_PATH):
    """Charge les chunks d'articles depuis le fichier JSONL."""
    if not chemin_chunks.exists():
        raise FileNotFoundError(f"Fichier introuvable : {chemin_chunks}")

    articles = []

    with chemin_chunks.open("r", encoding="utf-8-sig") as fichier:
        for numero_ligne, ligne in enumerate(fichier, start=1):
            if not ligne.strip():
                continue

            try:
                article = json.loads(ligne)
            except json.JSONDecodeError as erreur:
                raise ValueError(
                    f"JSON invalide à la ligne {numero_ligne} : {erreur}"
                ) from erreur

            if not isinstance(article, dict) or "text" not in article:
                raise ValueError(
                    f"Enregistrement invalide à la ligne {numero_ligne}."
                )

            articles.append(article)

    return articles


# ============================================================
# 4. CONSTRUCTION DE L'INDEX BM25
# ============================================================


def construire_index_bm25(chemin_chunks=CHUNKS_PATH, verbeux=True):
    """Construit l'index lexical BM25Okapi à partir des chunks du CGI."""
    if verbeux:
        print("=== MOROCCOTAXAI : CONSTRUCTION BM25 ===")

    articles = charger_articles(chemin_chunks)

    if not articles:
        raise ValueError(
            "Aucun article chargé : impossible de construire l'index BM25."
        )

    if verbeux:
        print("Nombre d'articles chargés :", len(articles))

    corpus = [
        normaliser_texte(article.get("text", ""))
        for article in articles
    ]

    bm25 = BM25Okapi(corpus)

    if verbeux:
        print("Index BM25 créé avec succès.")

    return bm25, articles


# ============================================================
# 5. RECHERCHE LEXICALE
# ============================================================


def rechercher_bm25(bm25, articles, question, k=5):
    """Effectue une recherche lexicale BM25 et retourne les k meilleurs articles."""
    tokens_question = normaliser_texte(question)
    if not tokens_question or k <= 0 or not articles:
        return []

    scores = bm25.get_scores(tokens_question)
    meilleurs_indices = scores.argsort()[::-1][:k]

    resultats = []

    for indice in meilleurs_indices:
        score = float(scores[indice])
        if score <= 0:
            continue

        article = articles[int(indice)]

        resultats.append(
            {
                "chunk_id": article.get("chunk_id"),
                "article_number": article["article_number"],
                "book": article["book"],
                "article_title": article["article_title"],
                "source_line_start": article.get("source_line_start"),
                "source_line_end": article.get("source_line_end"),
                "score": score,
                "text": article["text"],
            }
        )

    return resultats


# ============================================================
# 6. TEST DU MOTEUR BM25
# ============================================================


def tester_bm25():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    bm25, articles = construire_index_bm25(verbeux=True)

    questions = [
        "Article 213",
        "Pouvoir d'appréciation de l'administration",
        "irrégularités graves de la comptabilité",
        "vérification de comptabilité",
        "droit de contrôle de l'administration fiscale",
    ]

    for question in questions:
        print("\n" + "=" * 70)
        print("QUESTION :", question)
        print("=" * 70)

        resultats = rechercher_bm25(bm25, articles, question, k=3)

        if not resultats:
            print("Aucun résultat pertinent trouvé.")
            continue

        for resultat in resultats:
            print("\nChunk ID :", resultat["chunk_id"])
            print("Article :", resultat["article_number"])
            print("Livre :", resultat["book"])
            print("Titre :", resultat["article_title"])
            print("Score BM25 :", round(resultat["score"], 4))
            print("Extrait :", resultat["text"][:400])
            print("-" * 70)


# ============================================================
# 7. DÉMARRAGE
# ============================================================

if __name__ == "__main__":
    tester_bm25()