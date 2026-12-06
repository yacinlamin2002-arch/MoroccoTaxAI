
import json
import re
import unicodedata

from pathlib import Path
from rank_bm25 import BM25Okapi


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

CHUNKS_PATH = ROOT_DIR / "data" / "processed" / "cgi_chunks.jsonl"


# ============================================================
# 2. NORMALISATION ET TOKENISATION
# ============================================================

def normaliser_texte(texte):

    texte = texte.lower()

    # Normalisation des accents
    texte = unicodedata.normalize("NFKD", texte)

    texte = "".join(
        caractere
        for caractere in texte
        if not unicodedata.combining(caractere)
    )

    # Extraction des mots
    tokens = re.findall(r"\b\w+\b", texte)

    return tokens


# ============================================================
# 3. CHARGEMENT DES ARTICLES
# ============================================================

def charger_articles():

    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {CHUNKS_PATH}"
        )

    articles = []

    with CHUNKS_PATH.open("r", encoding="utf-8") as fichier:

        for ligne in fichier:

            if not ligne.strip():
                continue

            article = json.loads(ligne)

            articles.append(article)

    return articles


# ============================================================
# 4. CONSTRUCTION DE L'INDEX BM25
# ============================================================

def construire_index_bm25():

    print("=== MOROCCOTAXAI : CONSTRUCTION BM25 ===")

    articles = charger_articles()

    print("Nombre d'articles chargés :", len(articles))

    corpus = [
        normaliser_texte(article["text"])
        for article in articles
    ]

    bm25 = BM25Okapi(corpus)

    print("Index BM25 créé avec succès.")

    return bm25, articles


# ============================================================
# 5. RECHERCHE LEXICALE
# ============================================================

def rechercher_bm25(bm25, articles, question, k=5):

    tokens_question = normaliser_texte(question)

    scores = bm25.get_scores(tokens_question)

    meilleurs_indices = scores.argsort()[::-1][:k]

    resultats = []

    for indice in meilleurs_indices:

        article = articles[indice]

        resultats.append({
            "article_number": article["article_number"],
            "book": article["book"],
            "article_title": article["article_title"],
            "score": float(scores[indice]),
            "text": article["text"]
        })

    return resultats


# ============================================================
# 6. TEST DU MOTEUR BM25
# ============================================================

def tester_bm25():

    bm25, articles = construire_index_bm25()

    questions = [
        "Article 213",
        "Pouvoir d'appréciation de l'administration",
        "irrégularités graves de la comptabilité",
        "vérification de comptabilité",
        "droit de contrôle de l'administration fiscale"
    ]

    for question in questions:

        print("\n" + "=" * 70)
        print("QUESTION :", question)
        print("=" * 70)

        resultats = rechercher_bm25(
            bm25,
            articles,
            question,
            k=3
        )

        for resultat in resultats:

            print("\nArticle :", resultat["article_number"])
            print("Livre :", resultat["book"])
            print("Titre :", resultat["article_title"])
            print("Score BM25 :", round(resultat["score"], 4))
            print("Extrait :", resultat["text"][:400])

            print("-" * 70)


# ============================================================
# 7. DEMARRAGE
# ============================================================

if __name__ == "__main__":

    tester_bm25()
