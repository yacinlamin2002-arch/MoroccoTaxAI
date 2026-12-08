import json
import sys
from pathlib import Path

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]
INPUT_PATH = ROOT_DIR / "data" / "processed" / "cgi_chunks.jsonl"

ARTICLES_A_VERIFIER = {"89", "96", "99"}


# ============================================================
# 2. UTILITAIRES
# ============================================================


def normaliser_numero(numero):
    """Normalise un numéro d'article pour la comparaison."""
    return " ".join(str(numero or "").strip().lower().split())


# ============================================================
# 3. INSPECTION DES ARTICLES
# ============================================================


def inspecter_articles(articles_cibles=ARTICLES_A_VERIFIER):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    print("=== VÉRIFICATION DES ARTICLES CGI ===")

    if not INPUT_PATH.is_file():
        raise FileNotFoundError(
            f"Fichier introuvable : {INPUT_PATH}. "
            "Exécutez d'abord le script de chunking du CGI."
        )

    cibles_normalisees = {
        normaliser_numero(num): str(num).strip()
        for num in articles_cibles
    }
    articles_trouves = set()

    with INPUT_PATH.open("r", encoding="utf-8-sig") as fichier:
        for numero_ligne, ligne in enumerate(fichier, start=1):
            if not ligne.strip():
                continue

            try:
                article = json.loads(ligne)
            except json.JSONDecodeError as erreur:
                raise ValueError(
                    f"JSON invalide à la ligne {numero_ligne} : {erreur}"
                ) from erreur

            numero_brut = str(article.get("article_number", "")).strip()
            numero_norm = normaliser_numero(numero_brut)

            if numero_norm in cibles_normalisees:
                articles_trouves.add(numero_norm)
                texte = str(article.get("text") or "").strip()

                print("\n" + "=" * 80)
                print(
                    f"ARTICLE {numero_brut} | "
                    f"{article.get('book', 'Livre inconnu')} | "
                    f"Chunk : {article.get('chunk_id', 'N/A')}"
                )
                print(f"Titre : {article.get('article_title', 'Sans titre')}")
                print(
                    f"Lignes source : "
                    f"{article.get('source_line_start', '?')}-"
                    f"{article.get('source_line_end', '?')} | "
                    f"Longueur : {len(texte)} caractères"
                )
                print("=" * 80)
                print(texte if texte else "Contenu indisponible")

    articles_manquants = [
        original
        for norm, original in sorted(cibles_normalisees.items())
        if norm not in articles_trouves
    ]

    print("\n" + "=" * 80)
    print(
        f"Bilan : {len(articles_trouves)}/{len(cibles_normalisees)} "
        "articles trouvés."
    )
    if articles_manquants:
        print(
            "ATTENTION — Articles absents du fichier JSONL :",
            articles_manquants,
        )


if __name__ == "__main__":
    inspecter_articles()