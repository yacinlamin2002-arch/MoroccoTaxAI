
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
INPUT_PATH = ROOT_DIR / "data" / "processed" / "cgi_chunks.jsonl"

ARTICLES_A_VERIFIER = {"89", "96", "99"}

def inspecter_articles():
    print("=== VERIFICATION DES ARTICLES CGI ===")

    with INPUT_PATH.open("r", encoding="utf-8") as fichier:
        for ligne in fichier:
            if not ligne.strip():
                continue

            article = json.loads(ligne)

            numero = str(article.get("article_number", "")).strip()

            if numero in ARTICLES_A_VERIFIER:
                print("\n" + "=" * 80)
                print(f"ARTICLE {numero}")
                print("=" * 80)
                print(article.get("text", "Contenu indisponible"))

if __name__ == "__main__":
    inspecter_articles()
