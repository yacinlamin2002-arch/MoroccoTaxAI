import re
import sys
import unicodedata
from pathlib import Path

# Résolution automatique de la racine du projet (contenant le dossier "src")
# pour éviter ModuleNotFoundError lors d'un lancement direct dans Visual Studio.
CURRENT_FILE = Path(__file__).resolve()
for parent in [CURRENT_FILE.parent, *CURRENT_FILE.parents]:
    if (parent / "src").is_dir():
        if str(parent) not in sys.path:
            sys.path.insert(0, str(parent))
        break

from src.retrieval.hybrid_search import charger_articles


def retirer_accents(texte):
    """Supprime les diacritiques en conservant exactement la longueur des caractères."""
    resultat = []
    for caractere in str(texte or ""):
        decomp = unicodedata.normalize("NFD", caractere)
        base = "".join(c for c in decomp if not unicodedata.combining(c))
        resultat.append(base[0] if base else caractere)
    return "".join(resultat)


def rechercher_extraits(texte, mot, marge_avant=300, marge_apres=1000):
    """Retourne les extraits fusionnés contenant le mot-clé (insensible aux accents)."""
    texte_normalise = retirer_accents(texte).lower()
    mot_normalise = retirer_accents(mot).lower().strip()

    if not mot_normalise:
        return []

    motif = re.compile(rf"\b{re.escape(mot_normalise)}\w*\b")
    intervalles = []

    for match in motif.finditer(texte_normalise):
        debut = max(0, match.start() - marge_avant)
        fin = min(len(texte), match.end() + marge_apres)

        if intervalles and debut <= intervalles[-1][1]:
            intervalles[-1] = (intervalles[-1][0], max(intervalles[-1][1], fin))
        else:
            intervalles.append((debut, fin))

    return [texte[debut:fin].strip() for debut, fin in intervalles]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    articles = charger_articles()

    article = next(
        (
            a
            for a in articles
            if str(a.get("article_number", "")).strip() == "99"
        ),
        None,
    )

    if article is None:
        raise ValueError(
            "Article 99 introuvable dans cgi_chunks.jsonl. "
            "Vérifiez le découpage du CGI 2026."
        )

    texte = str(article.get("text") or "")
    mots = ["voiture", "véhicule", "location", "louage"]

    print("ARTICLE 99 — RECHERCHE DES DISPOSITIONS PARTICULIÈRES")
    print(f"Titre : {article.get('article_title', 'Sans titre')}")

    for mot in mots:
        print("\n" + "=" * 60)
        print("RECHERCHE :", mot)
        print("=" * 60)

        extraits = rechercher_extraits(texte, mot)

        if not extraits:
            print("Aucune occurrence trouvée.")
            continue

        print(f"{len(extraits)} extrait(s) pertinent(s) trouvé(s) :\n")
        for index, extrait in enumerate(extraits, start=1):
            print(f"[Extrait {index}]")
            print(extrait)
            print("\n---")


if __name__ == "__main__":
    main()