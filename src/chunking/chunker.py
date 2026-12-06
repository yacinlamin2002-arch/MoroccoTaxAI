
import json
import re
from pathlib import Path

# --------------------------------------------------
# 1. CHEMINS DU PROJET
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT_DIR / "data" / "processed" / "CGI_2026.md"
OUTPUT_PATH = ROOT_DIR / "data" / "processed" / "cgi_chunks.jsonl"
INVENTORY_PATH = ROOT_DIR / "data" / "processed" / "articles_inventory.txt"

EDITION_YEAR = 2026

# --------------------------------------------------
# 2. REPERAGE DES LIVRES DU CGI
# --------------------------------------------------

BOOKS = [
    {
        "name": "Livre premier",
        "pattern": re.compile(
            r"^\s{0,3}#{1,6}\s+\*{0,2}LIVRE\s+PREMIER\b",
            re.IGNORECASE
        ),
        "min_article": 1,
        "max_article": 209
    },
    {
        "name": "Livre II",
        "pattern": re.compile(
            r"^\s{0,3}#{1,6}\s+\*{0,2}LIVRE\s+II\b",
            re.IGNORECASE
        ),
        "min_article": 210,
        "max_article": 248
    },
    {
        "name": "Livre III",
        "pattern": re.compile(
            r"^\s{0,3}#{1,6}\s+\*{0,2}LIVRE\s+III\b",
            re.IGNORECASE
        ),
        "min_article": 249,
        "max_article": 303
    }
]

# --------------------------------------------------
# 3. MARQUEURS DE FIN DU CGI PRINCIPAL
# --------------------------------------------------

# Début des dispositions transitoires
TRANSITION_MARKER = re.compile(
    r"^\s{0,3}#{1,6}\s+\*{0,2}III\.\s*-\s*"
    r"Dates d[’']effet et mesures transitoires",
    re.IGNORECASE
)

# Début des annexes
ANNEXES_MARKER = re.compile(
    r"^\s{0,3}#{1,6}\s+\*{0,2}ANNEXES AU CODE GENERAL DES IMPOTS",
    re.IGNORECASE
)

# --------------------------------------------------
# 4. DETECTION DES TITRES D'ARTICLES
# --------------------------------------------------

ARTICLE_PATTERN = re.compile(
    r"^\s{0,3}#{1,6}\s+\*{0,2}ARTICLE\s+"
    r"(PREMIER|\d+)"
    r"(?:\s+(BIS|TER|QUATER|QUINQUIES|SEXIES|SEPTIES))?"
    r"(?:<sup[^>]*>[^<]*</sup>)?"
    r"\s*(?:[.\-–—:]|$)",
    re.IGNORECASE
)


def nettoyer_titre(titre):
    """Nettoie le titre destiné aux métadonnées."""

    titre = re.sub(r"^\s*#{1,6}\s*", "", titre)
    titre = titre.replace("**", "")
    titre = re.sub(
        r"<sup[^>]*>[^<]*</sup>",
        "",
        titre,
        flags=re.IGNORECASE
    )
    titre = re.sub(r"<[^>]+>", "", titre)

    return titre.strip()


def extraire_numero_article(titre):
    """Extrait le numéro et le suffixe de l'article."""

    texte = nettoyer_titre(titre)

    match = re.search(
        r"ARTICLE\s+(PREMIER|\d+)"
        r"(?:\s+(BIS|TER|QUATER|QUINQUIES|SEXIES|SEPTIES))?",
        texte,
        re.IGNORECASE
    )

    if not match:
        return None

    numero = match.group(1).lower()

    if numero == "premier":
        numero = "1"

    suffixe = match.group(2)

    if suffixe:
        numero += " " + suffixe.lower()

    return numero


def numero_principal(numero):
    """Retourne la partie numérique du numéro."""

    match = re.match(r"\d+", numero)

    if not match:
        return None

    return int(match.group())


# --------------------------------------------------
# 5. IDENTIFICATION DES ZONES DOCUMENTAIRES
# --------------------------------------------------

def identifier_livres(lignes):

    positions = {}

    for index, ligne in enumerate(lignes):

        for livre in BOOKS:

            if livre["pattern"].match(ligne):
                positions[livre["name"]] = index

    for livre in BOOKS:

        if livre["name"] not in positions:
            raise ValueError(
                f"Début introuvable : {livre['name']}"
            )

    debut_livre_3 = positions["Livre III"]

    # La fin du CGI principal est le premier marqueur rencontré.
    fins_possibles = []

    for index in range(debut_livre_3 + 1, len(lignes)):

        if TRANSITION_MARKER.match(lignes[index]):
            fins_possibles.append(index)

        if ANNEXES_MARKER.match(lignes[index]):
            fins_possibles.append(index)

    fin_document_principal = (
        min(fins_possibles)
        if fins_possibles
        else len(lignes)
    )

    bornes = []

    for i, livre in enumerate(BOOKS):

        debut = positions[livre["name"]]

        if i < len(BOOKS) - 1:
            fin = positions[BOOKS[i + 1]["name"]]
        else:
            fin = fin_document_principal

        bornes.append({
            "name": livre["name"],
            "start": debut,
            "end": fin,
            "min_article": livre["min_article"],
            "max_article": livre["max_article"]
        })

    return bornes


# --------------------------------------------------
# 6. EXTRACTION DES ARTICLES
# --------------------------------------------------

def construire_chunks():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {INPUT_PATH}"
        )

    texte = INPUT_PATH.read_text(encoding="utf-8")
    lignes = texte.splitlines()

    bornes = identifier_livres(lignes)

    articles = []

    for livre in bornes:

        candidats = []

        for index in range(livre["start"], livre["end"]):

            ligne = lignes[index]

            if ARTICLE_PATTERN.match(ligne):

                numero = extraire_numero_article(ligne)

                if not numero:
                    continue

                principal = numero_principal(numero)

                if principal is None:
                    continue

                if not (
                    livre["min_article"]
                    <= principal
                    <= livre["max_article"]
                ):
                    continue

                candidats.append({
                    "index": index,
                    "numero": numero,
                    "titre": nettoyer_titre(ligne)
                })

        for i, article in enumerate(candidats):

            debut = article["index"]

            if i < len(candidats) - 1:
                fin = candidats[i + 1]["index"]
            else:
                fin = livre["end"]

            contenu = "\n".join(
                lignes[debut:fin]
            ).strip()

            if not contenu:
                continue

            articles.append({
                "book": livre["name"],
                "article_number": article["numero"],
                "article_title": article["titre"],
                "source_file": "CGI_2026.pdf",
                "edition_year": EDITION_YEAR,
                "document_type": "cgi_main",
                "source_line_start": debut + 1,
                "source_line_end": fin,
                "text": contenu
            })

    return articles


# --------------------------------------------------
# 7. SAUVEGARDE JSONL ET INVENTAIRE
# --------------------------------------------------

def sauvegarder_chunks(articles):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fichier_jsonl_temp = OUTPUT_PATH.with_suffix(".tmp.jsonl")

    with fichier_jsonl_temp.open("w", encoding="utf-8") as fichier:

        for index, article in enumerate(articles, start=1):

            article["chunk_id"] = f"CGI2026_{index:04d}"

            fichier.write(
                json.dumps(article, ensure_ascii=False) + "\n"
            )

    fichier_jsonl_temp.replace(OUTPUT_PATH)

    fichier_inventaire_temp = INVENTORY_PATH.with_suffix(".tmp.txt")

    with fichier_inventaire_temp.open("w", encoding="utf-8") as fichier:

        fichier.write("INVENTAIRE DES ARTICLES DU CGI 2026\n")
        fichier.write("=" * 65 + "\n\n")

        for article in articles:

            fichier.write(
                f"{article['chunk_id']} | "
                f"{article['book']} | "
                f"Article {article['article_number']} | "
                f"Lignes {article['source_line_start']}-"
                f"{article['source_line_end']}\n"
            )

    fichier_inventaire_temp.replace(INVENTORY_PATH)


def auditer_chunks(articles):
    """Contrôle les doublons, éditions, métadonnées et couverture principale."""

    numeros = [
        str(article.get("article_number") or "").strip().lower()
        for article in articles
    ]

    compteurs = {}
    for numero in numeros:
        compteurs[numero] = compteurs.get(numero, 0) + 1

    doublons = sorted(
        numero for numero, compte in compteurs.items()
        if numero and compte > 1
    )

    editions = sorted({
        str(article.get("edition_year") or "")
        for article in articles
    })

    sources = sorted({
        str(article.get("source_file") or "")
        for article in articles
    })

    numeriques = {
        numero_principal(numero)
        for numero in numeros
        if numero_principal(numero) is not None
    }

    manquants_principaux = [
        str(numero)
        for numero in range(1, 304)
        if numero not in numeriques
    ]

    champs_requis = {
        "chunk_id",
        "article_number",
        "article_title",
        "book",
        "text",
        "source_file",
        "edition_year",
        "document_type",
        "source_line_start",
        "source_line_end",
    }

    articles_sans_metadonnees = [
        str(article.get("article_number") or "Inconnu")
        for article in articles
        if champs_requis.difference(article)
    ]

    return {
        "doublons": doublons,
        "editions": editions,
        "sources": sources,
        "manquants_principaux": manquants_principaux,
        "sans_metadonnees": articles_sans_metadonnees,
    }


# --------------------------------------------------
# 8. EXECUTION ET VERIFICATION
# --------------------------------------------------

def main():

    print("=== MOROCCOTAXAI : CHUNKING DU CGI 2026 ===")

    articles = construire_chunks()

    sauvegarder_chunks(articles)
    audit = auditer_chunks(articles)

    print("\n=== RESULTAT ===")
    print("Nombre total d'articles détectés :", len(articles))
    print("Éditions :", ", ".join(audit["editions"]))
    print("Sources :", ", ".join(audit["sources"]))
    print("Doublons :", audit["doublons"] or "aucun")
    print(
        "Articles principaux potentiellement absents :",
        audit["manquants_principaux"] or "aucun"
    )
    print(
        "Chunks sans métadonnées :",
        audit["sans_metadonnees"] or "aucun"
    )

    print("\n--- REPARTITION PAR LIVRE ---")

    for livre in BOOKS:

        nom = livre["name"]

        total = sum(
            1 for article in articles
            if article["book"] == nom
        )

        print(f"{nom} : {total} articles")

    print("\n--- EXEMPLES D'ARTICLES ---")

    for article in articles:

        if article["article_number"] in [
            "1", "210", "212", "213", "249", "303"
        ]:

            print(
                f"{article['book']} | "
                f"Article {article['article_number']} | "
                f"{article['article_title']}"
            )

    print("\n=== FICHIERS CREES ===")
    print("JSONL :", OUTPUT_PATH)
    print("Inventaire :", INVENTORY_PATH)


if __name__ == "__main__":
    main()
