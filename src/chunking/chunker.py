import json
import re
from collections import Counter
from pathlib import Path

# ============================================================
# 1. CONFIGURATION ET CHEMINS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT_DIR / "data" / "processed" / "CGI_2026.md"
OUTPUT_PATH = ROOT_DIR / "data" / "processed" / "cgi_chunks.jsonl"
INVENTORY_PATH = ROOT_DIR / "data" / "processed" / "articles_inventory.txt"

EDITION_YEAR = 2026
SOURCE_FILE = "CGI_2026.pdf"
DOCUMENT_TYPE = "cgi_main"

# Suffixes d'articles reconnus dans le CGI marocain
SUFFIXES = (
    "BIS",
    "TER",
    "QUATER",
    "QUINQUIES",
    "SEXIES",
    "SEPTIES",
    "OCTIES",
    "NONIES",
    "DECIES",
)

SUFFIX_UNION = "|".join(SUFFIXES)
SUFFIX_PATTERN = rf"(?:\s*({SUFFIX_UNION})\b)?"

# ============================================================
# 2. IDENTIFICATION DES LIVRES DU CGI
# ============================================================

BOOKS = [
    {
        "name": "Livre premier",
        "pattern": re.compile(
            r"^\s{0,3}(?:#{1,6}\s+)?\*{0,2}LIVRE\s+(?:PREMIER|I\b|1\b)\*{0,2}\s*(?:[:.\-–—]|$)",
            re.IGNORECASE,
        ),
        "min_article": 1,
        "max_article": 209,
    },
    {
        "name": "Livre II",
        "pattern": re.compile(
            r"^\s{0,3}(?:#{1,6}\s+)?\*{0,2}LIVRE\s+(?:II|DEUX)\*{0,2}\s*(?:[:.\-–—]|$)",
            re.IGNORECASE,
        ),
        "min_article": 210,
        "max_article": 248,
    },
    {
        "name": "Livre III",
        "pattern": re.compile(
            r"^\s{0,3}(?:#{1,6}\s+)?\*{0,2}LIVRE\s+(?:III|TROIS)\*{0,2}\s*(?:[:.\-–—]|$)",
            re.IGNORECASE,
        ),
        "min_article": 249,
        "max_article": 320,
    },
]

# ============================================================
# 3. MARQUEURS DE FIN DU CGI PRINCIPAL
# ============================================================

TRANSITION_MARKER = re.compile(
    r"^\s{0,3}(?:#{1,6}\s+)?\*{0,2}(?:III\s*\.\s*[-–—]?\s*)?"
    r"Dates?\s+d['’]effet\s+et\s+mesures\s+transitoires\b",
    re.IGNORECASE,
)

ANNEXES_MARKER = re.compile(
    r"^\s{0,3}(?:#{1,6}\s+)?\*{0,2}ANNEXES\s+"
    r"AU\s+CODE\s+G[EÉ]N[EÉ]RAL\s+DES\s+IMP[OÔ]TS\b",
    re.IGNORECASE,
)

# ============================================================
# 4. NORMALISATION DES TITRES
# ============================================================


def normaliser_titre(titre):
    """
    Normalise un titre Markdown/HTML.

    IMPORTANT :
    Le contenu des balises <sup> est conservé.
    Exemple :
        ARTICLE 191<sup>bis</sup>
    devient :
        ARTICLE 191 bis
    """
    if not isinstance(titre, str):
        return ""

    # Retirer les marqueurs de titres Markdown
    titre = re.sub(r"^\s*#{1,6}\s*", "", titre)

    # Conserver le contenu des balises exposants
    def traiter_exposant(match):
        contenu = match.group(1)
        contenu = re.sub(r"<[^>]+>", "", contenu)
        contenu = contenu.replace("*", "").replace("_", "")
        contenu = contenu.strip()

        if contenu.isdigit():
            return ""

        if contenu.casefold() in {
            suffixe.casefold() for suffixe in SUFFIXES
        } | {"er"}:
            return f" {contenu} "

        return f" {contenu} "

    titre = re.sub(
        r"<sup\b[^>]*>(.*?)</sup>",
        traiter_exposant,
        titre,
        flags=re.IGNORECASE | re.DOTALL,
    )

    # Retirer les autres balises HTML
    titre = re.sub(r"<[^>]+>", "", titre)

    # Retirer les marqueurs Markdown gras/italique
    titre = titre.replace("**", "").replace("__", "")
    titre = titre.replace("*", "").replace("_", "")

    # Normaliser les espaces
    titre = re.sub(r"\s+", " ", titre)

    return titre.strip()


def nettoyer_titre(titre):
    """Nettoie le titre destiné aux métadonnées."""
    return normaliser_titre(titre)


# ============================================================
# 5. DÉTECTION DES TITRES D'ARTICLES
# ============================================================

ARTICLE_HEADER_RE = re.compile(
    r"^ARTICLE\s+"
    r"(PREMIER|1\s*er|\d+)"
    + SUFFIX_PATTERN
    + r"\s*(?:[.\-–—:]|$)",
    re.IGNORECASE,
)


def est_titre_article(titre):
    """
    Vérifie si une ligne est un véritable titre d'article.
    Les suffixes placés dans <sup> sont conservés.
    """
    titre_normalise = normaliser_titre(titre)
    return ARTICLE_HEADER_RE.match(titre_normalise) is not None


def extraire_numero_article(titre):
    """
    Extrait le numéro complet de l'article.

    Exemples :
        ARTICLE PREMIER           -> 1
        ARTICLE 1<sup>er</sup>    -> 1
        ARTICLE 191               -> 191
        ARTICLE 191 bis           -> 191 bis
        ARTICLE 191<sup>bis</sup> -> 191 bis
    """
    texte = normaliser_titre(titre)
    match = ARTICLE_HEADER_RE.match(texte)

    if not match:
        return None

    brut = re.sub(r"\s+", "", match.group(1).lower())
    numero = "1" if brut in {"premier", "1er"} else brut

    suffixe = match.group(2)
    if suffixe:
        numero += " " + suffixe.lower()

    return numero


def numero_principal(numero):
    """Retourne la partie numérique du numéro d'article."""
    if not numero:
        return None

    match = re.match(r"^\s*(\d+)", str(numero))
    if not match:
        return None

    return int(match.group(1))


def normaliser_numero(numero):
    """Normalise un numéro d'article pour les comparaisons."""
    if not numero:
        return ""

    numero = str(numero).strip().lower()
    return re.sub(r"\s+", " ", numero)


# ============================================================
# 6. IDENTIFICATION DES ZONES DOCUMENTAIRES
# ============================================================


def identifier_livres(lignes):
    """
    Identifie les positions des trois livres du CGI.

    La fin du CGI principal est déterminée par le premier
    marqueur de transition ou d'annexes rencontré après le
    début du Livre III.
    """
    positions = {}

    for index, ligne in enumerate(lignes):
        for livre in BOOKS:
            if livre["pattern"].match(ligne):
                if livre["name"] in positions:
                    raise ValueError(
                        f"Déclaration répétée du titre : {livre['name']} "
                        f"(ligne {index + 1})"
                    )
                positions[livre["name"]] = index

    # Vérifier la présence des trois livres
    for livre in BOOKS:
        if livre["name"] not in positions:
            raise ValueError(f"Début introuvable : {livre['name']}")

    # Vérifier l'ordre des livres
    positions_ordonnees = [positions[livre["name"]] for livre in BOOKS]
    if positions_ordonnees != sorted(positions_ordonnees):
        raise ValueError("Les livres du CGI ne sont pas dans l'ordre attendu.")

    debut_livre_3 = positions["Livre III"]
    fins_possibles = []

    for index in range(debut_livre_3 + 1, len(lignes)):
        if TRANSITION_MARKER.match(lignes[index]) or ANNEXES_MARKER.match(lignes[index]):
            fins_possibles.append(index)

    fin_document_principal = min(fins_possibles) if fins_possibles else len(lignes)

    bornes = []
    for i, livre in enumerate(BOOKS):
        debut = positions[livre["name"]]
        fin = (
            positions[BOOKS[i + 1]["name"]]
            if i < len(BOOKS) - 1
            else fin_document_principal
        )

        if fin <= debut:
            raise ValueError(f"Bornes incorrectes pour {livre['name']}.")

        bornes.append(
            {
                "name": livre["name"],
                "start": debut,
                "end": fin,
                "min_article": livre["min_article"],
                "max_article": livre["max_article"],
            }
        )

    return bornes


# ============================================================
# 7. EXTRACTION DES ARTICLES
# ============================================================


def construire_chunks():
    """
    Extrait un document par article du CGI principal.

    Les articles bis, ter, quater, etc. sont identifiés
    séparément de leur article de base.
    """
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Fichier introuvable : {INPUT_PATH}")

    texte = INPUT_PATH.read_text(encoding="utf-8-sig")
    lignes = texte.splitlines()

    bornes = identifier_livres(lignes)
    articles = []
    references_ignorees = []

    for livre in bornes:
        candidats = []
        dernier_principal = None

        for index in range(livre["start"], livre["end"]):
            ligne = lignes[index]

            if not est_titre_article(ligne):
                continue

            numero = extraire_numero_article(ligne)
            if not numero:
                continue

            principal = numero_principal(numero)
            if principal is None:
                continue

            # Vérifier la cohérence avec les bornes du livre
            if not (livre["min_article"] <= principal <= livre["max_article"]):
                continue

            # Ignorer les renvois internes à un article antérieur en début de ligne
            if dernier_principal is not None and principal < dernier_principal:
                references_ignorees.append(
                    {
                        "livre": livre["name"],
                        "ligne": index + 1,
                        "numero": numero,
                        "texte": ligne.strip(),
                    }
                )
                continue

            dernier_principal = principal
            candidats.append(
                {
                    "index": index,
                    "numero": numero,
                    "titre": nettoyer_titre(ligne),
                }
            )

        # Extraire le contenu de chaque article
        for i, article in enumerate(candidats):
            debut = article["index"]
            fin = candidats[i + 1]["index"] if i < len(candidats) - 1 else livre["end"]

            contenu = "\n".join(lignes[debut:fin]).strip()
            if not contenu:
                continue

            articles.append(
                {
                    "book": livre["name"],
                    "article_number": article["numero"],
                    "article_title": article["titre"],
                    "source_file": SOURCE_FILE,
                    "edition_year": EDITION_YEAR,
                    "document_type": DOCUMENT_TYPE,
                    "source_line_start": debut + 1,
                    "source_line_end": fin,
                    "text": contenu,
                }
            )

    # Attribuer des identifiants stables dans l'ordre d'extraction
    for index, article in enumerate(articles, start=1):
        article["chunk_id"] = f"CGI2026_{index:04d}"

    return articles, references_ignorees


# ============================================================
# 8. AUDIT DES CHUNKS
# ============================================================


def auditer_chunks(articles, references_ignorees=None):
    """
    Contrôle :
    - Les doublons de numéros complets.
    - L'édition et la source.
    - La couverture des articles principaux.
    - Les suffixes.
    - Les métadonnées.
    - La cohérence des lignes sources.
    """
    references_ignorees = references_ignorees or []

    numeros = [
        normaliser_numero(article.get("article_number"))
        for article in articles
    ]

    compteurs = Counter(numero for numero in numeros if numero)
    doublons = sorted(
        numero for numero, compte in compteurs.items() if compte > 1
    )

    editions = sorted(
        {str(article.get("edition_year") or "") for article in articles}
    )
    sources = sorted(
        {str(article.get("source_file") or "") for article in articles}
    )

    par_livre = {
        livre["name"]: sum(
            1 for article in articles if article.get("book") == livre["name"]
        )
        for livre in BOOKS
    }

    # Couverture des articles principaux (de 1 jusqu'au maximum détecté, min 303)
    numeriques = {
        numero_principal(numero)
        for numero in numeros
        if numero_principal(numero) is not None
    }
    borne_max_couverture = max(numeriques, default=303)
    manquants_principaux = [
        str(numero)
        for numero in range(1, borne_max_couverture + 1)
        if numero not in numeriques
    ]

    # Inventaire des suffixes détectés
    suffixes_regex = re.compile(rf"\s+(?:{SUFFIX_UNION})$", re.IGNORECASE)
    articles_suffixes = sorted(
        {
            numero
            for numero in numeros
            if numero and suffixes_regex.search(numero)
        }
    )

    # Métadonnées obligatoires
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

    articles_sans_metadonnees = []
    for article in articles:
        manquants = champs_requis.difference(article)
        if manquants:
            articles_sans_metadonnees.append(
                {
                    "article": article.get("article_number", "Inconnu"),
                    "champs_manquants": sorted(manquants),
                }
            )

    # Vérification des lignes et du contenu
    anomalies_lignes = []
    for article in articles:
        debut = article.get("source_line_start")
        fin = article.get("source_line_end")

        if (
            not isinstance(debut, int)
            or not isinstance(fin, int)
            or debut < 1
            or fin < debut
            or not str(article.get("text") or "").strip()
        ):
            anomalies_lignes.append(article.get("article_number", "Inconnu"))

    # Vérifier la validité syntaxique des numéros extraits
    validation_numero_re = re.compile(
        rf"\d+(?:\s+(?:{SUFFIX_UNION}))?",
        re.IGNORECASE,
    )
    numeros_invalides = [
        numero if numero else "Numéro vide"
        for numero in numeros
        if not numero or not validation_numero_re.fullmatch(numero)
    ]

    return {
        "total": len(articles),
        "par_livre": par_livre,
        "doublons": doublons,
        "editions": editions,
        "sources": sources,
        "manquants_principaux": manquants_principaux,
        "articles_suffixes": articles_suffixes,
        "sans_metadonnees": articles_sans_metadonnees,
        "anomalies_lignes": anomalies_lignes,
        "numeros_invalides": numeros_invalides,
        "references_ignorees": references_ignorees,
    }


# ============================================================
# 9. SAUVEGARDE SÉCURISÉE
# ============================================================


def sauvegarder_chunks(articles):
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    INVENTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    fichier_jsonl_temp = OUTPUT_PATH.with_suffix(".tmp.jsonl")
    fichier_inventaire_temp = INVENTORY_PATH.with_suffix(".tmp.txt")

    try:
        with fichier_jsonl_temp.open("w", encoding="utf-8", newline="\n") as fichier:
            for article in articles:
                fichier.write(json.dumps(article, ensure_ascii=False) + "\n")

        with fichier_inventaire_temp.open(
            "w", encoding="utf-8", newline="\n"
        ) as fichier:
            fichier.write("INVENTAIRE DES ARTICLES DU CGI 2026\n")
            fichier.write("=" * 65 + "\n\n")

            for article in articles:
                fichier.write(
                    f"{article['chunk_id']} | "
                    f"{article['book']} | "
                    f"Article {article['article_number']} | "
                    f"Lignes {article['source_line_start']}-{article['source_line_end']}\n"
                )

        fichier_jsonl_temp.replace(OUTPUT_PATH)
        fichier_inventaire_temp.replace(INVENTORY_PATH)

    finally:
        if fichier_jsonl_temp.exists():
            fichier_jsonl_temp.unlink()
        if fichier_inventaire_temp.exists():
            fichier_inventaire_temp.unlink()


# ============================================================
# 10. AFFICHAGE DE L'AUDIT
# ============================================================


def afficher_audit(audit):
    print("\n========== AUDIT DU CHUNKING ==========")
    print("Total des articles :", audit["total"])
    print("Éditions :", ", ".join(audit["editions"]) or "aucune")
    print("Sources :", ", ".join(audit["sources"]) or "aucune")
    print("Doublons :", audit["doublons"] or "aucun")
    print(
        "Articles principaux potentiellement absents :",
        audit["manquants_principaux"] or "aucun",
    )
    print("Articles avec suffixes :", audit["articles_suffixes"] or "aucun")
    print("Numéros invalides :", audit["numeros_invalides"] or "aucun")
    print("Métadonnées manquantes :", audit["sans_metadonnees"] or "aucune")
    print(
        "Anomalies de lignes ou de contenu :",
        audit["anomalies_lignes"] or "aucune",
    )
    print(
        "Citations internes ignorées :",
        len(audit["references_ignorees"]),
    )

    print("\n========== RÉPARTITION PAR LIVRE ==========")
    for nom, total in audit["par_livre"].items():
        print(f"{nom} : {total} articles")


# ============================================================
# 11. EXÉCUTION PRINCIPALE
# ============================================================


def main():
    print("==============================================")
    print(" MOROCCOTAXAI - CHUNKING DU CGI 2026")
    print("==============================================")

    articles, references_ignorees = construire_chunks()

    if not articles:
        raise RuntimeError(
            "Aucun article détecté. "
            "Les fichiers existants ne seront pas remplacés."
        )

    audit = auditer_chunks(articles, references_ignorees)
    afficher_audit(audit)

    erreurs_bloquantes = (
        audit["doublons"]
        or audit["sans_metadonnees"]
        or audit["anomalies_lignes"]
        or audit["numeros_invalides"]
    )

    if erreurs_bloquantes:
        raise RuntimeError(
            "Audit échoué : sauvegarde annulée. "
            "Corriger les anomalies avant de continuer."
        )

    sauvegarder_chunks(articles)

    print("\n========== EXEMPLES D'ARTICLES ==========")
    numeros_a_afficher = {"1", "210", "212", "213", "249", "303"}

    for article in articles:
        if article["article_number"] in numeros_a_afficher:
            print(
                f"{article['book']} | "
                f"Article {article['article_number']} | "
                f"{article['article_title']}"
            )

    print("\n========== FICHIERS CRÉÉS ==========")
    print("JSONL :", OUTPUT_PATH)
    print("Inventaire :", INVENTORY_PATH)
    print("\nChunking terminé.")


if __name__ == "__main__":
    main()