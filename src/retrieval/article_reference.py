import re
import unicodedata


_SUFFIX_PATTERN = (
    r"bis|ter|quater|quinquies|sexies|septies"
)
_ARTICLE_MARKER = re.compile(
    r"\b(?:articles?|arts?)\s*\.?\s*[:\-]?\s*",
    re.IGNORECASE,
)
_ARTICLE_REFERENCE = re.compile(
    rf"(?P<number>premier|1\s*er|\d+)"
    rf"(?:\s*[- ]?\s*(?P<suffix>{_SUFFIX_PATTERN}))?(?!\w)",
    re.IGNORECASE,
)
_LIST_SEPARATOR = re.compile(
    r"\s*(?:[,;/]|\bet\b|\band\b)\s*",
    re.IGNORECASE,
)
_RANGE_SEPARATOR = re.compile(
    r"\s*(?:\ba\b|\bjusqu[' ]?a\b)\s*",
    re.IGNORECASE,
)


def _plier_texte(texte):
    texte = str(texte or "")
    texte = re.sub(
        r"<sup\b[^>]*>\s*\**\d+\**\s*</sup>",
        "",
        texte,
        flags=re.IGNORECASE,
    )
    texte = unicodedata.normalize("NFKC", texte).casefold()
    texte = texte.replace("’", "'").replace("`", "'")
    texte = unicodedata.normalize("NFKD", texte)
    return "".join(
        caractere for caractere in texte
        if not unicodedata.combining(caractere)
    )


def normaliser_reference_article(reference):
    """Canonicalise un numéro d'article sans confondre ses suffixes."""
    texte = _plier_texte(reference).strip()
    texte = re.sub(r"^(?:articles?|arts?)\.?\s*", "", texte)
    texte = re.sub(r"[\s\-]+", " ", texte).strip(" .:")
    correspondance = re.fullmatch(
        rf"(?P<number>premier|1\s*er|\d+)\s*(?P<suffix>{_SUFFIX_PATTERN})?",
        texte,
    )
    if correspondance:
        numero = correspondance.group("number")
        if numero == "premier" or re.fullmatch(r"1\s*er", numero):
            numero = "1"
        suffixe = correspondance.group("suffix")
        return f"{numero} {suffixe}" if suffixe else numero
    return texte


def _ajouter_reference(numeros, numero, suffixe):
    reference = normaliser_reference_article(
        f"{numero} {suffixe or ''}"
    )
    if reference and reference not in numeros:
        numeros.append(reference)


def _ajouter_plage(numeros, debut, fin):
    debut = int(debut)
    fin = int(fin)
    if 0 < debut <= fin and fin - debut <= 500:
        for numero in range(debut, fin + 1):
            reference = str(numero)
            if reference not in numeros:
                numeros.append(reference)


def _extraire_sequence(texte, debut):
    numeros = []
    position = debut

    while True:
        correspondance = _ARTICLE_REFERENCE.match(texte, position)
        if not correspondance:
            break

        numero = correspondance.group("number")
        suffixe = correspondance.group("suffix")
        _ajouter_reference(numeros, numero, suffixe)
        position = correspondance.end()

        plage = _RANGE_SEPARATOR.match(texte, position)
        if plage:
            fin = _ARTICLE_REFERENCE.match(texte, plage.end())
            if not fin:
                break
            if (
                numero.isdigit()
                and fin.group("number").isdigit()
                and suffixe is None
                and fin.group("suffix") is None
            ):
                _ajouter_plage(numeros, numero, fin.group("number"))
            else:
                _ajouter_reference(
                    numeros,
                    fin.group("number"),
                    fin.group("suffix"),
                )
            position = fin.end()
            continue

        separateur = _LIST_SEPARATOR.match(texte, position)
        if not separateur:
            break
        position = separateur.end()

    return numeros


def extraire_references_articles(texte):
    """Extrait et canonicalise les références explicites dans un texte."""
    texte_normalise = _plier_texte(texte)
    numeros = []

    for marqueur in _ARTICLE_MARKER.finditer(texte_normalise):
        for numero in _extraire_sequence(
            texte_normalise,
            marqueur.end(),
        ):
            if numero not in numeros:
                numeros.append(numero)

    return numeros
