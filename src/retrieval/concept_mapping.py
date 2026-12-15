import re
import unicodedata
from dataclasses import dataclass

from src.retrieval.article_reference import normaliser_reference_article


@dataclass(frozen=True)
class ConceptRule:
    concept_id: str
    phrase_groups: tuple[tuple[str, ...], ...]
    required_articles: tuple[str, ...]
    related_articles: tuple[str, ...] = ()


@dataclass(frozen=True)
class ConceptMatches:
    concept_ids: tuple[str, ...]
    required_articles: tuple[str, ...]
    article_concepts: dict[str, tuple[str, ...]]
    related_articles: tuple[str, ...]
    related_article_concepts: dict[str, tuple[str, ...]]


CONCEPT_RULES = (

    ConceptRule(
        "taux_is_general",
        (
            ("impot sur les societes", "is"),
            ("taux", "taux normal", "taux applicable",
             "taux d imposition", "bareme"),
        ),
        ("19",),
    ),
    ConceptRule(
        "bareme_ir_general",
        (
            ("impot sur le revenu", "ir"),
            ("bareme", "taux progressif",
             "tranches", "taux d imposition",
             "taux"),
        ),
        ("73",),
    ),
    ConceptRule(
        "taux_tva",
        (
            ("tva", "taxe sur la valeur ajoutee"),
            ("taux normal", "taux reduit",
             "taux applicable", "taux"),
        ),
        ("99",),
    ),
    ConceptRule(
        "base_imposable_tva",
        (
            ("tva", "taxe sur la valeur ajoutee"),
            ("base imposable", "base d imposition",
             "assiette"),
        ),
        ("96",),
    ),
    ConceptRule(
        "deduction_tva",
        (
            ("tva", "taxe sur la valeur ajoutee"),
            ("droit a deduction", "tva deductible",
             "deduction de la tva"),
        ),
        ("101",),
    ),
    ConceptRule(
        "prorata_deduction_tva",
        (
            ("tva", "taxe sur la valeur ajoutee"),
            ("prorata", "prorata de deduction"),
        ),
        ("104",),
    ),
    ConceptRule(
        "cotisation_minimale",
        (("cotisation minimale",),),
        ("144",),
    ),
    ConceptRule(
        "droit_constatation",
        ((
            "droit de constatation",
            "droit des constatations",
            "constatation fiscale",
            "delais de constatation",
            "delai de constatation",
            "proces verbal de constatation",
            "pv de constatation",
        ),),
        ("210",),
    ),
    ConceptRule(
        "verification_comptabilite",
        (
            (
                "verification de comptabilite",
                "verification de la comptabilite",
                "verification comptable",
                "verifications de comptabilite",
                "avis de verification",
            ),
        ),
        ("212",),
    ),
    ConceptRule(
        "garanties_cloture_verification",
        (
            ("echange contradictoire", "echange oral contradictoire"),
            ("assistance", "conseil de son choix", "se faire assister"),
        ),
        ("212",),
    ),
    ConceptRule(
        "comparaison_constatation_verification",
        (
            (
                "droit de constatation",
                "droit des constatations",
                "constatation fiscale",
                "delais de constatation",
                "proces verbal de constatation",
            ),
            (
                "verification de comptabilite",
                "verification de la comptabilite",
                "verification comptable",
            ),
        ),
        ("210", "212"),
    ),
    ConceptRule(
        "suspensions_verification",
        (
            (
                "verification de comptabilite",
                "verification comptable",
                "duree maximale de verification",
                "duree de verification",
            ),
            ("suspension", "suspensions"),
        ),
        ("212",),
        ("214", "229"),
    ),
    ConceptRule(
        "suites_verification_rectification",
        (
            ("rectification", "rectifications", "redressement", "redressements"),
            (
                "suite",
                "suites",
                "envisage",
                "n en retient pas",
                "aucune rectification",
                "ne retient aucune rectification",
            ),
        ),
        ("212",),
        ("220",),
    ),
    ConceptRule(
        "procedure_acceleree_rectification",
        ((
            "procedure acceleree",
            "rectification acceleree",
        ),),
        ("221",),
    ),
    ConceptRule(
        "opposition_droit_constatation",
        (
            (
                "droit de constatation",
                "constatation fiscale",
                "droit de controle",
            ),
            (
                "opposition",
                "fait obstacle",
                "empeche le controle",
                "refus de controle",
            ),
        ),
        ("210",),
        ("191",),
    ),
    ConceptRule(
        "documents_manquants_verification",
        (
            (
                "documents manquent",
                "document manque",
                "pieces manquent",
                "piece manque",
                "documents manquants",
                "pieces manquantes",
                "pieces absentes",
                "documents absents",
                "delai pour les produire",
                "delai de production",
                "production de documents",
            ),
            (
                "verification de comptabilite",
                "verification comptable",
                "pendant une verification",
                "pendant la verification",
                "durant le controle",
                "pendant le controle",
                "controle fiscal",
            ),
        ),
        ("210",),
        ("219",),
    ),
    ConceptRule(
        "documents_non_presentes_verification",
        (
            (
                "ne les presente pas",
                "ne presente pas",
                "non presentation",
                "defaut de presentation",
                "refuse de presenter",
                "refuse de se soumettre",
            ),
            ("documents", "pieces", "pieces justificatives"),
            (
                "controle",
                "verification",
            ),
        ),
        ("210", "229"),
        ("191",),
    ),
    ConceptRule(
        "irregularites_graves_comptabilite",
        ((
            "irregularite grave",
            "irregularites graves",
            "valeur probante de la comptabilite",
        ),),
        ("213",),
    ),
    ConceptRule(
        "rejet_comptabilite",
        (
            (
                "rejet de comptabilite",
                "rejet de la comptabilite",
                "comptabilite rejetee",
                "comptabilite sans valeur probante",
            ),
        ),
        ("213",),
    ),
    ConceptRule(
        "obligations_comptables_generales",
        (
            (
                "obligations comptables",
                "obligation comptable",
                "obligations generales de comptabilite",
                "obligation generale de comptabilite",
                "tenue de la comptabilite",
                "tenir une comptabilite",
                "tenue comptable",
            ),
        ),
        ("145",),
    ),
    ConceptRule(
        "obligations_comptables_tva",
        (
            (
                "obligations comptables tva",
                "regles comptables tva",
                "comptabilite tva",
            ),
        ),
        ("118",),
        ("145",),
    ),
    ConceptRule(
        "regles_comptables_tva_activites_distinctes",
        (
            (
                "assujettis a la tva",
                "assujetti a la tva",
                "activites soumises a la tva",
            ),
            (
                "activites soumises a des regles differentes",
                "activites imposees differemment",
                "regles fiscales differentes",
            ),
        ),
        ("118",),
        ("145",),
    ),
    ConceptRule(
        "deductions_tva_activites_distinctes",
        (
            ("tva", "taxe sur la valeur ajoutee"),
            ("prorata", "deduction", "remboursement"),
        ),
        ("118",),
        ("104",),
    ),
    ConceptRule(
        "facturation_mentions_et_systeme",
        (
            ("factures", "facturation"),
            (
                "mentions",
                "systeme informatique",
                "facturation electronique",
            ),
        ),
        ("145",),
        ("119",),
    ),
    ConceptRule(
        "agences_voyage",
        (("agence de voyage", "agences de voyage"),),
        ("125 quater",),
    ),
    ConceptRule(
        "agences_voyage_base_imposable",
        (
            ("agence de voyage", "agences de voyage"),
            ("base imposable", "base d imposition", "marge", "commissions"),
        ),
        ("125 quater",),
        ("96",),
    ),
    ConceptRule(
        "conservation_documents_comptables",
        (
            ("conservation", "conserver", "archiver", "garder"),
            ("documents comptables", "pieces comptables", "factures"),
        ),
        ("211",),
    ),
    ConceptRule(
        "perte_documents_comptables",
        (
            (
                "perte de documents",
                "perte des documents",
                "documents perdus",
                "documents comptables perdus",
                "documents comptables sont perdus",
                "perdu les documents",
                "perdu des documents",
                "perte de pieces",
                "perte des pieces",
                "pieces perdues",
                "pieces comptables perdues",
                "pieces comptables sont perdues",
                "pieces sont perdues",
                "perd des pieces",
                "en cas de perte",
            ),
            (
                "documents comptables",
                "pieces comptables",
                "pieces justificatives",
                "pieces",
            ),
        ),
        ("211",),
    ),
    ConceptRule(
        "examen_situation_fiscale",
        (
            (
                "examen de l ensemble de la situation fiscale",
                "examen de la situation fiscale globale",
            ),
        ),
        ("216",),
        ("29",),
    ),
    ConceptRule(
        "defaut_presentation_documents_comptables",
        (
            ("taxation d office",),
            (
                "defaut de presentation",
                "non presentation",
                "ne presente pas",
                "ne les presente pas",
            ),
            ("documents", "pieces", "pieces justificatives"),
        ),
        ("229",),
        ("191",),
    ),
    ConceptRule(
        "documentation_entreprises_liees_etranger",
        (
            ("entreprises liees", "entreprise liee", "groupe multinational"),
            ("etranger", "internationale", "multinationale"),
            ("documents", "documentation", "fichier"),
        ),
        ("214",),
        ("210",),
    ),
    ConceptRule(
        "prix_transfert_entreprises_liees",
        (
            (
                "prix de transfert",
                "prix de transfert pratique",
                "benefices transferes",
                "transfert de benefices",
            ),
            (
                "entreprises liees",
                "entreprise liee",
                "liens de dependance",
                "lien de dependance",
            ),
        ),
        ("213", "214"),
    ),
    ConceptRule(
        "obligations_comptables_inventaire_format",
        (
            (
                "obligations generales de comptabilite",
                "obligation generale de comptabilite",
                "tenue de la comptabilite",
            ),
            ("inventaire", "inventaires"),
            ("format electronique", "support electronique"),
        ),
        ("145",),
    ),
    ConceptRule(
        "controle_biens_agricoles",
        (
            ("controle de la consistance", "consistance des biens"),
            ("revenus agricoles", "exploitation agricole"),
        ),
        ("215",),
    ),
)


def normaliser_expression(texte):
    texte = unicodedata.normalize("NFKD", str(texte or "").casefold())
    texte = "".join(
        caractere for caractere in texte
        if not unicodedata.combining(caractere)
    )
    return " ".join(re.findall(r"[\w]+", texte))


def trouver_articles_conceptuels(question):
    """Retourne les articles CGI associés aux expressions fiscales reconnues."""

    question_normalisee = f" {normaliser_expression(question)} "
    concepts = []
    articles = []
    concepts_par_article = {}
    articles_relies = []
    concepts_relies_par_article = {}

    for regle in CONCEPT_RULES:
        correspond = all(
            any(
                f" {normaliser_expression(expression)} " in question_normalisee
                for expression in groupe
            )
            for groupe in regle.phrase_groups
        )
        if not correspond:
            continue

        concepts.append(regle.concept_id)
        for numero in regle.required_articles:
            numero = normaliser_reference_article(numero)
            if numero not in articles:
                articles.append(numero)
            concepts_par_article.setdefault(numero, [])
            if regle.concept_id not in concepts_par_article[numero]:
                concepts_par_article[numero].append(regle.concept_id)

        for numero in regle.related_articles:
            numero = normaliser_reference_article(numero)
            if numero not in articles_relies:
                articles_relies.append(numero)
            concepts_relies_par_article.setdefault(numero, [])
            if regle.concept_id not in concepts_relies_par_article[numero]:
                concepts_relies_par_article[numero].append(regle.concept_id)

    articles_relies = [
        numero for numero in articles_relies
        if numero not in articles
    ]

    return ConceptMatches(
        concept_ids=tuple(concepts),
        required_articles=tuple(articles),
        article_concepts={
            numero: tuple(concepts_ids)
            for numero, concepts_ids in concepts_par_article.items()
        },
        related_articles=tuple(articles_relies),
        related_article_concepts={
            numero: tuple(concepts_ids)
            for numero, concepts_ids in concepts_relies_par_article.items()
            if numero in articles_relies
        },
    )
