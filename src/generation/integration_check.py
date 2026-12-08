
import os
from time import perf_counter

# ============================================================
# 1. CONFIGURATION
# ============================================================

GROQ_DIAGNOSTIC_ENV = "MOROCCOTAXAI_ALLOW_GROQ_DIAGNOSTIC"
QUESTION_TEST = (
    "Quels sont les pouvoirs de l'administration fiscale "
    "en matière de contrôle et de vérification de comptabilité "
    "selon les articles 210, 212 et 213 du CGI marocain ?"
)


# ============================================================
# 3. AFFICHAGE DES DOCUMENTS RETROUVES
# ============================================================

def afficher_documents(documents):
    from src.generation.answer_generator import extraire_donnees

    print("\n" + "=" * 75)
    print("DOCUMENTS JURIDIQUES RETROUVES")
    print("=" * 75)

    for index, resultat in enumerate(documents, start=1):

        contenu, metadata = extraire_donnees(resultat)

        print(f"\nDOCUMENT N° {index}")
        print("-" * 60)

        print(
            "Article :",
            metadata.get("article_number", "Non identifié")
        )

        print(
            "Titre :",
            metadata.get("article_title", "Non précisé")
        )

        print(
            "Livre :",
            metadata.get("book", "Non précisé")
        )

        print(
            "Édition :",
            metadata.get("edition_year", "Non précisée")
        )

        print(
            "Source :",
            metadata.get("source_file", "Non précisée")
        )

        print(
            "Score RRF :",
            metadata.get("rrf_score", "Non disponible")
        )

        print(
            "Contenu :",
            "Disponible" if contenu and contenu.strip() else "Vide"
        )

        if contenu:
            extrait = contenu[:350].replace("\n", " ")
            print("Extrait :", extrait, "...")

    print("\n" + "=" * 75)


# ============================================================
# 4. VERIFICATION DES ARTICLES ATTENDUS
# ============================================================

def verifier_articles(documents, articles_attendus):
    from src.generation.answer_generator import extraire_donnees

    numeros_retrouves = set()

    for resultat in documents:

        _, metadata = extraire_donnees(resultat)

        numero = metadata.get("article_number")

        if numero is not None:
            numeros_retrouves.add(str(numero).strip().lower())

    print("\nVERIFICATION DES ARTICLES")
    print("-" * 60)

    for numero in articles_attendus:

        if str(numero).strip().lower() in numeros_retrouves:
            print(f"[OK] Article {numero} retrouvé.")
        else:
            print(f"[ABSENT] Article {numero} non retrouvé.")

    return numeros_retrouves


# ============================================================
# 5. TEST COMPLET DU SYSTEME RAG
# ============================================================

def tester_assistant():
    from src.generation.answer_generator import generer_reponse
    from src.retrieval.hybrid_search import charger_systeme, rechercher_hybride

    print("\n" + "=" * 75)
    print("              MOROCCOTAXAI")
    print("             TEST D'INTEGRATION RAG")
    print("=" * 75)

    # CHARGEMENT DU SYSTEME

    debut_chargement = perf_counter()

    articles, bm25, vector_store = charger_systeme()

    temps_chargement = perf_counter() - debut_chargement

    print(
        f"\nTemps de chargement : {temps_chargement:.2f} secondes"
    )

    # QUESTION

    print("\nChoix du mode de test :")
    print("1. Question prédéfinie")
    print("2. Question personnalisée")

    choix = input("\nVotre choix (1 ou 2) : ").strip()

    if choix == "1":
        question = QUESTION_TEST
    elif choix == "2":
        question = input("\nPosez votre question fiscale : ").strip()
    else:
        print("Choix invalide.")
        return

    if not question:
        print("Question vide. Fin du test.")
        return

    print("\nQUESTION :")
    print(question)

    # RECHERCHE HYBRIDE

    print("\nRecherche hybride en cours...")

    debut_recherche = perf_counter()

    documents = rechercher_hybride(
        question,
        articles,
        bm25,
        vector_store
    )

    temps_recherche = perf_counter() - debut_recherche

    print(
        f"\nTemps de recherche : {temps_recherche:.2f} secondes"
    )

    if not documents:

        print("\nAucun document juridique pertinent retrouvé.")
        return

    print(f"\nNombre de documents récupérés : {len(documents)}")

    # AFFICHAGE DES SOURCES

    afficher_documents(documents)

    if choix == "1":
        verifier_articles(
            documents,
            ["210", "212", "213"]
        )

    # GENERATION DE LA REPONSE

    print("\nGénération de la réponse avec Groq...")

    debut_generation = perf_counter()

    reponse = generer_reponse(
        question,
        documents
    )

    temps_generation = perf_counter() - debut_generation

    # AFFICHAGE DE LA REPONSE

    print("\n" + "=" * 75)
    print("             REPONSE DE MOROCCOTAXAI")
    print("=" * 75)

    print("\n", reponse)

    # RAPPORT DE PERFORMANCE

    print("\n" + "=" * 75)
    print("             RAPPORT DU TEST")
    print("=" * 75)

    print(f"Articles dans le corpus : {len(articles)}")
    print(f"Documents récupérés : {len(documents)}")
    print(f"Temps de chargement : {temps_chargement:.2f} s")
    print(f"Temps de recherche : {temps_recherche:.2f} s")
    print(f"Temps de génération : {temps_generation:.2f} s")
    print(
        f"Temps total : "
        f"{temps_chargement + temps_recherche + temps_generation:.2f} s"
    )

    print("\nTest terminé.")


# ============================================================
# 6. EXECUTION
# ============================================================

if __name__ == "__main__":
    if os.environ.get(GROQ_DIAGNOSTIC_ENV) != "1":
        print(
            "Diagnostic Groq désactivé. Définissez "
            f"{GROQ_DIAGNOSTIC_ENV}=1 pour l'activer explicitement."
        )
        raise SystemExit(2)

    try:
        tester_assistant()

    except Exception as erreur:

        print("\n" + "=" * 75)
        print("ERREUR DU SYSTEME MOROCCOTAXAI")
        print("=" * 75)

        print(f"Type : {type(erreur).__name__}")
        raise SystemExit(1) from None
