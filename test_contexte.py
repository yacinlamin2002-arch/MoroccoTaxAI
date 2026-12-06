
from src.retrieval.hybrid_search import (
    charger_systeme,
    rechercher_hybride
)

from src.generation.answer_generator import construire_contexte


# QUESTION DE TEST
question = (
    "Comment se déroule une vérification de comptabilité "
    "au Maroc selon le CGI 2026 ?"
)


# 1. CHARGEMENT DU SYSTEME
print("\n1. Chargement du système...")

articles, bm25, vector_store = charger_systeme()


# 2. RECHERCHE HYBRIDE
print("\n2. Recherche hybride...")

docs = rechercher_hybride(
    question,
    articles,
    bm25,
    vector_store
)

print(f"\nDocuments récupérés : {len(docs)}")


# 3. CONSTRUCTION DU CONTEXTE
print("\n3. Construction du contexte juridique...")

contexte = construire_contexte(
    docs,
    question
)


# 4. VERIFICATION DU CONTEXTE
print("\n4. Résultats du test...")

print(f"Longueur du contexte : {len(contexte)} caractères")


# 5. AFFICHAGE DES SOURCES
print("\n===== APERÇU DU CONTEXTE =====\n")

if contexte.strip():

    print(contexte[:5000])

    print("\n\n===== TEST REUSSI =====")
    print("Le contexte juridique a été construit.")

else:

    print("ERREUR : Le contexte est vide.")
    print("Vérifier la fonction construire_contexte().")


print("\n===== FIN DU TEST =====")
