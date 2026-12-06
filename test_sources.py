
from src.retrieval.hybrid_search import charger_systeme, rechercher_hybride

question = "Comment se déroule une vérification de comptabilité au Maroc selon le CGI 2026 ?"

print("\n1. CHARGEMENT DU SYSTEME")
articles, bm25, vector_store = charger_systeme()

print("\n2. RECHERCHE HYBRIDE")
documents = rechercher_hybride(
    question,
    articles,
    bm25,
    vector_store
)

print("\n3. INSPECTION DES RESULTATS")
print("Nombre de résultats :", len(documents))

for i, document in enumerate(documents, start=1):
    print("\n" + "=" * 80)
    print(f"DOCUMENT {i}")
    print("=" * 80)

    print("TYPE :", type(document))

    print("\nREPRESENTATION COMPLETE :")
    print(repr(document))

    if isinstance(document, dict):
        print("\nCLES DU DICTIONNAIRE :")
        print(list(document.keys()))

    elif hasattr(document, "__dict__"):
        print("\nATTRIBUTS DE L'OBJET :")
        print(vars(document))
