
from src.retrieval.hybrid_search import charger_articles

articles = charger_articles()

article = next(
    a for a in articles
    if str(a["article_number"]) == "99"
)

texte = article["text"]
mots = ["voiture", "véhicule", "location", "louage"]

print("ARTICLE 99 — RECHERCHE DES DISPOSITIONS PARTICULIÈRES")

for mot in mots:

    print("\n" + "=" * 60)
    print("RECHERCHE :", mot)
    print("=" * 60)

    position = 0
    trouve = False

    while True:

        position = texte.lower().find(mot, position)

        if position == -1:
            break

        trouve = True

        debut = max(0, position - 300)
        fin = min(len(texte), position + 1000)

        print(texte[debut:fin])
        print("\n---")

        position += len(mot)

    if not trouve:
        print("Aucune occurrence trouvée.")
