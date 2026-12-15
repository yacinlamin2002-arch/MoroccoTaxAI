
import hashlib
import json
import time
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TTL = 86400
MAX_ENTRIES = 100

FILES = (
    "data/processed/cgi_chunks.jsonl",
    "src/generation/answer_generator.py",
    "src/retrieval/concept_mapping.py",
    "src/retrieval/hybrid_search.py",
    "src/retrieval/article_reference.py",
    "vector_store/cgi_2026/index.faiss",
    "vector_store/cgi_2026/index.pkl",
)


def version_documentaire():
    versions = []

    for name in FILES:
        path = ROOT / name
        stat = path.stat()
        versions.append((name, stat.st_size, stat.st_mtime_ns))

    return versions


def cle_cache(question, modele):
    contenu = json.dumps(
        {
            "question": question.strip(),
            "modele": modele,
            "version": version_documentaire(),
        },
        ensure_ascii=False,
        sort_keys=True,
    )

    return hashlib.sha256(
        contenu.encode("utf-8")
    ).hexdigest()


def reponse_valide(resultat):
    return (
        bool(str(resultat.get("answer") or "").strip())
        and bool(resultat.get("sources_used"))
        and not resultat.get("error_details")
        and not resultat.get("missing_required_articles")
        and not resultat.get("error")
    )


def lire_cache(cache, cle, maintenant=None):
    maintenant = time.time() if maintenant is None else maintenant

    entree = cache.get(cle)

    if entree is None:
        return None

    if maintenant - entree["date"] >= TTL:
        cache.pop(cle, None)
        return None

    return deepcopy(entree["contenu"])


def enregistrer_cache(
    cache, cle, resultat, documents, maintenant=None
):
    if not reponse_valide(resultat):
        return False

    maintenant = time.time() if maintenant is None else maintenant

    for ancienne_cle in list(cache):
        if maintenant - cache[ancienne_cle]["date"] >= TTL:
            cache.pop(ancienne_cle, None)

    if cle not in cache and len(cache) >= MAX_ENTRIES:
        ancienne = min(cache, key=lambda k: cache[k]["date"])
        cache.pop(ancienne, None)

    cache[cle] = {
        "date": maintenant,
        "contenu": deepcopy({
            "resultat": resultat,
            "documents": documents,
        }),
    }

    return True
