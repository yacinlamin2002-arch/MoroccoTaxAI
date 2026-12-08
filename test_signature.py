import inspect
import os
import sys
from pathlib import Path

# Résolution automatique de la racine du projet (contenant le dossier "src")
# pour éviter ModuleNotFoundError lors d'un lancement direct dans Visual Studio.
CURRENT_FILE = Path(__file__).resolve()
for parent in [CURRENT_FILE.parent, *CURRENT_FILE.parents]:
    if (parent / "src").is_dir():
        if str(parent) not in sys.path:
            sys.path.insert(0, str(parent))
        break

os.environ.setdefault("PYTHON_DOTENV_DISABLED", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.generation.answer_generator import generer_reponse


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    signature = inspect.signature(generer_reponse)
    docstring = inspect.getdoc(generer_reponse)
    fichier_source = inspect.getsourcefile(generer_reponse) or "Inconnu"
    _, ligne_debut = inspect.getsourcelines(generer_reponse)
    est_async = inspect.iscoroutinefunction(generer_reponse)

    print("===== INSPECTION DE GENERER_REPONSE =====")
    print(f"Fichier : {fichier_source} (ligne {ligne_debut})")
    print(f"Type : {'Asynchrone (async def)' if est_async else 'Synchrone (def)'}")

    print("\n===== SIGNATURE =====")
    print(f"generer_reponse{signature}")

    print("\n===== DÉTAIL DES PARAMÈTRES =====")
    if not signature.parameters:
        print("Aucun paramètre.")
    else:
        for nom, param in signature.parameters.items():
            annotation = (
                param.annotation
                if param.annotation is not inspect.Parameter.empty
                else "Non typé"
            )
            defaut = (
                repr(param.default)
                if param.default is not inspect.Parameter.empty
                else "Obligatoire"
            )
            print(f"- {nom} | Type : {annotation} | Défaut : {defaut}")

    print("\n===== DOCUMENTATION =====")
    print(docstring if docstring else "Aucune docstring définie.")


if __name__ == "__main__":
    main()