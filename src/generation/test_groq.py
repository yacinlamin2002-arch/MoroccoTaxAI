import os
import sys


def main():
    if os.environ.get("MOROCCOTAXAI_ALLOW_GROQ_DIAGNOSTIC") != "1":
        print(
            "Diagnostic Groq desactive. Definissez "
            "MOROCCOTAXAI_ALLOW_GROQ_DIAGNOSTIC=1 pour l'activer explicitement."
        )
        return 2

    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"

    from src.generation.answer_generator import obtenir_client, MODEL_NAME

    try:
        client = obtenir_client()
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": "Tu es un assistant spécialisé en fiscalité marocaine.",
                },
                {
                    "role": "user",
                    "content": "Explique brièvement ce qu'est le contrôle fiscal au Maroc.",
                },
            ],
            max_completion_tokens=300,
        )
    except Exception as error:
        print("Echec du diagnostic Groq :", type(error).__name__)
        return 1

    print("\n===== TEST GROQ =====")
    print(response.choices[0].message.content)
    print("\n===== TEST TERMINÉ =====")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())