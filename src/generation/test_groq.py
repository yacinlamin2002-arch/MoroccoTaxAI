import os
import sys


def main():
    if os.environ.get("MOROCCOTAXAI_ALLOW_GROQ_DIAGNOSTIC") != "1":
        print(
            "Diagnostic Groq désactivé. Définissez "
            "MOROCCOTAXAI_ALLOW_GROQ_DIAGNOSTIC=1 pour l'activer explicitement."
        )
        return 2

    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

    from src.generation.answer_generator import obtenir_client, MODEL_NAME

    client = None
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
                    "content": "Explique brièvement le contrôle fiscal selon le CGI 2026.",
                },
            ],
            temperature=0.1,
            max_completion_tokens=300,
        )
    except Exception as error:
        print("Échec du diagnostic Groq :", type(error).__name__)
        return 1
    finally:
        if client is not None:
            client.close()

    choices = getattr(response, "choices", None) or []
    answer = (
        getattr(getattr(choices[0], "message", None), "content", None)
        if choices
        else None
    )
    if not answer or not answer.strip():
        print("Réponse Groq vide.")
        return 1

    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())