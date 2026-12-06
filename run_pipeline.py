from src.chunking.chunker import main as chunker_main
from src.embeddings.build_vector_store import construire_base_vectorielle


def main():
    print("=== PIPELINE MOROCCOTAXAI ===")
    chunker_main()
    construire_base_vectorielle()
    print("=== PIPELINE TERMINÉ ===")


if __name__ == "__main__":
    main()
