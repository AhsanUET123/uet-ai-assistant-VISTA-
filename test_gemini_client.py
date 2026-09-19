
from app.generation.gemini_client import GeminiClient


def main():
    gemini = GeminiClient()

    response = gemini.generate(
        "What is Retrieval-Augmented Generation? "
        "Explain it in two simple sentences."
    )

    print("Gemini response:")
    print(response)


if __name__ == "__main__":
    main()
