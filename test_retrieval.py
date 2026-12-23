from app.retrieval.search import DocumentRetriever


def main():
    print("=" * 70)
    print("MEETING-AWARE RETRIEVAL TEST")
    print("=" * 70)

    retriever = DocumentRetriever()

    question = input("\nAsk a question: ")

    results = retriever.search(
        query=question,
        limit=10,
    )

    print()
    print("=" * 70)
    print("RETRIEVED RESULTS")
    print("=" * 70)

    if not results:
        print("\nNo results found.")
        return

    for index, result in enumerate(results, start=1):
        print()
        print("-" * 70)
        print(f"RESULT {index}")
        print("-" * 70)

        print(f"Score: {result['score']:.4f}")
        print(f"Source: {result['source']}")
        print(f"Page: {result['page_number']}")
        print(f"Source Type: {result['source_type']}")

        print("\nText:")
        print(result["text"][:1500])


if __name__ == "__main__":
    main()