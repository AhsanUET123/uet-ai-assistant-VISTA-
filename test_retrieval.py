
from app.retrieval.search import DocumentRetriever


def main():
    retriever = DocumentRetriever()

    query = input("Enter your question: ")

    results = retriever.search(
        query=query,
        limit=3,
    )

    print()
    print("=" * 60)
    print("SEARCH RESULTS")
    print("=" * 60)

    if not results:
        print("No results found.")
        return

    for index, result in enumerate(results, start=1):
        print()
        print(f"Result {index}")
        print("-" * 60)

        print("Score:", result["score"])
        print("Source:", result["source"])
        print("Page:", result["page_number"])

        print()
        print("Text:")
        print(result["text"])


if __name__ == "__main__":
    main()
