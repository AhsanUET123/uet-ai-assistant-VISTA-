from app.generation.rag import RAGPipeline


def main():
    rag = RAGPipeline(retrieval_limit=20)

    question = input("Ask a question about the document: ")

    result = rag.answer(question)

    print()
    print("=" * 60)
    print("UET AI ASSISTANT")
    print("=" * 60)

    print()
    print("Answer:")
    print(result["answer"])

    print()
    print("Sources:")

    for source in result["sources"]:
        print(
            f"- {source['source']} "
            f"(Page {source['page_number']})"
        )


if __name__ == "__main__":
    main()