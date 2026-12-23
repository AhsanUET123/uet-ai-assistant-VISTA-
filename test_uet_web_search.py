from app.web_search.uet_web_search import UETWebSearch


def main():

    search = UETWebSearch()

    question = input(
        "Enter your question: "
    ).strip()

    result = search.search(
        question
    )

    print()
    print("=" * 60)
    print("UET WEB SEARCH RESULT")
    print("=" * 60)

    print()
    print("Answer:")
    print(result["answer"])

    print()
    print("Found:", result["found"])

    print()
    print("Sources:")

    for source in result["sources"]:

        print(
            f"- {source['title']}"
        )

        print(
            f"  {source['url']}"
        )


if __name__ == "__main__":
    main()