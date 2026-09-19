from app.crawler.web_crawler import WebCrawler


def main():

    url = input(
        "Enter website URL to crawl: "
    ).strip()


    crawler = WebCrawler(
        start_url=url,
        max_pages=5,
    )


    pages = crawler.crawl()


    print()
    print("=" * 60)
    print("CRAWLER RESULTS")
    print("=" * 60)


    for index, page in enumerate(
        pages,
        start=1
    ):

        print()
        print(
            f"PAGE {index}"
        )

        print(
            f"Title: {page['title']}"
        )

        print(
            f"URL: {page['url']}"
        )

        print(
            f"Characters: "
            f"{len(page['text'])}"
        )

        print(
            "Preview:"
        )

        print(
            page["text"][:500]
        )

        print("-" * 60)


if __name__ == "__main__":
    main()