import requests

from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse


class WebCrawler:
    """
    Simple website crawler for collecting text from web pages.
    """

    def __init__(self, start_url: str, max_pages: int = 10):
        self.start_url = start_url
        self.max_pages = max_pages

        self.visited = set()
        self.pages = []

        parsed_url = urlparse(start_url)

        self.domain = parsed_url.netloc

    def is_same_domain(self, url: str) -> bool:
        """
        Only allow links from the same website.
        """

        parsed = urlparse(url)

        return parsed.netloc == self.domain

    def clean_url(self, url: str) -> str:
        """
        Remove fragments from URLs.
        """

        parsed = urlparse(url)

        return parsed._replace(
            fragment=""
        ).geturl()

    def extract_page(self, url: str) -> dict | None:
        """
        Download and extract useful text from one webpage.
        """

        try:

            response = requests.get(
                url,
                timeout=10,
                headers={
                    "User-Agent": (
                        "UET-AI-Assistant/1.0 "
                        "(Educational FYP crawler)"
                    )
                },
            )

            response.raise_for_status()

        except requests.RequestException as error:

            print(
                f"Could not access {url}: {error}"
            )

            return None


        # Only process HTML pages

        content_type = response.headers.get(
            "Content-Type",
            ""
        )

        if "text/html" not in content_type:

            return None


        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )


        # Remove elements that are not useful
        # for document retrieval.

        for element in soup(
            [
                "script",
                "style",
                "noscript",
                "nav",
                "footer",
                "header",
            ]
        ):

            element.decompose()


        title = ""

        if soup.title:

            title = soup.title.get_text(
                " ",
                strip=True
            )


        text = soup.get_text(
            "\n",
            strip=True
        )


        # Remove excessive blank lines

        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        text = "\n".join(lines)


        if not text:

            return None


        return {
            "url": url,
            "title": title,
            "text": text,
        }


    def get_links(self, url: str, html: str) -> list[str]:
        """
        Extract internal links from a webpage.
        """

        soup = BeautifulSoup(
            html,
            "html.parser"
        )

        links = []


        for link in soup.find_all("a", href=True):

            href = link["href"]

            absolute_url = urljoin(
                url,
                href
            )

            absolute_url = self.clean_url(
                absolute_url
            )


            if (
                absolute_url.startswith("http://")
                or absolute_url.startswith("https://")
            ):

                if self.is_same_domain(
                    absolute_url
                ):

                    links.append(
                        absolute_url
                    )


        return links


    def crawl(self) -> list[dict]:
        """
        Crawl the website and return extracted pages.
        """

        queue = [
            self.start_url
        ]


        while (
            queue
            and len(self.visited) < self.max_pages
        ):

            url = queue.pop(0)

            url = self.clean_url(url)


            if url in self.visited:

                continue


            self.visited.add(url)


            print(
                f"[{len(self.visited)}/{self.max_pages}] "
                f"Crawling: {url}"
            )


            try:

                response = requests.get(
                    url,
                    timeout=10,
                    headers={
                        "User-Agent": (
                            "UET-AI-Assistant/1.0 "
                            "(Educational FYP crawler)"
                        )
                    },
                )

                response.raise_for_status()

            except requests.RequestException as error:

                print(
                    f"  Failed: {error}"
                )

                continue


            content_type = response.headers.get(
                "Content-Type",
                ""
            )

            if "text/html" not in content_type:

                continue


            page = self.extract_page(url)


            if page:

                self.pages.append(page)

                print(
                    f"  ✓ Extracted "
                    f"{len(page['text'])} characters"
                )


            # Find more internal pages

            links = self.get_links(
                url,
                response.text
            )


            for link in links:

                if link not in self.visited:

                    if link not in queue:

                        queue.append(link)


        print()
        print(
            f"Crawling complete. "
            f"Pages collected: {len(self.pages)}"
        )

        return self.pages