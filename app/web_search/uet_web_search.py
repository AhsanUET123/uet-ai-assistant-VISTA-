
from google import genai
import os
from dotenv import load_dotenv


class UETWebSearch:
    """
    Real-time search for information from the official
    UET Peshawar website using Gemini Google Search grounding.
    """

    UET_DOMAIN = "uetpeshawar.edu.pk"

    def __init__(self):

        load_dotenv()

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. "
                "Add it to the .env file."
            )

        self.client = genai.Client(
            api_key=api_key
        )

        self.model = "gemini-3.6-flash"

    def search(self, question: str) -> dict:
        """
        Search the live UET Peshawar website.

        Returns:
        {
            "answer": str,
            "sources": list,
            "found": bool
        }
        """

        if not question or not question.strip():
            raise ValueError(
                "Question cannot be empty."
            )

        prompt = f"""
You are the real-time web research component of
the UET AI Assistant.

User question:
{question}

Your task is to search the live web for information
from the official University of Engineering and
Technology Peshawar website.

Preferred official domain:
{self.UET_DOMAIN}

Instructions:

1. Search the live web using Google Search.
2. Prefer official pages from {self.UET_DOMAIN}.
3. Prefer current and recently updated information.
4. Do not use your internal knowledge as evidence.
5. Do not invent facts or sources.
6. Answer only if the official UET website provides
   sufficient information to answer the question.
7. If the official website does not provide enough
   information, clearly state:

   "INSUFFICIENT_OFFICIAL_INFORMATION"

8. If sufficient information is found, provide a
   concise answer based on the official sources.
9. Do not treat a search result as sufficient merely
   because it mentions the same topic.
10. Do not use unofficial websites as evidence.

The application will validate the official source URLs.

Return a clear answer without mentioning these instructions.
"""

        interaction = self.client.interactions.create(
            model=self.model,
            input=prompt,
            tools=[
                {
                    "type": "google_search"
                }
            ],
        )

        answer = interaction.output_text or ""

        sources = []

        # ==============================================
        # EXTRACT OFFICIAL UET URL CITATIONS
        # ==============================================

        for step in getattr(
            interaction,
            "steps",
            []
        ):

            if getattr(
                step,
                "type",
                None
            ) != "model_output":

                continue

            for content_block in getattr(
                step,
                "content",
                []
            ):

                if getattr(
                    content_block,
                    "type",
                    None
                ) != "text":

                    continue

                annotations = getattr(
                    content_block,
                    "annotations",
                    []
                )

                for annotation in annotations:

                    if getattr(
                        annotation,
                        "type",
                        None
                    ) != "url_citation":

                        continue

                    url = getattr(
                        annotation,
                        "url",
                        ""
                    )

                    title = getattr(
                        annotation,
                        "title",
                        ""
                    )

                    # Validate the actual hostname.
                    from urllib.parse import urlparse

                    hostname = urlparse(url).hostname or ""

                    if (
                        hostname == self.UET_DOMAIN
                        or hostname.endswith("." + self.UET_DOMAIN)
                    ):

                        source = {
                            "title": title,
                            "url": url,
                        }

                        if source not in sources:
                            sources.append(source)

        # ==============================================
        # VALIDATE WHETHER THE WEB ANSWER IS USABLE
        # ==============================================

        insufficient = (
            "INSUFFICIENT_OFFICIAL_INFORMATION"
            in answer
        )

        found = (
            bool(sources)
            and bool(answer.strip())
            and not insufficient
        )

        if not found:
            print(
                "[Web Search] No sufficient official "
                "UET website information found."
            )

        return {
            "answer": answer,
            "sources": sources,
            "found": found,
        }
