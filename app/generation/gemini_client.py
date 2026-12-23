
import os
import re
import time

from dotenv import load_dotenv
from groq import Groq


class GeminiClient:
    """
    Handles answer generation using Groq.
    Class name retained for compatibility with existing RAG imports.
    """

    def __init__(self):
        load_dotenv()

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. Add it to the .env file."
            )

        self.client = Groq(
            api_key=api_key,
            timeout=30.0,
            max_retries=0,
        )

        self.model = "openai/gpt-oss-120b"

    def generate(self, prompt: str) -> str:
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        max_attempts = 3

        for attempt in range(max_attempts):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    max_completion_tokens=2048,
                )

                answer = response.choices[0].message.content

                if not answer:
                    raise RuntimeError(
                        "Groq returned an empty response."
                    )

                return answer.strip()

            except Exception as error:
                error_message = str(error)

                is_rate_limit = (
                    "rate_limit_exceeded" in error_message
                    or "Rate limit reached" in error_message
                )

                # Do not retry unrelated errors.
                if not is_rate_limit:
                    raise

                # Stop after the final attempt.
                if attempt == max_attempts - 1:
                    raise

                # Extract Groq's suggested retry time.
                match = re.search(
                    r"Please try again in ([\d.]+)s",
                    error_message,
                )

                wait_seconds = (
                    float(match.group(1)) + 0.5
                    if match
                    else 3.0
                )

                print(
                    f"[Groq] Rate limit reached. "
                    f"Attempt {attempt + 1}/{max_attempts}. "
                    f"Retrying in {wait_seconds:.1f} seconds..."
                )

                time.sleep(wait_seconds)
