
import os

from dotenv import load_dotenv
from google import genai


class GeminiClient:
    """
    Handles communication with the Gemini API.
    """

    def __init__(self):
        # Load environment variables from .env
        load_dotenv()

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. "
                "Add it to the .env file."
            )

        self.client = genai.Client(api_key=api_key)
        self.model = "gemini-3.6-flash"

    def generate(self, prompt: str) -> str:
        """
        Generate a response from Gemini.

        Args:
            prompt: Prompt to send to Gemini.

        Returns:
            Generated text response.
        """

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        interaction = self.client.interactions.create(
            model=self.model,
            input=prompt,
        )

        return interaction.output_text
