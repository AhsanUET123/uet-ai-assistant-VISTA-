
import os

from dotenv import load_dotenv
from google import genai


def main():
    # Load variables from .env
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set in .env.")

    client = genai.Client(api_key=api_key)

    interaction = client.interactions.create(
        model="gemini-3.6-flash",
        input="Say hello to the UET AI Assistant in one sentence.",
    )

    print("Gemini response:")
    print(interaction.output_text)


if __name__ == "__main__":
    main()
