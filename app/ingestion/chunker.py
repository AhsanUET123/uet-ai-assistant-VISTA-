
import re


def chunk_text(
    text: str,
    chunk_size: int = 100,
    overlap: int = 2,
) -> list[str]:
    """
    Split text into sentence-aware chunks.

    Args:
        text: Cleaned document text.
        chunk_size: Approximate maximum number of words per chunk.
        overlap: Number of sentences shared between chunks.

    Returns:
        A list of text chunks.
    """

    if not text.strip():
        return []

    # Split text into sentences while keeping the punctuation.
    sentences = re.split(
        r"(?<=[.!?])\s+",
        text.strip()
    )

    sentences = [sentence.strip() for sentence in sentences if sentence.strip()]

    chunks = []
    current_sentences = []
    current_word_count = 0

    for sentence in sentences:
        sentence_word_count = len(sentence.split())

        # If adding the sentence would exceed the target size,
        # save the current chunk first.
        if (
            current_sentences
            and current_word_count + sentence_word_count > chunk_size
        ):
            chunks.append(" ".join(current_sentences))

            # Keep the last few sentences as overlap.
            current_sentences = current_sentences[-overlap:]
            current_word_count = sum(
                len(s.split()) for s in current_sentences
            )

        current_sentences.append(sentence)
        current_word_count += sentence_word_count

    # Add the final chunk.
    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return chunks
