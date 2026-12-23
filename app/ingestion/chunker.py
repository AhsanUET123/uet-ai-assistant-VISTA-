
import re


def chunk_text(
    text: str,
    chunk_size: int = 400,
    overlap: int = 5,
) -> list[str]:
    """
    Split text into sentence-aware chunks.

    Args:
        text: Cleaned document text.
        chunk_size: Approximate maximum number of words per chunk.
        overlap: Number of sentences shared between consecutive chunks.

    Returns:
        A list of text chunks.
    """

    if not text or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")

    if overlap < 0:
        raise ValueError("overlap cannot be negative.")

    # Split text into sentences while keeping punctuation.
    sentences = re.split(
        r"(?<=[.!?])\s+",
        text.strip()
    )

    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    chunks = []
    current_sentences = []
    current_word_count = 0

    for sentence in sentences:

        sentence_word_count = len(sentence.split())

        # Save the current chunk if adding this sentence exceeds the limit.
        if (
            current_sentences
            and current_word_count + sentence_word_count > chunk_size
        ):
            chunks.append(" ".join(current_sentences))

            # Preserve the last few sentences as overlap.
            keep_count = min(overlap, len(current_sentences) - 1)

            if keep_count > 0:
                current_sentences = current_sentences[-keep_count:]
            else:
                current_sentences = []

            current_word_count = sum(
                len(s.split()) for s in current_sentences
            )

        current_sentences.append(sentence)
        current_word_count += sentence_word_count

    # Add the final chunk.
    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return chunks
