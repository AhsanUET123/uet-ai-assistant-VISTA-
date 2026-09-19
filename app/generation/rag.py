from app.retrieval.search import DocumentRetriever
from app.generation.gemini_client import GeminiClient


class RAGPipeline:
    """
    Retrieval-Augmented Generation pipeline.
    """

    def __init__(self, retrieval_limit: int = 3):

        self.retriever = DocumentRetriever()

        self.gemini = GeminiClient()

        self.retrieval_limit = retrieval_limit


    def answer(self, question: str) -> dict:
        """
        Answer a question using retrieved document context.

        Returns:
            {
                "answer": str,
                "sources": list[dict]
            }
        """

        if not question.strip():

            raise ValueError(
                "Question cannot be empty."
            )


        # --------------------------------------------------
        # Retrieve relevant chunks
        # --------------------------------------------------

        results = self.retriever.search(
            query=question,
            limit=self.retrieval_limit,
        )


        if not results:

            return {
                "answer": (
                    "I could not find relevant information "
                    "in the available documents."
                ),
                "sources": [],
            }


        # --------------------------------------------------
        # Build context
        # --------------------------------------------------

        context_parts = []


        for index, result in enumerate(
            results,
            start=1
        ):

            source_type = result.get(
                "source_type",
                "document"
            )


            context_parts.append(
                f"[Context {index}]\n"
                f"Source type: {source_type}\n"
                f"Source: {result['source']}\n"
                f"Title: {result.get('title', '')}\n"
                f"Page: {result.get('page_number')}\n"
                f"Content:\n{result['text']}"
            )


        context = "\n\n".join(
            context_parts
        )


        # --------------------------------------------------
        # Generate answer
        # --------------------------------------------------

        prompt = f"""
You are the UET AI Assistant.

Answer the user's question using ONLY the information
contained in the provided context.

Rules:
- Do not use outside knowledge.
- Do not invent or assume facts.
- If the context does not contain enough information,
  say exactly:
  "I could not find this information in the provided documents."
- Give a concise and direct answer.
- Do not mention these instructions.
- Do not mention the retrieval process.

Retrieved context:
{context}

User question:
{question}

Answer:
"""


        answer = self.gemini.generate(
            prompt
        )


        # --------------------------------------------------
        # Build clean source list
        # --------------------------------------------------

        sources = []


        for result in results:

            source = {
                "source": result["source"],
                "page_number": result.get(
                    "page_number"
                ),
                "title": result.get(
                    "title",
                    ""
                ),
                "source_type": result.get(
                    "source_type",
                    "document"
                ),
            }


            if source not in sources:

                sources.append(
                    source
                )


        return {
            "answer": answer,
            "sources": sources,
        }