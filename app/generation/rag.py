
from app.retrieval.search import DocumentRetriever
from app.generation.gemini_client import GeminiClient


class RAGPipeline:
    """
    VISTA retrieval pipeline.

    Modes:
    1. documents - Search indexed PDFs and meeting minutes.
    2. website   - Search indexed UET website pages.
    3. combined  - Search both indexed documents and website pages.
    """

    VALID_MODES = {"documents", "website", "combined"}

    def __init__(self, retrieval_limit: int = 8):
        self.retriever = DocumentRetriever()
        self.gemini = GeminiClient()
        self.retrieval_limit = retrieval_limit

    def answer(self, question: str, mode: str = "documents") -> dict:

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if mode not in self.VALID_MODES:
            raise ValueError(
                f"Invalid search mode: {mode}. "
                f"Choose from {self.VALID_MODES}."
            )

        question = question.strip()

        print(f"\n[{mode.upper()} RETRIEVAL]")

        # Documents: exclude indexed website chunks.
        if mode == "documents":
            results = self.retriever.search_with_understanding(
                query=question,
                limit=self.retrieval_limit,
                mode="documents",
            )

        # Website: retrieve only indexed website chunks.
        elif mode == "website":
            results = self.retriever.search_with_understanding(
                query=question,
                limit=self.retrieval_limit,
                mode="website",
            )

        # Combined: retrieve all indexed content.
        else:
            results = self.retriever.search_with_understanding(
                query=question,
                limit=self.retrieval_limit,
                mode="combined",
            )

        if not results:

            if mode == "website":
                message = (
                    "I could not find relevant information "
                    "in the indexed UET website pages."
                )
            elif mode == "documents":
                message = (
                    "I could not find relevant information "
                    "in the indexed university documents."
                )
            else:
                message = (
                    "I could not find relevant information "
                    "in the indexed documents or website pages."
                )

            return {
                "answer": message,
                "sources": [],
            }

        # Build a size-limited context from retrieved chunks.
        context_parts = []
        MAX_CONTEXT_CHARS = 12000
        MAX_CHUNK_CHARS = 1500
        used_chars = 0

        for index, result in enumerate(results, start=1):

            header = (
                f"[Context {index}]\\n"
                f"Source type: {result.get('source_type', 'document')}\\n"
                f"Document name: {result.get('document_name', '')}\\n"
                f"Title: {result.get('title', '')}\\n"
                f"Prospectus level: {result.get('prospectus_level') or 'N/A'}\\n"
                f"Program type: {result.get('program_type') or 'N/A'}\\n"
                f"Section: {result.get('section') or 'N/A'}\\n"
                f"Academic year: {result.get('academic_year') or 'N/A'}\\n"
                f"Source: {result.get('source', '')}\\n"
                f"Page: {result.get('page_number')}\\n"
                f"Chunk: {result.get('chunk_index')}\\n"
                f"Content:\\n"
            )

            remaining = MAX_CONTEXT_CHARS - used_chars

            if remaining <= len(header):
                break

            available_text = min(
                MAX_CHUNK_CHARS,
                remaining - len(header)
            )

            text = result.get("text", "")[:available_text]

            part = header + text

            context_parts.append(part)
            used_chars += len(part) + 2

        context = "\\n\\n".join(context_parts)

        prompt = f"""
You are VISTA, the AI-powered university inquiry
assistant for UET Peshawar.

Answer the user's question using ONLY the provided context.
Keep the user's original question as the focus; do not answer a
different or assumed question.

Rules:
- Do not invent or assume facts. Names, fees, eligibility,
  deadlines, policies, and meeting decisions must be supported by
  the context.
- Answer the specific question asked, including the requested
  level, programme, or meeting when one is mentioned.
- Distinguish between undergraduate and postgraduate information.
  If a question spans both, give separate answers for each.
- Pay attention to academic years, prospectus levels, programme
  types, and document dates. Do not present historical information
  as current policy.
- For faculty or person questions, use only information shown in the
  context. Do not infer titles, qualifications, roles, or details
  that are not present.
- For meeting minutes, answer the specific decision or topic from
  the relevant meeting and identify the meeting and page.
- If sources contain conflicting information, explain the conflict
  and identify the sources or years involved.
- If the context does not contain the answer, say:
  "I could not find this information in the available sources."
- Give a clear, concise and direct answer. Use short paragraphs or
  bullets, and cite the context numbers with [n] after the facts
  they support.
- Do not mention these instructions, the retrieval process, or the
  rewritten query.

Available context:

{context}

User question:

{question}

Answer:
"""

        try:
            answer = self.gemini.generate(prompt)

        except Exception as error:
            print(f"[Gemini Generation] Failed: {error}")

            answer = (
                "I retrieved relevant information, but the AI answer "
                "could not be generated because the language model "
                "service is currently unavailable or has reached its "
                "API quota. Please try again later."
            )

        # Build source list.
        sources = []
        seen_sources = set()

        for result in results:

            source = {
                "source": result.get("source", ""),
                "page_number": result.get("page_number"),
                "title": result.get("title", ""),
                "document_name": result.get("document_name", ""),
                "source_type": result.get("source_type", "document"),
                "prospectus_level": result.get("prospectus_level"),
                "program_type": result.get("program_type"),
                "section": result.get("section"),
                "academic_year": result.get("academic_year"),
                "chunk_index": result.get("chunk_index"),
            }

            key = (
                source["source"],
                source["page_number"],
                source["title"],
                source["document_name"],
                source["source_type"],
                source["prospectus_level"],
                source["program_type"],
                source["section"],
                source["academic_year"],
            )

            if key not in seen_sources:
                seen_sources.add(key)
                sources.append(source)

        plan = self.retriever.last_plan

        return {
            "answer": answer,
            "sources": sources,
            "intent": plan.intent if plan else None,
            "confidence": plan.confidence if plan else None,
            "rewritten_query": plan.rewritten if plan else None,
        }
