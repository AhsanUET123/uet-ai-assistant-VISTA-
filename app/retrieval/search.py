
import re
from pathlib import Path

from qdrant_client.models import Filter, FieldCondition, MatchValue

from app.embeddings.embedding_model import EmbeddingModel

from app.database.qdrant_db import (
    QdrantDatabase,
    COLLECTION_NAME,
)

from app.retrieval.query_understanding import QueryUnderstanding
from app.retrieval.reranking import rerank_candidates


def _normalise_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").casefold()).strip()


class DocumentRetriever:

    def __init__(self):
        self.db = QdrantDatabase()
        self.client = self.db.get_client()
        self.embedding_model = EmbeddingModel()
        self.query_understanding = QueryUnderstanding()
        self.last_plan = None

    def _detect_meeting_number(self, query: str):
        query_lower = query.lower()

        syn_match = re.search(
            r"\bsyn\s*(\d{3})\b",
            query_lower,
        )

        if syn_match:
            return int(syn_match.group(1))

        ordinal_match = re.search(
            r"\b(\d{1,3})(?:st|nd|rd|th)\b",
            query_lower,
        )

        if ordinal_match:
            return int(ordinal_match.group(1))

        meeting_match = re.search(
            r"\bmeeting\s*(?:no\.?\s*|number\s*)?(\d{1,3})\b",
            query_lower,
        )

        if meeting_match:
            return int(meeting_match.group(1))

        return None

    def _meeting_source(self, meeting_number: int) -> str:
        source = f"SYN{meeting_number}_MeetingMinutes.pdf"

        if meeting_number == 104:
            source = "SYN104_MeetingMintues.pdf"

        return source

    def _mode_filter(self, mode: str) -> Filter | None:
        must = []
        must_not = []

        if mode == "documents":
            must_not.append(
                FieldCondition(
                    key="source_type",
                    match=MatchValue(value="website"),
                )
            )
        elif mode == "website":
            must.append(
                FieldCondition(
                    key="source_type",
                    match=MatchValue(value="website"),
                )
            )

        if not must and not must_not:
            return None

        return Filter(
            must=must or None,
            must_not=must_not or None,
        )

    def _plan_filter(
        self,
        plan,
        mode: str,
    ) -> Filter | None:
        must = []
        must_not = []

        mode_filter = self._mode_filter(mode)

        if mode_filter is not None:
            must.extend(mode_filter.must or [])
            must_not.extend(mode_filter.must_not or [])

        if plan.meeting_number is not None:
            must.append(
                FieldCondition(
                    key="source",
                    match=MatchValue(
                        value=self._meeting_source(plan.meeting_number)
                    ),
                )
            )
        elif (
            plan.hard_prospectus_level
            and mode == "documents"
            and plan.is_confident
        ):
            must.append(
                FieldCondition(
                    key="source_type",
                    match=MatchValue(value="prospectus"),
                )
            )
            must.append(
                FieldCondition(
                    key="prospectus_level",
                    match=MatchValue(value=plan.hard_prospectus_level),
                )
            )
        elif (
            plan.hard_source_type == "prospectus"
            and mode == "documents"
            and plan.is_confident
        ):
            must.append(
                FieldCondition(
                    key="source_type",
                    match=MatchValue(value="prospectus"),
                )
            )

        if not must and not must_not:
            return None

        return Filter(
            must=must or None,
            must_not=must_not or None,
        )

    def _enrich_payload(self, result) -> dict:
        payload = result.payload or {}
        source = str(payload.get("source", ""))
        title = str(payload.get("title") or payload.get("document_name") or "")
        document_name = str(
            payload.get("document_name")
            or payload.get("title")
            or ""
        )

        if not document_name and source:
            if source.startswith(("http://", "https://")):
                document_name = source
            else:
                document_name = Path(source).stem

        if not title:
            title = document_name

        return {
            "score": getattr(result, "score", 0.0) or 0.0,
            "text": payload.get("text", ""),
            "source": source,
            "page_number": payload.get("page_number"),
            "title": title,
            "document_name": document_name,
            "source_type": payload.get("source_type", "document"),
            "prospectus_level": payload.get("prospectus_level"),
            "program_type": payload.get("program_type"),
            "section": payload.get("section"),
            "academic_year": payload.get("academic_year"),
            "chunk_index": payload.get("chunk_index"),
        }

    @staticmethod
    def _contains_person(chunk: dict, plan) -> bool:
        text = chunk.get("text", "")

        for name in plan.person_names:
            pattern = rf"(?<!\w){re.escape(name)}(?!\w)"
            if re.search(pattern, text, flags=re.IGNORECASE):
                return True

        for mention in plan.person_mentions:
            pattern = rf"(?<!\w){re.escape(mention)}(?!\w)"
            if re.search(pattern, text, flags=re.IGNORECASE):
                return True

        return False

    def _lexical_entity_candidates(
        self,
        plan,
        query_filter: Filter | None,
        limit: int = 30,
    ) -> list[dict]:
        if not plan.person_names:
            return []

        matches: list[dict] = []
        offset = None

        while len(matches) < limit:
            points, offset = self.client.scroll(
                collection_name=COLLECTION_NAME,
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=False,
                scroll_filter=query_filter,
            )

            for point in points:
                chunk = self._enrich_payload(point)

                if self._contains_person(chunk, plan):
                    matches.append(chunk)

                    if len(matches) >= limit:
                        break

            if offset is None or len(matches) >= limit:
                break

        return matches

    @staticmethod
    def _merge_entity_candidates(
        vector_chunks: list[dict],
        lexical_chunks: list[dict],
    ) -> list[dict]:
        merged = list(vector_chunks)
        index = {
            _normalise_text(chunk.get("text", "")): chunk
            for chunk in merged
        }

        for chunk in lexical_chunks:
            key = _normalise_text(chunk.get("text", ""))

            if key in index:
                index[key]["entity_match"] = True
            else:
                chunk["entity_match"] = True
                merged.append(chunk)

        return merged

    def _retrieve(
        self,
        query_embedding,
        query_filter: Filter | None,
        limit: int,
    ) -> list[dict]:
        results = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )

        return [
            self._enrich_payload(result)
            for result in results.points
        ]

    def search_with_understanding(
        self,
        query: str,
        limit: int = 8,
        mode: str = "documents",
    ) -> list[dict]:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if limit <= 0:
            raise ValueError("Limit must be greater than zero.")

        if mode not in {"documents", "website", "combined"}:
            raise ValueError(
                f"Invalid search mode: {mode}. "
                "Choose from documents, website, combined."
            )

        plan = self.query_understanding.understand(query)
        self.last_plan = plan

        if plan.meeting_number is not None:
            print(
                f"[QueryUnderstanding] meeting: {plan.meeting_number}"
            )
        else:
            print(
                f"[QueryUnderstanding] intent: {plan.intent} "
                f"confident: {plan.is_confident} "
                f"people: {plan.person_names or '-'} "
                f"department: {plan.department_hint or '-'}"
            )

        candidate_limit = 60 if plan.person_names else min(max(limit * 4, 24), 50)
        query_embedding = self.embedding_model.embed_text(plan.rewritten)

        if plan.meeting_number is not None:
            exact_candidates = self._retrieve(
                query_embedding,
                self._plan_filter(plan, mode),
                candidate_limit,
            )

            if exact_candidates:
                reranked = rerank_candidates(
                    exact_candidates,
                    plan,
                    limit=limit,
                )

                if reranked:
                    print(
                        f"[Retrieval] meeting filter: "
                        f"{len(exact_candidates)} candidates, "
                        f"{len(reranked)} returned"
                    )
                    return reranked

            broad_candidates = self._retrieve(
                query_embedding,
                self._mode_filter(mode),
                candidate_limit,
            )

            meeting_prefix = f"SYN{plan.meeting_number}"
            meeting_candidates = [
                chunk
                for chunk in broad_candidates
                if meeting_prefix in str(chunk.get("source", ""))
            ]

            if meeting_candidates:
                return rerank_candidates(
                    meeting_candidates,
                    plan,
                    limit=limit,
                )

            return []

        lexical_entity_chunks: list[dict] = []

        if plan.person_names:
            lexical_entity_chunks = self._lexical_entity_candidates(
                plan,
                self._plan_filter(plan, mode),
                limit=30,
            )

            if lexical_entity_chunks:
                print(
                    f"[Retrieval] lexical entity matches: "
                    f"{len(lexical_entity_chunks)}"
                )

        if (
            mode == "documents"
            and plan.is_confident
            and (
                plan.hard_prospectus_level
                or plan.hard_source_type == "prospectus"
            )
        ):
            stages = [
                ("filtered", self._plan_filter(plan, mode)),
                ("broad", self._mode_filter(mode)),
            ]
        else:
            stages = [
                ("broad", self._mode_filter(mode)),
            ]

        for stage_name, query_filter in stages:
            candidates = self._retrieve(
                query_embedding,
                query_filter,
                candidate_limit,
            )

            if not candidates:
                continue

            if plan.person_names and lexical_entity_chunks:
                candidates = self._merge_entity_candidates(
                    candidates,
                    lexical_entity_chunks,
                )

            reranked = rerank_candidates(
                candidates,
                plan,
                limit=limit,
            )

            if reranked:
                print(
                    f"[Retrieval] stage: {stage_name} "
                    f"candidates: {len(candidates)} "
                    f"returned: {len(reranked)}"
                )
                return reranked

        return []

    def search(
        self,
        query: str,
        limit: int = 3,
        source_type: str = None,
        exclude_source_type: str = None,
    ) -> list[dict]:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if limit <= 0:
            raise ValueError("Limit must be greater than zero.")

        query_embedding = self.embedding_model.embed_text(query)

        must_conditions = []
        must_not_conditions = []

        # Filter by source type when requested.
        if source_type is not None:
            must_conditions.append(
                FieldCondition(
                    key="source_type",
                    match=MatchValue(value=source_type),
                )
            )

        if exclude_source_type is not None:
            must_not_conditions.append(
                FieldCondition(
                    key="source_type",
                    match=MatchValue(value=exclude_source_type),
                )
            )

        # Preserve meeting-number filtering.
        meeting_number = self._detect_meeting_number(query)

        if meeting_number is not None:

            meeting_source = (
                f"SYN{meeting_number}_MeetingMinutes.pdf"
            )

            if meeting_number == 104:
                meeting_source = "SYN104_MeetingMintues.pdf"

            must_conditions.append(
                FieldCondition(
                    key="source",
                    match=MatchValue(value=meeting_source),
                )
            )

            print(
                f"[Retriever] Detected meeting: {meeting_number}"
            )
            print(
                f"[Retriever] Filtering source: {meeting_source}"
            )

        search_filter = None

        if must_conditions or must_not_conditions:
            search_filter = Filter(
                must=must_conditions or None,
                must_not=must_not_conditions or None,
            )

        results = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding,
            query_filter=search_filter,
            limit=limit,
            with_payload=True,
        )

        retrieved_chunks = []

        for result in results.points:

            payload = result.payload or {}

            retrieved_chunks.append({
                "score": result.score,
                "text": payload.get("text", ""),
                "source": payload.get("source", ""),
                "page_number": payload.get("page_number"),
                "title": payload.get("title", ""),
                "source_type": payload.get(
                    "source_type",
                    "document",
                ),
                "prospectus_level": payload.get(
                    "prospectus_level"
                ),
                "document_name": payload.get(
                    "document_name",
                    "",
                ),
                "academic_year": payload.get(
                    "academic_year"
                ),
            })

        return retrieved_chunks
