import math
import re
from collections import Counter, defaultdict

from app.retrieval.query_understanding import QueryPlan


_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:['-][a-zA-Z0-9]+)*")

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "he", "in", "is", "it", "its", "of", "on", "or", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "those",
    "to", "was", "were", "will", "with", "would", "you", "your", "i", "me",
    "my", "we", "our", "us", "can", "could", "should", "do", "does", "did",
    "not", "no", "if", "so", "than", "too", "very", "about", "into",
    "who", "whom", "whose", "what", "which", "when", "where", "why", "how",
}


def _tokens(text: str) -> list[str]:
    return [
        token.casefold()
        for token in _TOKEN_RE.findall(text or "")
        if token.casefold() not in _STOPWORDS
   ]


def _normalised_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").casefold()).strip()


def _metadata_richness(chunk: dict) -> int:
    richness = 0

    if chunk.get("prospectus_level"):
        richness += 4
    if chunk.get("program_type"):
        richness += 3
    if chunk.get("section"):
        richness += 3
    if chunk.get("document_name") or chunk.get("title"):
        richness += 2
    if chunk.get("chunk_index") is not None:
        richness += 1
    if chunk.get("academic_year"):
        richness += 1

    return richness


def _source_rank(chunk: dict) -> int:
    return {"prospectus": 2, "document": 1, "website": 0}.get(
        chunk.get("source_type"),
        -1,
    )


def _dedupe(candidates: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    ordered: list[dict] = []

    for chunk in candidates:
        key = _normalised_text(chunk.get("text", ""))

        if not key:
            continue

        if key not in groups:
            groups[key] = []
            ordered.append(chunk)

        groups[key].append(chunk)

    kept: list[dict] = []

    for key, group in groups.items():
        if len(group) == 1:
            kept.append(group[0])
            continue

        kept.append(
                max(
                    group,
                    key=lambda chunk: (
                        bool(chunk.get("entity_match")),
                        chunk.get("vector_score", chunk.get("score", 0.0)),
                        _metadata_richness(chunk),
                        _source_rank(chunk),
                    ),
                )
        )

    result: list[dict] = []
    page_groups: dict[tuple[str, object], list[dict]] = {}

    for chunk in kept:
        page_key = (
            chunk.get("source", ""),
            chunk.get("page_number"),
        )

        if page_key not in page_groups:
            page_groups[page_key] = []
            result.append(chunk)
            continue

        chunk_tokens = set(_tokens(chunk.get("text", "")))
        duplicated = False

        for existing in page_groups[page_key]:
            existing_tokens = set(_tokens(existing.get("text", "")))

            if not chunk_tokens or not existing_tokens:
                continue

            union = chunk_tokens | existing_tokens

            if not union:
                continue

            jaccard = len(chunk_tokens & existing_tokens) / len(union)

            if jaccard > 0.90:
                duplicated = True
                break

        if duplicated:
            continue

        page_groups[page_key].append(chunk)
        result.append(chunk)

    return result


def _bm25(
    query_tokens: list[str],
    candidates: list[dict],
) -> list[float]:
    if not candidates or not query_tokens:
        return [0.0 for _ in candidates]

    document_tokens = [_tokens(chunk.get("text", "")) for chunk in candidates]
    document_lengths = [len(tokens) for tokens in document_tokens]
    average_length = (
        sum(document_lengths) / len(document_lengths)
        if document_lengths
        else 0.0
    )

    if average_length <= 0:
        return [0.0 for _ in candidates]

    frequencies: list[Counter] = [
        Counter(tokens) for tokens in document_tokens
    ]
    document_frequencies: Counter = Counter()

    for tokens in frequencies:
        document_frequencies.update(tokens.keys())

    k1 = 1.2
    b = 0.75
    scores: list[float] = []

    for index, tokens in enumerate(frequencies):
        score = 0.0
        length = document_lengths[index] or 1
        denominator_base = 1 - b + b * length / average_length

        for term in query_tokens:
            term_frequency = tokens.get(term, 0)

            if not term_frequency:
                continue

            df = document_frequencies.get(term, 0)
            idf = math.log(1 + (len(candidates) - df + 0.5) / (df + 0.5))
            tf_part = term_frequency * (k1 + 1) / (
                term_frequency + k1 * denominator_base
            )
            score += idf * tf_part

        scores.append(score)

    return scores


def _name_boost(chunk: dict, plan: QueryPlan) -> float:
    text = chunk.get("text", "")
    boost = 0.0
    seen: set[str] = set()

    for name in plan.person_names:
        key = name.casefold()

        if key in seen:
            continue

        seen.add(key)

        pattern = rf"(?<!\w){re.escape(name)}(?!\w)"
        count = len(re.findall(pattern, text, flags=re.IGNORECASE))

        if count:
            boost += min(0.016, 0.006 * count)

    for mention in plan.person_mentions:
        key = mention.casefold()

        if key in seen:
            continue

        seen.add(key)

        pattern = rf"(?<!\w){re.escape(mention)}(?!\w)"
        count = len(re.findall(pattern, text, flags=re.IGNORECASE))

        if count:
            boost += min(0.010, 0.005 * count)

    return boost


def _department_boost(chunk: dict, plan: QueryPlan) -> float:
    if not plan.department_hint:
        return 0.0

    required = {
        token.casefold()
        for token in _TOKEN_RE.findall(plan.department_hint)
        if token.casefold() not in _STOPWORDS
    }

    if not required:
        return 0.0

    available = {
        token.casefold()
        for token in _TOKEN_RE.findall(chunk.get("text", ""))
    }

    matched = len(required & available)

    if matched == len(required):
        return 0.010

    if matched >= max(2, len(required) - 1):
        return 0.004

    return 0.0


def _boost(
    chunk: dict,
    plan: QueryPlan,
    vector_score: float,
) -> float:
    boost = 0.0

    boost += _name_boost(chunk, plan)
    boost += _department_boost(chunk, plan)

    if chunk.get("entity_match"):
        boost += 0.012

    levels = set(plan.preferred_prospectus_levels)

    if levels and chunk.get("prospectus_level") in levels:
        boost += 0.006

    if plan.preferred_source_types and chunk.get("source_type") in plan.preferred_source_types:
        boost += 0.002

    if plan.meeting_number is not None:
        source = str(chunk.get("source", ""))
        if f"SYN{plan.meeting_number}" in source:
            boost += 0.020

    return boost


def rerank_candidates(
    candidates: list[dict],
    plan: QueryPlan,
    limit: int | None = None,
) -> list[dict]:
    if not candidates:
        return []

    prepared: list[dict] = []

    for chunk in candidates:
        item = dict(chunk)
        item["vector_score"] = item.get("score", 0.0)
        prepared.append(item)

    prepared = _dedupe(prepared)

    if not prepared:
        return []

    query_tokens = _tokens(plan.original)
    lexical_scores = _bm25(query_tokens, prepared)

    vector_order = sorted(
        range(len(prepared)),
        key=lambda index: (
            prepared[index].get("vector_score", 0.0),
            index,
        ),
        reverse=True,
    )
    lexical_order = sorted(
        range(len(prepared)),
        key=lambda index: (
            lexical_scores[index],
            prepared[index].get("vector_score", 0.0),
            index,
        ),
        reverse=True,
    )

    vector_rank = {
        index: rank
        for rank, index in enumerate(vector_order, start=1)
    }
    lexical_rank = {
        index: rank
        for rank, index in enumerate(lexical_order, start=1)
    }

    k = 60
    reranked: list[dict] = []

    for index, chunk in enumerate(prepared):
        boost = _boost(chunk, plan, chunk.get("vector_score", 0.0))
        score = (
            1.0 / (k + vector_rank[index])
            + 1.0 / (k + lexical_rank[index])
            + boost
        )

        item = dict(chunk)
        item["vector_score"] = chunk.get("vector_score", 0.0)
        item["lexical_score"] = lexical_scores[index]
        item["boost"] = boost
        item["final_score"] = score
        item["score"] = score
        reranked.append(item)

    reranked.sort(
        key=lambda item: (
            item.get("final_score", 0.0),
            item.get("vector_score", 0.0),
            item.get("source", ""),
            item.get("page_number") if item.get("page_number") is not None else -1,
        ),
        reverse=True,
    )

    for rank, item in enumerate(reranked, start=1):
        item["rank"] = rank

    if limit is not None:
        reranked = reranked[:max(0, limit)]

    return reranked
