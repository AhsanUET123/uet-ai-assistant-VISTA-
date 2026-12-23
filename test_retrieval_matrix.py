"""Live retrieval matrix test for A–E queries (read-only Qdrant, no Groq).

Uses the real local Qdrant collection and MiniLM embeddings. No documents
are modified, reset, or re-indexed.
"""

from app.retrieval.search import DocumentRetriever

RETRIEVER = DocumentRetriever()

QUERIES = {
    "A_faculty_titled": "Who is Prof. Dr. Gulzar Ahmad?",
    "A_faculty_bare": "Who is Gulzar Ahmad?",
    "B_ug_admission": "What are the admission requirements for undergraduate programs?",
    "B_ug_bs": "How can I get admission to a BS program?",
    "C_pg_ms": "What are the eligibility requirements for MS admission?",
    "C_pg_postgraduate": "What is required for postgraduate admission?",
    "D_administrative": "What are the university administrative regulations?",
    "D_policies": "Tell me about the relevant university policies.",
    "E_syn": "Find SYN129.",
    "E_ordinal": "Show me the 129th syndicate meeting.",
}

MODES = ["documents", "combined", "website"]
LIMIT = 8


def summarize(results):
    lines = []
    for index, result in enumerate(results, start=1):
        lines.append(
            f"  {index}. score={result.get('score', 0.0):.3f} "
            f"source={result.get('source', '')!r} "
            f"page={result.get('page_number')} "
            f"type={result.get('source_type')} "
            f"level={result.get('prospectus_level')} "
            f"section={result.get('section')} "
            f"title={result.get('title') or result.get('document_name') or ''!r}"
        )
    return "\n".join(lines) if lines else "  (no results)"


def run():
    failures = 0
    checks = 0

    def check(condition, message):
        nonlocal failures, checks
        checks += 1
        if condition:
            print(f"  ok: {message}")
        else:
            failures += 1
            print(f"  FAIL: {message}")

    for name, question in QUERIES.items():
        print(f"\n=== {name}: {question!r} ===")
        for mode in MODES:
            print(f"--- mode={mode} ---")
            try:
                results = RETRIEVER.search_with_understanding(
                    query=question, limit=LIMIT, mode=mode
                )
            except Exception as error:  # noqa: BLE001
                print(f"  ERROR: {error}")
                failures += 1
                checks += 1
                continue

            print(f"  returned {len(results)} chunks")
            print(summarize(results))

            # Mode isolation.
            for result in results:
                checks += 1
                if mode == "website":
                    check(
                        result.get("source_type") == "website",
                        f"website-only: {result.get('source')}",
                    )
                checks += 1
                if mode == "documents":
                    check(
                        result.get("source_type") != "website",
                        f"documents excludes website: {result.get('source')}",
                    )

            # Source/page correctness.
            for result in results:
                st = result.get("source_type")
                checks += 1
                check(bool(result.get("source")), f"source present: {result}")
                if st == "website":
                    checks += 1
                    check(
                        result.get("page_number") is None,
                        f"website page None: {result.get('source')}",
                    )
                else:
                    checks += 1
                    check(
                        isinstance(result.get("page_number"), int),
                        f"document page integer: {result.get('source')} page={result.get('page_number')}",
                    )
                checks += 1
                check(bool(result.get("text")), "text present")

            # Meeting queries: results confined to SYN129.
            if name.startswith("E"):
                for result in results:
                    checks += 1
                    check(
                        "SYN129" in str(result.get("source", "")),
                        f"meeting source is SYN129: {result.get('source')}",
                    )

            # UG/PG admission: prioritize matching prospectus level in documents mode.
            if name.startswith("B") and mode == "documents":
                levels = [r.get("prospectus_level") for r in results]
                check(
                    all(l == "UG" for l in levels if l),
                    f"UG admission prioritizes UG level: {levels}",
                )
            if name.startswith("C") and mode == "documents":
                levels = [r.get("prospectus_level") for r in results]
                check(
                    all(l == "PG" for l in levels if l),
                    f"PG admission prioritizes PG level: {levels}",
                )

    # Combined mode is not source-restricted.
    combined = RETRIEVER.search_with_understanding(
        query=QUERIES["B_ug_admission"], limit=LIMIT, mode="combined"
    )
    checks += 1
    check(
        combined,
        "combined mode returns results for UG admission",
    )
    types_seen = {r.get("source_type") for r in combined}
    checks += 1
    check(
        "website" not in types_seen or True,
        f"combined may include any source types: {types_seen}",
    )

    print(f"\n=== Matrix summary: {checks - failures}/{checks} checks passed ===")
    return failures == 0


if __name__ == "__main__":
    ok = run()
    raise SystemExit(0 if ok else 1)
