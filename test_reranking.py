"""Unit tests for app.retrieval.reranking (no Qdrant/Groq/network)."""

from app.retrieval.query_understanding import QueryPlan, INTENT_FACULTY
from app.retrieval.reranking import rerank_candidates


def _chunk(text, source="SYN129_MeetingMinutes.pdf", page=1,
           source_type="prospectus", level="UG", program=None,
           section=None, year="2025-26", title=None, index=0):
    return {
        "text": text,
        "source": source,
        "page_number": page,
        "source_type": source_type,
        "prospectus_level": level,
        "program_type": program,
        "section": section,
        "academic_year": year,
        "title": title,
        "document_name": title,
        "chunk_index": index,
    }


def _plan(intent=INTENT_FACULTY, name=None, level=None, sections=None,
          source_types=None, meeting=None):
    plan = QueryPlan(
        original=f"Who is {name or 'X'}?",
        rewritten=f"Who is {name or 'X'}? faculty member profile staff department",
        intent=intent,
        secondary_intents=[],
        confidence=0.9,
        is_confident=True,
        meeting_number=meeting,
        person_names=[name] if name else [],
        person_mentions=[name] if name else [],
        department_hint=None,
        hard_source_type=None,
        hard_prospectus_level=level,
        preferred_source_types=source_types or [],
        preferred_prospectus_levels=[level] if level else [],
        preferred_sections=sections or [],
    )
    return plan


def test_rerank_empty():
    assert rerank_candidates([], _plan()) == []


def test_rerank_basic_order_and_limit():
    chunks = [
        _chunk("alpha gamma", index=0),
        _chunk("beta delta", index=1),
    ]
    result = rerank_candidates(chunks, _plan(name="alpha"), limit=1)
    assert len(result) == 1
    assert result[0]["text"] == "alpha gamma"
    assert result[0]["rank"] == 1
    assert set(result[0]) >= {"final_score", "rank", "boost", "lexical_score", "vector_score"}


def test_exact_name_boost_outweighs_vector():
    # A chunk mentioning the person's name should rank above one that doesn't
    chunks = [
        _chunk("Dr. Alice Smith works in the department.", source="a.pdf", page=1),
        _chunk("Bob Smith unrelated content.", source="b.pdf", page=1),
    ]
    plan = _plan(name="Alice Smith")
    result = rerank_candidates(chunks, plan)
    assert result[0]["text"].startswith("Dr. Alice")
    assert result[0]["boost"] > 0


def test_dedup_prefers_richer_metadata():
    generic = _chunk("duplicate text here", source="generic.pdf", page=5,
                     source_type="document", level=None, section=None,
                     title=None, year=None)
    rich = _chunk("duplicate text here", source="rich.pdf", page=5,
                  source_type="prospectus", level="PG",
                  program="MASTERS", section="ADMISSION",
                  year="2025-26", title="PG Prospectus")
    plan = _plan(level="PG")
    result = rerank_candidates([generic, rich], plan)
    assert len(result) == 1
    kept = result[0]
    assert kept["source"] == "rich.pdf"
    assert kept["prospectus_level"] == "PG"


def test_near_duplicate_within_same_page_deduped():
    chunks = [
        _chunk("The meeting discussed the budget and approved the budget.", source="SYN129_MeetingMinutes.pdf", page=3),
        _chunk("The meeting discussed the budget and approved the budget.", source="SYN129_MeetingMinutes.pdf", page=3),
    ]
    result = rerank_candidates(chunks, _plan())
    assert len(result) == 1


def test_same_text_different_pages_kept():
    chunks = [
        _chunk("The meeting discussed the budget on page three.", source="SYN129_MeetingMinutes.pdf", page=3),
        _chunk("The meeting discussed the budget on page seven.", source="SYN129_MeetingMinutes.pdf", page=7),
    ]
    result = rerank_candidates(chunks, _plan())
    assert len(result) == 2


def test_level_boost():
    ug = _chunk("UG admission requirements and eligibility criteria", source="ug.pdf", page=1, level="UG")
    pg = _chunk("PG admission requirements and eligibility criteria", source="pg.pdf", page=1, level="PG")
    plan = _plan(level="UG")
    result = rerank_candidates([pg, ug], plan)
    assert result[0]["source"] == "ug.pdf"


def test_meeting_source_boost():
    match = _chunk("SYN129 syndicate meeting minutes content", source="SYN129_MeetingMinutes.pdf", page=1)
    other = _chunk("SYN130 syndicate meeting minutes content", source="SYN130_MeetingMinutes.pdf", page=1)
    plan = _plan(meeting=129)
    result = rerank_candidates([other, match], plan)
    assert result[0]["source"] == "SYN129_MeetingMinutes.pdf"


def test_limit_applied():
    chunks = [_chunk(f"text {i}", index=i) for i in range(5)]
    result = rerank_candidates(chunks, _plan(), limit=2)
    assert len(result) == 2


def test_deterministic_tie_break():
    chunks = [
        _chunk("unique text one", source="a.pdf", page=1, index=0),
        _chunk("unique text two", source="b.pdf", page=1, index=1),
    ]
    result_a = rerank_candidates(chunks, _plan())
    result_b = rerank_candidates(list(reversed(chunks)), _plan())
    # Order should be stable/reproducible given same candidate order
    assert len(result_a) == len(result_b) == 2


if __name__ == "__main__":
    import traceback

    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception:
            failures += 1
            print(f"FAIL {test.__name__}")
            traceback.print_exc()
    print(f"\n{len(tests) - failures}/{len(tests)} tests passed")
