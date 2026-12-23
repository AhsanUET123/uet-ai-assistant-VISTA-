"""Unit tests for app.retrieval.query_understanding (no Qdrant/Groq/network)."""

from app.retrieval.query_understanding import (
    QueryPlan,
    QueryUnderstanding,
    INTENT_UG_ADMISSION,
    INTENT_PG_ADMISSION,
    INTENT_FACULTY,
    INTENT_FEES_SCHOLARSHIP,
    INTENT_ACADEMIC_REGULATIONS,
    INTENT_ADMINISTRATIVE,
    INTENT_GENERAL,
    INTENT_ADMISSION_GENERAL,
)

UNDERSTANDING = QueryUnderstanding()


def _plan(query: str) -> QueryPlan:
    return UNDERSTANDING.understand(query)


def test_ug_admission_requires_ug_level():
    plan = _plan("What are the admission requirements for undergraduate programs?")
    assert plan.intent == INTENT_UG_ADMISSION
    assert plan.is_confident is True
    assert plan.hard_prospectus_level == "UG"
    assert plan.original == "What are the admission requirements for undergraduate programs?"
    assert "BS" in plan.rewritten
    assert "undergraduate" in plan.rewritten


def test_ug_admission_bs_variant():
    plan = _plan("How can I get admission to a BS program?")
    assert plan.intent == INTENT_UG_ADMISSION
    assert plan.is_confident is True
    assert plan.hard_prospectus_level == "UG"
    assert "BS" in plan.rewritten


def test_pg_admission_ms_variant():
    plan = _plan("What are the eligibility requirements for MS admission?")
    assert plan.intent == INTENT_PG_ADMISSION
    assert plan.is_confident is True
    assert plan.hard_prospectus_level == "PG"
    assert "MS" in plan.rewritten


def test_pg_admission_postgraduate_variant():
    plan = _plan("What is required for postgraduate admission?")
    assert plan.intent == INTENT_PG_ADMISSION
    assert plan.is_confident is True
    assert plan.hard_prospectus_level == "PG"
    assert "postgraduate" in plan.rewritten


def test_faculty_titled_and_bare_name():
    plan_a = _plan("Who is Prof. Dr. Gulzar Ahmad?")
    plan_b = _plan("Who is Gulzar Ahmad?")
    for plan in (plan_a, plan_b):
        assert plan.intent == INTENT_FACULTY
        assert plan.is_confident is True
        assert "Gulzar Ahmad" in plan.person_names
    assert plan_a.person_mentions == ["Prof. Dr. Gulzar Ahmad"]
    assert plan_b.person_mentions == ["Gulzar Ahmad"]
    assert plan_a.original == "Who is Prof. Dr. Gulzar Ahmad?"
    assert plan_b.original == "Who is Gulzar Ahmad?"


def test_faculty_titles_not_invented():
    plan = _plan("Who is Gulzar Ahmad?")
    assert "Prof." not in plan.person_names
    assert "Dr." not in plan.person_names


def test_fees_scholarship():
    plan = _plan("What is the fee structure and scholarship for MS?")
    assert plan.intent == INTENT_FEES_SCHOLARSHIP
    assert plan.is_confident is False


def test_academic_regulations():
    plan = _plan("What are the university's academic regulations?")
    assert plan.intent == INTENT_ACADEMIC_REGULATIONS
    assert plan.is_confident is False
    assert plan.hard_source_type is None


def test_administrative():
    plan = _plan("What are the university administrative regulations?")
    assert plan.intent == INTENT_ADMINISTRATIVE
    assert plan.is_confident is True


def test_admission_no_level_is_general():
    plan = _plan("What are the admission requirements?")
    assert plan.intent == INTENT_ADMISSION_GENERAL
    assert plan.hard_source_type == "prospectus"
    assert plan.hard_prospectus_level is None


def test_meeting_detection_syn():
    plan = _plan("Find SYN129.")
    assert plan.meeting_number == 129
    assert plan.intent == INTENT_GENERAL


def test_meeting_detection_ordinal():
    plan = _plan("Show me the 129th syndicate meeting.")
    assert plan.meeting_number == 129


def test_meeting_no_hard_source_filter():
    plan = _plan("Find SYN129.")
    assert plan.hard_source_type is None


def test_ambiguous_general_university():
    plan = _plan("Tell me about UET Peshawar campus.")
    assert plan.intent == INTENT_GENERAL
    assert plan.is_confident is False
    assert plan.hard_source_type is None


def test_original_question_never_mutated():
    original = "Who is Prof. Dr. Gulzar Ahmad?"
    _plan(original)
    assert UNDERSTANDING.understand(original).original == original


def test_empty_query_raises():
    try:
        UNDERSTANDING.understand("")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for empty query")


def test_all_intents_known():
    assert INTENT_GENERAL == "GENERAL_UNIVERSITY"
    assert INTENT_ADMISSION_GENERAL == "ADMISSION_GENERAL"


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
