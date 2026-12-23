import re
from dataclasses import dataclass, field
from typing import Optional


INTENT_UG_ADMISSION = "UG_ADMISSION"
INTENT_PG_ADMISSION = "PG_ADMISSION"
INTENT_FACULTY = "FACULTY"
INTENT_FEES_SCHOLARSHIP = "FEES_SCHOLARSHIP"
INTENT_ACADEMIC_REGULATIONS = "ACADEMIC_REGULATIONS"
INTENT_ADMINISTRATIVE = "ADMINISTRATIVE"
INTENT_GENERAL = "GENERAL_UNIVERSITY"
INTENT_ADMISSION_GENERAL = "ADMISSION_GENERAL"

ALL_INTENTS = (
    INTENT_UG_ADMISSION,
    INTENT_PG_ADMISSION,
    INTENT_FACULTY,
    INTENT_FEES_SCHOLARSHIP,
    INTENT_ACADEMIC_REGULATIONS,
    INTENT_ADMINISTRATIVE,
    INTENT_GENERAL,
    INTENT_ADMISSION_GENERAL,
)


@dataclass
class QueryPlan:
    original: str
    rewritten: str
    intent: str
    secondary_intents: list[str] = field(default_factory=list)
    confidence: float = 0.0
    is_confident: bool = False
    meeting_number: Optional[int] = None
    person_names: list[str] = field(default_factory=list)
    person_mentions: list[str] = field(default_factory=list)
    department_hint: Optional[str] = None
    hard_source_type: Optional[str] = None
    hard_prospectus_level: Optional[str] = None
    preferred_source_types: list[str] = field(default_factory=list)
    preferred_prospectus_levels: list[str] = field(default_factory=list)
    preferred_sections: list[str] = field(default_factory=list)

    @property
    def is_faculty_query(self) -> bool:
        return self.intent == INTENT_FACULTY

    @property
    def has_person(self) -> bool:
        return bool(self.person_names)

    @property
    def has_level(self) -> bool:
        return bool(self.preferred_prospectus_levels)


_NAME_TOKEN = r"[A-Z](?:[A-Za-z'’-]*(?:\.[A-Za-z'’-]*)*\.?)"
_NAME_CORE = rf"{_NAME_TOKEN}(?:\s+{_NAME_TOKEN}){{0,3}}"

_TITLEED_RE = re.compile(
    r"(?P<titles>(?:(?:Prof(?:essor)?|Dr|Mr|Ms|Mrs|Engr)\.?\s+)+)"
    rf"(?P<name>{_NAME_CORE})"
)

_BARE_PERSON_RE = re.compile(
    r"\b(?:who\s+is|who\s+was|who\s+are|tell\s+me\s+about|"
    r"describe|info(?:rmation)?\s+on)\s+(?P<rest>[^?.!]{2,140})",
    re.IGNORECASE,
)

_DEPARTMENT_RE = re.compile(
    r"\b(?:department|faculty)\s+of\s+(?P<department>[^?.!;,]{2,140})",
    re.IGNORECASE,
)

_MEETING_PATTERNS = (
    re.compile(r"\bsyn\s*(\d{3})\b"),
    re.compile(r"\b(\d{1,3})(?:st|nd|rd|th)\b"),
    re.compile(r"\bmeeting\s*(?:no\.?\s*|number\s*)?(\d{1,3})\b"),
    re.compile(
        r"\bsyndicate\s+(?:meeting\s+)?(?:no\.?\s*|number\s*)?(\d{1,3})\b"
    ),
)

_CREDENTIAL_RE = re.compile(
    r"^(?:ph\.?d\.?|m\.?sc\.?|b\.?sc\.?|b\.?tech\.?|m\.?phil\.?|ms\.?|msc|"
    r"b\.?ba\.?|b\.?b\.?a\.?|bba|pk|uk|usa|germany|spain|china|canada|"
    r"australia|pakistan|bangladesh|india)$",
    re.IGNORECASE,
)

_NAME_STOPWORDS = {
    "WHO", "WHAT", "WHEN", "WHERE", "WHY", "HOW", "WHICH", "THE", "A",
    "AN", "AND", "OR", "OF", "IN", "ON", "AT", "FOR", "TO", "IS", "ARE",
    "WAS", "WERE", "BE", "BY", "WITH", "THIS", "THAT", "THESE", "THOSE",
    "PROF", "PROFESSOR", "DR", "MR", "MRS", "MS", "ENGR", "ASSOCIATE",
    "ASSISTANT", "ASST", "DEAN", "HEAD", "CHAIRMAN", "CHAIRPERSON",
    "SECRETARY", "REGISTRAR", "BURSAR", "ACCOUNTANT", "ADMINISTRATOR",
    "OFFICE", "COMMITTEE", "SYNDICATE", "COUNCIL", "SENATE", "FACULTY",
    "STAFF", "TEACHER", "TEACHERS", "STUDENT", "STUDENTS", "PERSON",
    "PERSONS", "MEMBER", "MEMBERS", "RESEARCH", "SUPERVISOR", "SUPERVISORS",
    "UNIVERSITY", "UET", "PESHAWAR", "DEPARTMENT", "DEPARTMENTS", "FACULTY",
    "PROGRAM", "PROGRAMS", "DEGREE", "DEGREES", "ADMISSION", "ADMISSIONS",
    "ADMITTANCE", "ELIGIBILITY", "REQUIREMENTS", "ENTRY", "TEST",
    "APPLICATION", "APPLICATIONS", "MERIT", "SELECTION", "CRITERIA",
    "QUALIFICATION", "QUALIFICATIONS", "DESIGNATION", "DESIGNATIONS",
    "FEES", "FEE", "TUITION", "SCHOLARSHIP", "FINANCIAL", "AID", "STIPEND",
    "CONCESSION", "WAIVER", "REGULATIONS", "POLICY", "POLICIES", "RULES",
    "HANDBOOK", "EXAMINATION", "GRADING", "CGPA", "INFORMATION", "DETAILS",
    "PROFILE", "PROFILES", "BIOGRAPHY", "LIST", "LISTS", "AVAILABLE",
    "CURRENT", "UP", "OUT", "NOW", "HERE", "THERE", "GOOD", "BEST",
}


def _clean_name(tokens: list[str]) -> str:
    cleaned: list[str] = []

    for raw in tokens:
        token = raw.strip(" .,;:()[]")

        if not token:
            continue

        if _CREDENTIAL_RE.match(token):
            break

        if token.upper() in _NAME_STOPWORDS:
            break

        if not re.fullmatch(_NAME_TOKEN, token):
            break

        cleaned.append(token)

        if len(cleaned) >= 4:
            break

    return " ".join(cleaned)


def _extract_name_from_segment(segment: str, allow_single: bool) -> tuple[str, str]:
    text = segment.strip(" \t\r\n,:;-–—\"'")

    if not text:
        return "", ""

    titleed = _TITLEED_RE.search(text)

    if titleed:
        name = _clean_name(titleed.group("name").split())
        if name:
            mention = re.sub(r"\s+", " ", titleed.group(0).strip())
            return name, mention

    match = re.match(rf"\s*(?P<name>{_NAME_CORE})", text)

    if match:
        name = _clean_name(match.group("name").split())
        if name:
            return name, name

    if allow_single:
        match = re.match(rf"\s*(?P<name>{_NAME_TOKEN})", text)

        if match:
            name = _clean_name([match.group("name")])
            if name:
                return name, name

    return "", ""


def extract_person_names(query: str) -> tuple[list[str], list[str]]:
    names: list[str] = []
    mentions: list[str] = []

    def add(name: str, mention: str) -> None:
        if not name:
            return

        if name not in names:
            names.append(name)

        if mention and mention not in mentions:
            mentions.append(mention)

    for match in _TITLEED_RE.finditer(query):
        name = _clean_name(match.group("name").split())
        mention = re.sub(r"\s+", " ", match.group(0).strip())
        add(name, mention)

    for match in _BARE_PERSON_RE.finditer(query):
        segment = match.group("rest")
        allow_single = match.group(0).lower().startswith(("who is", "who was"))

        name, mention = _extract_name_from_segment(segment, allow_single)
        add(name, mention if mention else name)

    return names, mentions


def detect_meeting_number(query: str) -> Optional[int]:
    for pattern in _MEETING_PATTERNS:
        match = pattern.search(query.lower())
        if match:
            return int(match.group(1))
    return None


def extract_department_hint(query: str) -> Optional[str]:
    match = _DEPARTMENT_RE.search(query)

    if not match:
        return None

    department = re.sub(
        r"\b(?:works|working|do|does|did|the|of|in|on|at)\b.*$",
        "",
        match.group("department"),
        flags=re.IGNORECASE,
    ).strip(" ?,;")

    department = re.sub(r"\s+", " ", department)

    if len(department.split()) < 2:
        return None

    return department


ADMISSION_CUE = re.compile(
    r"\badmission\b|\bget admitted\b|\bapply\s+(?:for|to)\b|"
    r"\bentry\s+test\b|\beligibility\b|\brequirements\b|"
    r"\bmerit\s+list\b|\bselection\s+criteria\b|\bapplication\s+form\b",
    re.IGNORECASE,
)


def _score_intents(query_lower: str) -> dict[str, float]:
    scores = {intent: 0.0 for intent in ALL_INTENTS}

    def add(intent: str, pattern: str, weight: float) -> None:
        if re.search(pattern, query_lower):
            scores[intent] += weight

    add(INTENT_UG_ADMISSION, r"\bundergraduate\b", 6)
    add(INTENT_UG_ADMISSION, r"\bug\b", 5)
    add(INTENT_UG_ADMISSION, r"\bbs\b|\bb\.?s\.?\b|\bbachelor(?:'s)?\b", 6)

    add(INTENT_PG_ADMISSION, r"\bpost-?graduate\b", 6)
    add(INTENT_PG_ADMISSION, r"\bpg\b", 5)
    add(
        INTENT_PG_ADMISSION,
        r"\bmaster(?:'s)?\b|\bm\.?sc\.?\b|\bms\b|\bm\.?phil\.?\b|"
        r"\bph\.?d\.?\b|\bdoctor of philosophy\b|\bdoctoral\b",
        6,
    )

    add(INTENT_ADMISSION_GENERAL, ADMISSION_CUE, 4)

    add(INTENT_UG_ADMISSION, ADMISSION_CUE, 2)
    add(INTENT_PG_ADMISSION, ADMISSION_CUE, 2)

    add(
        INTENT_FEES_SCHOLARSHIP,
        r"\bfees?\b|\btuition\b|\bcost\b|\bprice\b|\bscholarship\b|"
        r"\bfinancial\s+aid\b|\bstipend\b|\bconcession\b|\bwaiver\b|"
        r"\bper\s+credit\s+hour\b|\bfee\s+structure\b",
        6,
    )

    add(
        INTENT_ACADEMIC_REGULATIONS,
        r"\bacademic\s+regulations?\b|\bpolic(?:y|ies)\b|"
        r"\bregulations?\b|\bhandbook\b|\brules?\b|"
        r"\bexamination\s+(?:system|regulations|policy)\b|"
        r"\bgrading\b|\bcgpa\b|\bdegree\s+requirements?\b|"
        r"\bsyllabus\b|\bcurriculum\b|\bscheme\s+of\s+studies\b",
        5,
    )

    add(
        INTENT_ADMINISTRATIVE,
        r"\badministrative\b|\badministration\b|\boffice\b|\bcommittee\b|"
        r"\bsyndicate\b|\bcouncil\b|\bsenate\b|\bregistrar\b|"
        r"\baccounts\b|\bfinance\b|\bapproval\b|\bappointment\b|"
        r"\bconstitution\b|\bbureaucracy\b",
        5,
    )

    add(INTENT_ADMINISTRATIVE, r"\badministrative\b", 4)

    add(
        INTENT_FACULTY,
        r"\bfaculty\b|\bprofessor\b|\bprof\.?\b|\bdr\.?\b|\bstaff\b|"
        r"\bteacher\b|\bassistant\s+professor\b|\bassociate\s+professor\b|"
        r"\bresearch\s+supervisor\b|\badviser\b|"
        r"\bfaculty\s+(?:members?|list|directory|profiles?)\b",
        4,
    )

    add(INTENT_FACULTY, r"\bdepartment\b", 1)

    add(
        INTENT_GENERAL,
        r"\buniversity\b|\bcampus\b|\bhistory\b|\baccr\w*\b|"
        r"\bprograms?\s+(?:offered|available)\b|\bcontact\b|"
        r"\blocation\b|\bvision\b|\bmission\b|\buet\s+peshawar\b",
        2,
    )

    return scores


def _add_unique(target: list[str], value: str) -> None:
    if value and value not in target:
        target.append(value)


def _level_scores(query_lower: str) -> tuple[float, float]:
    ug = 0.0
    pg = 0.0

    if re.search(r"\bundergraduate\b|\bug\b", query_lower):
        ug += 6
    if re.search(r"\bbs\b|\bb\.?s\.?\b|\bbachelor(?:'s)?\b", query_lower):
        ug += 6

    if re.search(r"\bpost-?graduate\b|\bpg\b", query_lower):
        pg += 6
    if re.search(
        r"\bmaster(?:'s)?\b|\bm\.?sc\.?\b|\bms\b|\bm\.?phil\.?\b|"
        r"\bph\.?d\.?\b|\bdoctor of philosophy\b|\bdoctoral\b",
        query_lower,
    ):
        pg += 6

    return ug, pg


def _dedupe_terms(original: str, extra: str) -> str:
    def key(token: str) -> str:
        return re.sub(r"[?.,!;:']", "", token).casefold()

    original_tokens = re.findall(r"\S+", original)
    existing = {key(token) for token in original_tokens}
    result = list(original_tokens)

    for token in re.findall(r"\S+", extra):
        token_key = key(token)

        if token_key and token_key not in existing:
            result.append(token)
            existing.add(token_key)

    return " ".join(result)


def _build_rewritten(plan: QueryPlan) -> str:
    hints: list[str] = []

    if plan.intent == INTENT_UG_ADMISSION:
        hints.append(
            "undergraduate BS bachelor admission requirements "
            "eligibility criteria prospectus"
        )
    elif plan.intent == INTENT_PG_ADMISSION:
        hints.append(
            "postgraduate master MS MPhil PhD admission requirements "
            "eligibility criteria prospectus"
        )
    elif plan.intent == INTENT_ADMISSION_GENERAL:
        hints.append(
            "admission requirements eligibility criteria prospectus "
            "undergraduate postgraduate"
        )
    elif plan.intent == INTENT_FACULTY:
        hints.append(
            "faculty member faculty profile staff department "
            "qualifications designation research publication"
        )
    elif plan.intent == INTENT_FEES_SCHOLARSHIP:
        hints.append(
            "fees tuition scholarship financial aid stipend concession "
            "fee structure"
        )
    elif plan.intent == INTENT_ACADEMIC_REGULATIONS:
        hints.append(
            "academic regulations policies rules handbook examination "
            "grading degree requirements"
        )
    elif plan.intent == INTENT_ADMINISTRATIVE:
        hints.append(
            "administrative office committee syndicate council registrar "
            "official document regulations"
        )
    else:
        hints.append("university UET Peshawar")

    if plan.department_hint:
        hints.append(f"department {plan.department_hint} faculty list")

    if plan.meeting_number is not None:
        hints.append(
            f"SYN{plan.meeting_number} syndicate meeting minutes"
        )

    if plan.preferred_prospectus_levels:
        hints.append(
            " ".join(
                "UG prospectus" if level == "UG" else "PG prospectus"
                for level in plan.preferred_prospectus_levels
            )
        )

    return _dedupe_terms(plan.original, " ".join(hints))


class QueryUnderstanding:
    def understand(self, query: str) -> QueryPlan:
        original = re.sub(r"\s+", " ", query).strip()

        if not original:
            raise ValueError("Query cannot be empty.")

        query_lower = original.lower()
        scores = _score_intents(query_lower)

        person_names, person_mentions = extract_person_names(original)
        department_hint = extract_department_hint(original)
        meeting_number = detect_meeting_number(original)

        if person_names:
            scores[INTENT_FACULTY] += 20

        if department_hint and (
            scores[INTENT_FACULTY] >= 4
            or re.search(r"\bwho\s+are\b|\bfaculty\b", query_lower)
        ):
            scores[INTENT_FACULTY] += 4

        ug_level, pg_level = _level_scores(query_lower)
        admission = scores[INTENT_ADMISSION_GENERAL]
        fees = scores[INTENT_FEES_SCHOLARSHIP]
        academic = scores[INTENT_ACADEMIC_REGULATIONS]
        administrative = scores[INTENT_ADMINISTRATIVE]
        faculty = scores[INTENT_FACULTY]

        intent = INTENT_GENERAL
        confidence = 0.0
        confident = False
        secondary: list[str] = []

        if faculty >= 12 and (person_names or department_hint):
            intent = INTENT_FACULTY
            confidence = min(1.0, 0.65 + faculty / 40)
            confident = True
        elif fees >= 6 and fees >= admission:
            intent = INTENT_FEES_SCHOLARSHIP
            confidence = min(1.0, 0.6 + fees / 30)
            confident = fees >= 8
            if admission >= 3:
                _add_unique(secondary, INTENT_ADMISSION_GENERAL)
        elif ADMISSION_CUE.search(query_lower):
            if ug_level > 0 and pg_level > 0:
                intent = INTENT_ADMISSION_GENERAL
                confidence = 0.55
                confident = False
                _add_unique(secondary, INTENT_UG_ADMISSION)
                _add_unique(secondary, INTENT_PG_ADMISSION)
            elif ug_level > 0:
                intent = INTENT_UG_ADMISSION
                confidence = min(1.0, 0.7 + ug_level / 30)
                confident = True
            elif pg_level > 0:
                intent = INTENT_PG_ADMISSION
                confidence = min(1.0, 0.7 + pg_level / 30)
                confident = True
            else:
                intent = INTENT_ADMISSION_GENERAL
                confidence = 0.7
                confident = True
        elif academic >= 5 and academic >= administrative:
            intent = INTENT_ACADEMIC_REGULATIONS
            confidence = min(1.0, 0.6 + academic / 30)
            confident = academic >= 8
        elif administrative >= 5:
            intent = INTENT_ADMINISTRATIVE
            confidence = min(1.0, 0.6 + administrative / 30)
            confident = administrative >= 8
        elif faculty >= 4:
            intent = INTENT_FACULTY
            confidence = min(1.0, 0.55 + faculty / 40)
            confident = faculty >= 8 and bool(person_names or department_hint)
        else:
            ranked = sorted(
                ((score, name) for name, score in scores.items() if score > 0),
                reverse=True,
            )

            if ranked and ranked[0][0] >= 6:
                intent = ranked[0][1]
                confidence = min(1.0, 0.5 + ranked[0][0] / 30)
                confident = ranked[0][0] >= 8

                if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 2:
                    confident = False

        for score, name in sorted(
            ((score, name) for name, score in scores.items() if score > 0),
            reverse=True,
        ):
            if name != intent and score >= max(3.0, confidence * 3):
                _add_unique(secondary, name)

        preferred_levels: list[str] = []
        if intent == INTENT_UG_ADMISSION or (
            intent == INTENT_ADMISSION_GENERAL and "ug" in query_lower
        ):
            _add_unique(preferred_levels, "UG")
        if intent == INTENT_PG_ADMISSION or (
            intent == INTENT_ADMISSION_GENERAL and "pg" in query_lower
        ):
            _add_unique(preferred_levels, "PG")

        if INTENT_UG_ADMISSION in secondary and "UG" not in preferred_levels:
            _add_unique(preferred_levels, "UG")
        if INTENT_PG_ADMISSION in secondary and "PG" not in preferred_levels:
            _add_unique(preferred_levels, "PG")

        hard_source_type = None
        hard_prospectus_level = None

        if confident and intent == INTENT_ADMISSION_GENERAL:
            hard_source_type = "prospectus"
        elif (
            confident
            and intent in (INTENT_UG_ADMISSION, INTENT_PG_ADMISSION)
            and len(preferred_levels) == 1
        ):
            hard_prospectus_level = preferred_levels[0]

        plan = QueryPlan(
            original=original,
            rewritten="",
            intent=intent,
            secondary_intents=secondary,
            confidence=confidence,
            is_confident=confident,
            meeting_number=meeting_number,
            person_names=person_names,
            person_mentions=person_mentions,
            department_hint=department_hint,
            hard_source_type=hard_source_type,
            hard_prospectus_level=hard_prospectus_level,
            preferred_source_types=(
                ["prospectus"]
                if intent in (
                    INTENT_ADMISSION_GENERAL,
                    INTENT_UG_ADMISSION,
                    INTENT_PG_ADMISSION,
                    INTENT_FEES_SCHOLARSHIP,
                )
                else []
            ),
            preferred_prospectus_levels=preferred_levels,
            preferred_sections=[],
        )

        plan.rewritten = _build_rewritten(plan)
        return plan
