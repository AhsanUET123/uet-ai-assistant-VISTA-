
import uuid
import re
from pathlib import Path
from collections import Counter, defaultdict
from inspect import signature

from qdrant_client.models import (
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    FilterSelector,
)

from app.database.qdrant_db import (
    QdrantDatabase,
    COLLECTION_NAME,
)

from app.embeddings.embedding_model import EmbeddingModel

from app.ingestion.pdf_parser import extract_pdf_text
from app.ingestion.cleaner import clean_text
from app.ingestion.chunker import chunk_text


# ============================================================
# CONFIGURATION
# ============================================================

PROSPECTUSES = {
    "UG": Path(
        "uploaded_docs/UG-Prospectus-2025-26-03-11-2025.pdf"
    ),
    "PG": Path(
        "uploaded_docs/PG-Prospectus-2025-26-final-copy-09-9-25.pdf"
    ),
}

CHUNK_SIZE = 400
CHUNK_OVERLAP = 5

# SAFETY: Keep True until classification is approved.
DRY_RUN = True

SAMPLES_PER_CATEGORY = 2
REVIEW_SAMPLES = 20


# ============================================================
# REGEX HELPERS
# ============================================================

def matches_any(text: str, patterns: list[str]) -> bool:
    """Check whether any regular expression matches the text."""

    return any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in patterns
    )


def calculate_score(text: str, patterns: dict[str, int]) -> int:
    """Calculate weighted classification score."""

    score = 0

    for pattern, weight in patterns.items():
        if re.search(pattern, text, re.IGNORECASE):
            score += weight

    return score


# ============================================================
# UNDERGRADUATE PROGRAM CLASSIFICATION
# ============================================================

UG_ENGINEERING_PATTERNS = {
    r"\bb\.?\s*sc\.?\s+engineering\b": 5,
    r"\bbachelor\s+of\s+science\s+in\s+engineering\b": 5,
    r"\bbachelor\s+of\s+engineering\b": 5,
    r"\bengineering\s+program(?:me)?\b": 5,
    r"\bscheme\s+of\s+studies\b": 1,
    r"\bengineering\s+courses\b": 2,
    r"\bdepartment\s+of\s+engineering\b": 1,
}

UG_NON_ENGINEERING_PATTERNS = {
    r"\bnon[- ]engineering\s+program(?:me)?\b": 6,
    r"\bbachelor\s+of\s+business\s+administration\b": 5,
    r"\bbba\b": 4,
    r"\bbachelor\s+of\s+computer\s+science\b": 5,
    r"\bbachelor\s+of\s+science\s+in\s+computer\s+science\b": 5,
    r"\bbachelor\s+of\s+architecture\b": 5,
    r"\bb\.?\s*arch\b": 4,
    r"\bbachelor\s+of\s+science\s+in\s+mathematics\b": 5,
    r"\bbachelor\s+of\s+science\s+in\s+physics\b": 5,
    r"\bbachelor\s+of\s+science\s+in\s+chemistry\b": 5,
}


def classify_ug_program(text: str) -> str:

    engineering_score = calculate_score(
        text,
        UG_ENGINEERING_PATTERNS
    )

    non_engineering_score = calculate_score(
        text,
        UG_NON_ENGINEERING_PATTERNS
    )

    if (
        engineering_score >= 5
        and engineering_score > non_engineering_score
    ):
        return "UG_ENGINEERING"

    if (
        non_engineering_score >= 5
        and non_engineering_score > engineering_score
    ):
        return "UG_NON_ENGINEERING"

    return "GENERAL"


# ============================================================
# POSTGRADUATE PROGRAM CLASSIFICATION
# ============================================================

PHD_PATTERNS = {
    r"\bph\.?\s*d\.?\s+degree\s+program\b": 7,
    r"\bph\.?\s*d\.?\s+degree\s+requirements\b": 7,
    r"\bph\.?\s*d\.?\s+admission\b": 7,
    r"\badmission\s+in\s+(?:the\s+)?ph\.?\s*d\.?\s+program\b": 7,
    r"\bdoctor\s+of\s+philosophy\b": 6,
    r"\bminimum\s+56\s+credit\s+hours\b": 6,
    r"\b20\s+credit\s+hours\b.*\b36\s+credit\s+hours\b": 6,
    r"\bph\.?\s*d\.?\s+comprehensive\s+examination\b": 5,
    r"\bph\.?\s*d\.?\s+thesis\s+defen[cs]e\b": 5,
}

MASTERS_PATTERNS = {
    r"\bmaster(?:'s)?\s+degree\s+program\b": 6,
    r"\bmaster(?:'s)?\s+program\b": 6,
    r"\bmaster\s+of\s+science\b": 6,
    r"\bmaster\s+of\s+philosophy\b": 6,
    r"\bm\.?\s*sc\.?\s+program(?:me)?\b": 6,
    r"\bm\.?\s*phil\.?\s+program(?:me)?\b": 6,
    r"\bm\.?\s*arch\.?\s+program(?:me)?\b": 6,
    r"\bms\s+program(?:me)?\b": 6,
    r"\bmaster'?s\s+degree\s+requirements\b": 6,
    r"\bmaster'?s\s+admission\b": 6,
}


def classify_pg_program(text: str) -> str:

    phd_score = calculate_score(text, PHD_PATTERNS)

    masters_score = calculate_score(
        text,
        MASTERS_PATTERNS
    )

    if phd_score >= 5 and phd_score > masters_score:
        return "PHD"

    if masters_score >= 5 and masters_score > phd_score:
        return "MASTERS"

    return "GENERAL"


# ============================================================
# PROGRAM TYPE CLASSIFICATION
# ============================================================

def classify_program_type(text: str, level: str) -> str:

    if level == "UG":
        return classify_ug_program(text)

    if level == "PG":
        return classify_pg_program(text)

    return "GENERAL"


# ============================================================
# SECTION CLASSIFICATION
# ============================================================

SECTION_PATTERNS = {

    "ADMISSION": {
        r"\badmission\s+(?:requirements|criteria|procedure|policy)\b": 5,
        r"\beligibility\s+criteria\b": 5,
        r"\bcriteria\s+for\s+admission\b": 5,
        r"\bapply\s+for\s+admission\b": 4,
        r"\bentry\s+test\b": 4,
        r"\badmission\s+test\b": 4,
        r"\bapplication\s+form\b": 3,
        r"\bmerit\s+list\b": 3,
        r"\bselection\s+criteria\b": 3,
        r"\bminimum\s+qualification\s+for\s+admission\b": 5,
    },

    "COURSE_STRUCTURE": {
        r"\bscheme\s+of\s+studies\b": 5,
        r"\bcourse\s+structure\b": 5,
        r"\bcurriculum\b": 3,
        r"\bsemester\s+(?:wise|plan)\b": 4,
        r"\bcourse\s+code\b": 3,
        r"\bcredit\s+hours\b": 1,
        r"\bapproved\s+courses\b": 4,
        r"\bfirst\s+semester\b": 2,
        r"\bsecond\s+semester\b": 2,
        r"\bthird\s+semester\b": 2,
        r"\bfourth\s+semester\b": 2,
    },

    "DEGREE_REQUIREMENTS": {
        r"\bdegree\s+requirements\b": 6,
        r"\baward\s+of\s+(?:the\s+)?degree\b": 5,
        r"\brequirements\s+for\s+(?:the\s+)?degree\b": 5,
        r"\bminimum\s+cgpa\b": 4,
        r"\bminimum\s+gpa\b": 4,
        r"\bthesis\s+defen[cs]e\b": 4,
        r"\bcomprehensive\s+examination\b": 3,
        r"\bcompletion\s+of\s+(?:the\s+)?degree\b": 4,
        r"\btotal\s+credit\s+hours\s+required\b": 4,
        r"\bminimum\s+56\s+credit\s+hours\b": 5,
    },

    "FEES": {
        r"\bfee\s+structure\b": 6,
        r"\btuition\s+fee\b": 5,
        r"\badmission\s+fee\b": 4,
        r"\bregistration\s+fee\b": 4,
        r"\bsecurity\s+fee\b": 4,
        r"\bper\s+credit\s+hour\b": 4,
        r"\bsemester\s+fee\b": 5,
        r"\bhostel\s+charges\b": 3,
        r"\btotal\s+fee\b": 4,
        r"\binstallments?\b": 3,
    },

    "RESEARCH": {
        r"\bresearch\s+areas\b": 5,
        r"\bresearch\s+objectives\b": 5,
        r"\bresearch\s+projects\b": 5,
        r"\bresearch\s+methodology\b": 5,
        r"\bresearch\s+facilities\b": 4,
        r"\bresearch\s+center\b": 4,
        r"\bresearch\s+centre\b": 4,
        r"\bresearch\s+activities\b": 4,
        r"\bareas\s+of\s+research\b": 5,
    },
}


def classify_section(text: str) -> str:

    scores = {
        section: calculate_score(text, patterns)
        for section, patterns in SECTION_PATTERNS.items()
    }

    best_section = max(scores, key=scores.get)
    best_score = scores[best_section]

    # Weak matches remain OTHER.
    if best_score < 5:
        return "OTHER"

    sorted_scores = sorted(
        scores.values(),
        reverse=True
    )

    # Avoid uncertain classifications.
    if len(sorted_scores) > 1:
        if best_score == sorted_scores[1]:
            return "OTHER"

    return best_section


# ============================================================
# CHUNK CLASSIFICATION
# ============================================================

def classify_chunk(text: str, level: str) -> dict:

    return {
        "prospectus_level": level,
        "program_type": classify_program_type(text, level),
        "section": classify_section(text),
    }


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

def print_classification_report(records: list[dict]) -> None:

    print("\n" + "=" * 65)
    print("PROSPECTUS CLASSIFICATION REPORT")
    print("=" * 65)

    level_counts = Counter(
        record["metadata"]["prospectus_level"]
        for record in records
    )

    program_counts = Counter(
        record["metadata"]["program_type"]
        for record in records
    )

    section_counts = Counter(
        record["metadata"]["section"]
        for record in records
    )

    print("\nPROSPECTUS LEVEL COUNTS")

    for category, count in sorted(level_counts.items()):
        print(f"{category:25} {count}")

    print("\nPROGRAM TYPE COUNTS")

    for category, count in sorted(program_counts.items()):
        print(f"{category:25} {count}")

    print("\nSECTION COUNTS")

    for category, count in sorted(section_counts.items()):
        print(f"{category:25} {count}")

    # --------------------------------------------------------
    # REPRESENTATIVE SAMPLES
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("REPRESENTATIVE CLASSIFICATION SAMPLES")
    print("=" * 65)

    grouped = defaultdict(list)

    for record in records:

        key = (
            record["metadata"]["prospectus_level"],
            record["metadata"]["program_type"],
            record["metadata"]["section"],
        )

        grouped[key].append(record)

    for key in sorted(grouped):

        print(
            f"\n{key} — {len(grouped[key])} chunks"
        )

        for record in grouped[key][:SAMPLES_PER_CATEGORY]:

            print(
                f"\nSource: {record['source']} | "
                f"Page: {record['page_number']}"
            )

            print(
                record["text"][:350].replace("\n", " ")
            )

    # --------------------------------------------------------
    # TARGETED REVIEW CANDIDATES
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("TARGETED REVIEW CANDIDATES")
    print("=" * 65)

    candidates = []

    strong_fee_patterns = [
        r"\bfee structure\b",
        r"\btuition fee\b",
        r"\bregistration fee\b",
        r"\bsecurity fee\b",
        r"\bsemester fee\b",
        r"\binstallments?\b",
        r"\bper credit hour\b",
    ]

    strong_course_patterns = [
        r"\bcourse code\b",
        r"\bscheme of studies\b",
        r"\blist of approved courses\b",
        r"\bsemester\s+[1-9]\b",
        r"\b[A-Z]{2,5}[- ]?\d{3,4}[A-Z]?\b",
    ]

    for record in records:

        text = record["text"]
        metadata = record["metadata"]

        reasons = []

        if (
            metadata["program_type"] == "PHD"
            and not matches_any(text, list(PHD_PATTERNS))
        ):
            reasons.append("Weak PhD evidence")

        if (
            metadata["program_type"] == "MASTERS"
            and not matches_any(text, list(MASTERS_PATTERNS))
        ):
            reasons.append("Weak Master's evidence")

        if (
            metadata["section"] == "FEES"
            and not matches_any(text, strong_fee_patterns)
        ):
            reasons.append("Weak fee evidence")

        if (
            metadata["section"] == "COURSE_STRUCTURE"
            and not matches_any(text, strong_course_patterns)
        ):
            reasons.append("Weak course structure evidence")

        if reasons:
            candidates.append((record, reasons))

    print(f"\nTotal review candidates: {len(candidates)}")

    for record, reasons in candidates[:REVIEW_SAMPLES]:

        print("\n" + "-" * 65)

        print(
            f"Source: {record['source']} | "
            f"Page: {record['page_number']}"
        )

        print(f"Metadata: {record['metadata']}")

        print(
            f"Review reason: {', '.join(reasons)}"
        )

        print(
            record["text"][:500].replace("\n", " ")
        )


# ============================================================
# CHUNKER COMPATIBILITY
# ============================================================

def create_chunks(text: str) -> list[str]:

    parameters = signature(chunk_text).parameters

    kwargs = {}

    if "chunk_size" in parameters:
        kwargs["chunk_size"] = CHUNK_SIZE

    if "overlap" in parameters:
        kwargs["overlap"] = CHUNK_OVERLAP

    elif "chunk_overlap" in parameters:
        kwargs["chunk_overlap"] = CHUNK_OVERLAP

    result = chunk_text(text, **kwargs)

    if isinstance(result, str):
        return [result] if result.strip() else []

    return [
        item.strip() if isinstance(item, str) else str(item).strip()
        for item in result
        if item and str(item).strip()
    ]


# ============================================================
# EMBEDDING GENERATION
# ============================================================

def generate_embeddings(texts: list[str]):

    model = EmbeddingModel()

    method_names = [
        "generate_embeddings",
        "embed_texts",
        "get_embeddings",
        "encode",
    ]

    for method_name in method_names:

        method = getattr(model, method_name, None)

        if callable(method):
            return method(texts)

    raise AttributeError(
        "No supported embedding method found in EmbeddingModel. "
        "Expected one of: " + ", ".join(method_names)
    )


# ============================================================
# MAIN INDEXING FUNCTION
# ============================================================

def index_prospectuses() -> None:

    print("\nStarting prospectus processing...")

    records = []

    # --------------------------------------------------------
    # STEP 1: EXTRACT, CLEAN, CHUNK AND CLASSIFY
    # --------------------------------------------------------

    for level, pdf_path in PROSPECTUSES.items():

        if not pdf_path.exists():
            raise FileNotFoundError(
                f"Prospectus not found: {pdf_path}"
            )

        print(f"\nProcessing: {pdf_path.name}")

        pages = extract_pdf_text(str(pdf_path))

        for page in pages:

            raw_text = page.get("text", "")

            if not raw_text.strip():
                continue

            cleaned_text = clean_text(raw_text)

            if not cleaned_text.strip():
                continue

            chunks = create_chunks(cleaned_text)

            for chunk_index, chunk in enumerate(chunks):

                metadata = classify_chunk(chunk, level)

                records.append({
                    "text": chunk,
                    "source": pdf_path.name,
                    "page_number": page["page_number"],
                    "chunk_index": chunk_index,
                    "title": pdf_path.stem,
                    "metadata": metadata,
                })

        print(f"Pages extracted: {len(pages)}")

    if not records:

        print("No chunks were generated. Nothing to index.")
        return

    # --------------------------------------------------------
    # STEP 2: REPORT
    # --------------------------------------------------------

    print(f"\nTotal chunks generated: {len(records)}")

    print_classification_report(records)

    # --------------------------------------------------------
    # STEP 3: DRY RUN CHECK
    # --------------------------------------------------------

    if DRY_RUN:

        print("\n" + "=" * 65)
        print("DRY RUN COMPLETED")
        print("=" * 65)

        print("No embeddings were generated.")
        print("No Qdrant connection was opened.")
        print("No existing vectors were deleted.")
        print("No new vectors were uploaded.")

        print("\nReview the classification report before indexing.")

        return

    # --------------------------------------------------------
    # STEP 4: GENERATE EMBEDDINGS
    # --------------------------------------------------------

    print("\nGenerating embeddings...")

    texts = [
        record["text"]
        for record in records
    ]

    embeddings = generate_embeddings(texts)

    if len(embeddings) != len(records):

        raise ValueError(
            f"Embedding count mismatch: "
            f"{len(embeddings)} embeddings for "
            f"{len(records)} chunks."
        )

    print(f"Embeddings generated: {len(embeddings)}")

    # --------------------------------------------------------
    # STEP 5: PREPARE QDRANT POINTS
    # --------------------------------------------------------

    points = []

    for record, embedding in zip(records, embeddings):

        unique_string = (
            f"{record['source']}:"
            f"{record['page_number']}:"
            f"{record['chunk_index']}"
        )

        point_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_DNS,
                unique_string
            )
        )

        payload = {
            "text": record["text"],
            "source": record["source"],
            "page_number": record["page_number"],
            "chunk_index": record["chunk_index"],
            "source_type": "prospectus",
            "title": record["title"],
            "academic_year": "2025-26",
            **record["metadata"],
        }

        points.append(
            PointStruct(
                id=point_id,
                vector=embedding,
                payload=payload,
            )
        )

    # --------------------------------------------------------
    # STEP 6: CONNECT TO QDRANT
    # --------------------------------------------------------

    db = QdrantDatabase()

    db.create_collection()

    client = db.get_client()

    try:

        # ----------------------------------------------------
        # STEP 7: DELETE ONLY EXISTING PROSPECTUS RECORDS
        # ----------------------------------------------------

        for pdf_path in PROSPECTUSES.values():

            print(
                f"\nReplacing existing records for: "
                f"{pdf_path.name}"
            )

            client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[
                            FieldCondition(
                                key="source",
                                match=MatchValue(
                                    value=pdf_path.name
                                ),
                            )
                        ]
                    )
                ),
                wait=True,
            )

        # ----------------------------------------------------
        # STEP 8: UPSERT NEW POINTS
        # ----------------------------------------------------

        print("\nUploading prospectus points...")

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True,
        )

        print("\n" + "=" * 65)
        print("PROSPECTUS INDEXING COMPLETED")
        print("=" * 65)

        print(f"Total chunks indexed: {len(points)}")

    finally:

        client.close()


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":
    index_prospectuses()
