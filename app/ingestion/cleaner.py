import re


def clean_text(text: str) -> str:
    """
    Clean extracted PDF text while preserving its meaning.

    Cleaning includes:
    - Normalizing line endings
    - Fixing common PDF extraction artifacts
    - Separating accidentally joined words
    - Removing excessive spaces
    - Removing excessive blank lines
    """

    if not text:
        return ""

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Fix common PDF extraction artifacts
    replacements = {
        "beingrecommended": "being recommended",
        "associatedwith": "associated with",
        "assignedto": "assigned to",
        "coordinatingthe": "coordinating the",
        "thelab's": "the lab's",
        "onthelab's": "on the lab's",
        "externalacademic": "external academic",
        "contributionsand": "contributions and",
        "STEAMworkshops": "STEAM workshops",
        "spanningdigital": "spanning digital",
        "databasedesign": "database design",
        "professionalcapabilities": "professional capabilities",
        "technicalaptitude": "technical aptitude",
        "Departmentof": "Department of",
        "thecourse": "the course",
        "acrosstechnical": "across technical",
        "GlobalResearch": "Global Research",
        "everysuccess": "every success",
        "inhis": "in his",
        "KaliLinux": "Kali Linux",
        "Io T": "IoT",
        "MuhammadAhsan": "Muhammad Ahsan",
        "andconfidently": "and confidently",
        "andContent": "and Content",
        "technicalskills": "technical skills",
        "BurpSuite": "Burp Suite",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    # Fix lowercase-to-uppercase words accidentally joined together.
    # Example: "anEmbedded" -> "an Embedded"
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)

    # Normalize spaces
    text = re.sub(r"[ \t]+", " ", text)

    # Clean individual lines
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]

    text = "\n".join(lines)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()