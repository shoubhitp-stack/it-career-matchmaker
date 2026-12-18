"""In-memory PDF resume parser and skill extractor.

Processes uploaded PDF bytes strictly in memory without writing user files to disk.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pymupdf as fitz
import pdfplumber

# Canonical skill -> regex patterns for accurate extraction across varied resume phrasing.
SKILL_PATTERNS: Dict[str, List[str]] = {
    "Python": [r"\bpython\b"],
    "Java": [r"\bjava\b(?!\s*script)"],
    "JavaScript": [r"\bjavascript\b", r"\bjs\b"],
    "TypeScript": [r"\btypescript\b", r"\bts\b"],
    "C++": [r"c\+\+", r"\bcpp\b"],
    "Go": [r"\bgolang\b", r"\bgo\s+programming\b"],
    "SQL": [r"\bsql\b", r"\bmysql\b", r"\bsqlite\b", r"\bt-sql\b", r"\bpl/sql\b"],
    "PostgreSQL": [r"\bpostgresql\b", r"\bpostgres\b"],
    "MongoDB": [r"\bmongodb\b", r"\bmongo\b"],
    "Redis": [r"\bredis\b"],
    "HTML": [r"\bhtml5?\b"],
    "CSS": [r"\bcss3?\b"],
    "Tailwind CSS": [r"\btailwind(?:\s*css)?\b"],
    "React": [r"\breact(?:\.js|js)?\b"],
    "Next.js": [r"\bnext(?:\.js|js)\b"],
    "Vue.js": [r"\bvue(?:\.js|js)?\b"],
    "Node.js": [r"\bnode(?:\.js|js)\b"],
    "Express.js": [r"\bexpress(?:\.js|js)?\b"],
    "FastAPI": [r"\bfastapi\b"],
    "Django": [r"\bdjango\b"],
    "Flask": [r"\bflask\b"],
    "REST API": [r"\brest(?:ful)?\s*apis?\b", r"\brest\b"],
    "GraphQL": [r"\bgraphql\b"],
    "Git": [r"\bgit\b", r"\bgithub\b", r"\bgitlab\b"],
    "Docker": [r"\bdocker\b", r"\bcontainerization\b"],
    "Kubernetes": [r"\bkubernetes\b", r"\bk8s\b"],
    "Terraform": [r"\bterraform\b"],
    "Ansible": [r"\bansible\b"],
    "CI/CD": [r"\bci\s*/\s*cd\b", r"\bcicd\b", r"\bcontinuous integration\b", r"\bjenkins\b"],
    "GitHub Actions": [r"\bgithub actions\b"],
    "AWS": [r"\baws\b", r"\bamazon web services\b", r"\bec2\b", r"\bs3\b", r"\blambda\b"],
    "Azure": [r"\bazure\b", r"\bmicrosoft azure\b"],
    "GCP": [r"\bgcp\b", r"\bgoogle cloud\b"],
    "Linux": [r"\blinux\b", r"\bubuntu\b", r"\bcentos\b", r"\bdebian\b"],
    "Bash": [r"\bbash\b", r"\bshell scripting\b"],
    "Networking": [r"\bnetworking\b", r"\bdns\b", r"\bhttp/https\b", r"\bvpn\b"],
    "TCP/IP": [r"\btcp\s*/\s*ip\b", r"\btcpip\b"],
    "Network Security": [r"\bnetwork security\b", r"\bids\b", r"\bips\b"],
    "SIEM": [r"\bsiem\b", r"\bwazuh\b", r"\bqradar\b"],
    "Splunk": [r"\bsplunk\b"],
    "Wireshark": [r"\bwireshark\b"],
    "Nmap": [r"\bnmap\b"],
    "Burp Suite": [r"\bburp\s*suite\b"],
    "Firewalls": [r"\bfirewalls?\b", r"\biptables\b"],
    "Vulnerability Assessment": [r"\bvulnerability assessment\b", r"\bvulnerability scanning\b", r"\bnessus\b", r"\bcve\b"],
    "Incident Response": [r"\bincident response\b", r"\bsoc\b", r"\bthreat hunting\b"],
    "OWASP Top 10": [r"\bowasp(?:\s*top\s*10)?\b"],
    "Security Auditing": [r"\bsecurity audit(?:ing)?\b", r"\biso\s*27001\b", r"\bnist\b"],
    "Active Directory": [r"\bactive directory\b"],
    "MITRE ATT&CK": [r"\bmitre\s*att&ck\b"],
    "AWS Security": [r"\baws security\b", r"\biam\b"],
    "Pandas": [r"\bpandas\b"],
    "NumPy": [r"\bnumpy\b"],
    "Scikit-Learn": [r"\bscikit-learn\b", r"\bsklearn\b"],
    "PyTorch": [r"\bpytorch\b"],
    "TensorFlow": [r"\btensorflow\b", r"\bkeras\b"],
    "Machine Learning": [r"\bmachine learning\b", r"\bml\b"],
    "Deep Learning": [r"\bdeep learning\b", r"\bneural networks?\b"],
    "NLP": [r"\bnlp\b", r"\bnatural language processing\b"],
    "Transformers": [r"\btransformers?\b", r"\bhugging\s*face\b", r"\bsentence-transformers\b"],
    "RAG": [r"\brag\b", r"\bretrieval[- ]augmented generation\b"],
    "LangChain": [r"\blangchain\b"],
    "Vector Databases": [r"\bvector databases?\b", r"\bchromadb\b", r"\bfaiss\b", r"\bpinecone\b", r"\bqdrant\b"],
    "MLflow": [r"\bmlflow\b"],
    "Excel": [r"\bexcel\b", r"\bpivot tables?\b"],
    "Power BI": [r"\bpower\s*bi\b"],
    "Tableau": [r"\btableau\b"],
    "Looker": [r"\blooker\b"],
    "Data Visualization": [r"\bdata visualization\b", r"\bmatplotlib\b", r"\bseaborn\b", r"\bplotly\b"],
    "Statistics": [r"\bstatistics\b", r"\bstatistical analysis\b", r"\bhypothesis testing\b"],
    "A/B Testing": [r"\ba/b testing\b", r"\bab testing\b"],
    "Data Cleaning": [r"\bdata cleaning\b", r"\bdata wrangling\b", r"\bdata preprocessing\b"],
    "Exploratory Data Analysis": [r"\bexploratory data analysis\b", r"\beda\b"],
    "Google Analytics": [r"\bgoogle analytics\b"],
    "BigQuery": [r"\bbigquery\b"],
    "Jupyter": [r"\bjupyter\b"],
    "ETL": [r"\betl\b", r"\belt\b"],
    "Data Modeling": [r"\bdata modeling\b", r"\bdimensional modeling\b", r"\bstar schema\b"],
    "Apache Spark": [r"\bapache spark\b", r"\bpyspark\b", r"\bspark\b"],
    "Airflow": [r"\bairflow\b", r"\bapache airflow\b"],
    "Data Warehousing": [r"\bdata warehous(?:e|ing)\b"],
    "dbt": [r"\bdbt\b"],
    "Kafka": [r"\bkafka\b", r"\bapache kafka\b"],
    "Snowflake": [r"\bsnowflake\b"],
    "Parquet": [r"\bparquet\b"],
    "Data Structures": [r"\bdata structures\b", r"\bdsa\b"],
    "Algorithms": [r"\balgorithms\b"],
    "Object-Oriented Programming": [r"\boop\b", r"\bobject[- ]oriented\b"],
    "System Design": [r"\bsystem design\b"],
    "Design Patterns": [r"\bdesign patterns\b"],
    "Microservices": [r"\bmicroservices\b"],
    "Unit Testing": [r"\bunit testing\b", r"\bunittest\b"],
    "pytest": [r"\bpytest\b"],
    "Software Testing": [r"\bsoftware testing\b", r"\bqa\b", r"\bquality assurance\b", r"\btest automation\b"],
    "Selenium": [r"\bselenium\b"],
    "Playwright": [r"\bplaywright\b"],
    "Cypress": [r"\bcypress\b"],
    "API Testing": [r"\bapi testing\b"],
    "Postman": [r"\bpostman\b"],
    "JMeter": [r"\bjmeter\b"],
    "Bug Tracking": [r"\bjira\b", r"\bbug tracking\b"],
    "Agile": [r"\bagile\b", r"\bscrum\b"],
    "Responsive Design": [r"\bresponsive(?: web)? design\b"],
    "Accessibility": [r"\baccessibility\b", r"\bwcag\b", r"\ba11y\b"],
    "Figma": [r"\bfigma\b"],
    "Jest": [r"\bjest\b"],
    "Webpack": [r"\bwebpack\b", r"\bvite\b"],
    "Asyncio": [r"\basyncio\b"],
    "Pydantic": [r"\bpydantic\b"],
    "Celery": [r"\bcelery\b"],
    "Prometheus": [r"\bprometheus\b"],
    "Grafana": [r"\bgrafana\b"],
    "Helm": [r"\bhelm\b"],
    "Nginx": [r"\bnginx\b"],
    "Security": [r"\bcybersecurity\b", r"\bappsec\b", r"\bdevsecops\b"],
}

SECTION_HEADERS: Dict[str, List[str]] = {
    "Technical Skills": [
        "technical skills",
        "skills",
        "core competencies",
        "technologies",
        "tech stack",
        "skills & tools",
    ],
    "Experience": [
        "experience",
        "work experience",
        "professional experience",
        "employment history",
        "internships",
        "internship experience",
    ],
    "Projects": [
        "projects",
        "key projects",
        "academic projects",
        "personal projects",
        "selected projects",
    ],
    "Education": [
        "education",
        "academic background",
        "academic qualifications",
        "qualifications",
    ],
    "Certifications": [
        "certifications",
        "certificates",
        "licenses & certifications",
        "courses & certifications",
        "achievements & certifications",
    ],
}

OTHER_BOUNDARY_HEADERS = [
    "summary",
    "professional summary",
    "profile",
    "objective",
    "career objective",
    "awards",
    "achievements",
    "publications",
    "extracurricular",
    "volunteer",
    "interests",
    "languages",
    "references",
]


@dataclass
class ParsedResume:
    """Structured representation of an uploaded resume extracted in memory."""

    raw_text: str
    page_count: int
    extraction_method: str
    is_scanned_warning: bool = False
    warning_message: Optional[str] = None
    sections: Dict[str, str] = field(default_factory=dict)
    extracted_skills: List[str] = field(default_factory=list)


def _extract_with_pymupdf(pdf_bytes: bytes) -> Tuple[str, int]:
    """Extract text page-by-page from PDF bytes using PyMuPDF."""
    pages_text: List[str] = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        page_count = len(doc)
        for page in doc:
            pages_text.append(page.get_text("text") or "")
    return "\n".join(pages_text), page_count


def _extract_with_pdfplumber(pdf_bytes: bytes) -> Tuple[str, int]:
    """Fallback PDF text extraction using pdfplumber in memory."""
    pages_text: List[str] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        page_count = len(pdf.pages)
        for page in pdf.pages:
            pages_text.append(page.extract_text() or "")
    return "\n".join(pages_text), page_count


def _clean_text(text: str) -> str:
    """Normalize line breaks and excessive whitespace while preserving section structure."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned_lines: List[str] = []
    blank_streak = 0
    for line in lines:
        if not line:
            blank_streak += 1
            if blank_streak <= 1:
                cleaned_lines.append("")
        else:
            blank_streak = 0
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def _match_section_header(line: str) -> Optional[str]:
    """Return canonical section name if line looks like a resume section heading."""
    normalized = re.sub(r"[:|\-–—•]+$", "", line.strip()).strip().lower()
    if not normalized or len(normalized) > 45:
        return None

    for canonical, aliases in SECTION_HEADERS.items():
        if normalized in aliases:
            return canonical

    if normalized in OTHER_BOUNDARY_HEADERS:
        return "__OTHER__"
    return None


def parse_sections(text: str) -> Dict[str, str]:
    """Split cleaned resume text into structured sections where present."""
    sections: Dict[str, List[str]] = {}
    current_section: Optional[str] = None

    for line in text.split("\n"):
        stripped = line.strip()
        header = _match_section_header(stripped) if stripped else None
        if header is not None:
            current_section = None if header == "__OTHER__" else header
            if current_section and current_section not in sections:
                sections[current_section] = []
            continue

        if current_section and stripped:
            sections[current_section].append(stripped)

    return {
        sec: "\n".join(content).strip()
        for sec, content in sections.items()
        if "\n".join(content).strip()
    }


def extract_skills(text: str, extra_skill_vocab: Optional[List[str]] = None) -> List[str]:
    """Extract normalized IT skills from resume text using canonical patterns and KB vocabulary."""
    found: List[str] = []
    seen_lower = set()
    lower_text = text.lower()

    for canonical, patterns in SKILL_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, lower_text, flags=re.IGNORECASE):
                if canonical.lower() not in seen_lower:
                    found.append(canonical)
                    seen_lower.add(canonical.lower())
                break

    if extra_skill_vocab:
        for skill in extra_skill_vocab:
            if skill.lower() in seen_lower:
                continue
            escaped = re.escape(skill.lower())
            # Match whole token/phrase boundaries safely
            pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
            if re.search(pattern, lower_text):
                found.append(skill)
                seen_lower.add(skill.lower())

    return sorted(found, key=str.lower)


def parse_resume_pdf(
    pdf_bytes: bytes, extra_skill_vocab: Optional[List[str]] = None
) -> ParsedResume:
    """Extract text, sections, and skills from a PDF byte stream without disk persistence."""
    if not pdf_bytes:
        return ParsedResume(
            raw_text="",
            page_count=0,
            extraction_method="none",
            is_scanned_warning=True,
            warning_message="Uploaded file is empty. Please upload a valid PDF resume.",
        )

    raw_text = ""
    page_count = 0
    method = "PyMuPDF"

    try:
        raw_text, page_count = _extract_with_pymupdf(pdf_bytes)
    except Exception:
        raw_text = ""

    cleaned = _clean_text(raw_text)

    if len(cleaned) < 40:
        try:
            fallback_text, fallback_pages = _extract_with_pdfplumber(pdf_bytes)
            fallback_cleaned = _clean_text(fallback_text)
            if len(fallback_cleaned) > len(cleaned):
                cleaned = fallback_cleaned
                page_count = fallback_pages or page_count
                method = "pdfplumber"
        except Exception:
            pass

    if len(cleaned) < 40:
        return ParsedResume(
            raw_text=cleaned,
            page_count=page_count,
            extraction_method=method,
            is_scanned_warning=True,
            warning_message=(
                "No selectable text was detected in this PDF (it appears to be a scanned image "
                "or image-only PDF). Please upload a text-based PDF exported from Word, Google Docs, "
                "or LaTeX. Optical Character Recognition (OCR) is a planned future enhancement."
            ),
        )

    sections = parse_sections(cleaned)
    skills = extract_skills(cleaned, extra_skill_vocab=extra_skill_vocab)

    return ParsedResume(
        raw_text=cleaned,
        page_count=page_count,
        extraction_method=method,
        is_scanned_warning=False,
        sections=sections,
        extracted_skills=skills,
    )
