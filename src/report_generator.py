"""Exportable Markdown and PDF report generator."""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from fpdf import FPDF, XPos, YPos

from src.matcher import RoleMatchResult
from src.resume_parser import ParsedResume

DISCLAIMER_TEXT = (
    "Responsible Use Disclaimer: Match scores, skill-gap indicators, and AI-generated feedback "
    "are indicative decision-support insights derived from a curated IT career dataset and "
    "text/embedding similarity. They do not represent hiring probabilities, formal credential "
    "assessments, or a replacement for human career counselling."
)


def _pdf_safe(text: str) -> str:
    """Normalize Unicode punctuation to Latin-1 safe characters for core PDF fonts."""
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2022": "-",
        "\u2026": "...",
        "\u00a0": " ",
        "\u2192": "->",
        "\u2713": "[x]",
        "\u2717": "[ ]",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    # Strip markdown bold/code markers lightly for cleaner PDF prose
    text = text.replace("**", "").replace("`", "")
    return text.encode("latin-1", errors="ignore").decode("latin-1")


def generate_markdown_report(
    resume: ParsedResume,
    ranked_matches: List[RoleMatchResult],
    selected_match: RoleMatchResult,
    match_explanation: Optional[str] = None,
    resume_feedback: Optional[str] = None,
    learning_roadmap: Optional[str] = None,
) -> str:
    """Generate a clean Markdown summary report of role matches, gaps, and roadmap."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# IT Career Matchmaker & Resume Analysis Report",
        f"*Generated on {timestamp}*",
        "",
        f"> **{DISCLAIMER_TEXT}**",
        "",
        "## 1. Extracted Resume Overview",
        f"- **Pages Processed:** {resume.page_count} (via {resume.extraction_method}, in-memory only)",
        f"- **Detected Sections:** {', '.join(resume.sections.keys()) or 'Unstructured text'}",
        f"- **Detected Technical Skills ({len(resume.extracted_skills)}):** {', '.join(resume.extracted_skills) or 'None'}",
        "",
        "## 2. Top Ranked IT Roles",
        "| Rank | Role | Hybrid Score | Skill Coverage | Semantic Similarity |",
        "|---:|---|---:|---:|---:|",
    ]
    for idx, m in enumerate(ranked_matches[:5], start=1):
        lines.append(
            f"| {idx} | {m.role_title} | {m.hybrid_score:.1f}% | "
            f"{m.skill_coverage_score:.1f}% | {m.semantic_similarity_score:.1f}% |"
        )

    lines.extend(
        [
            "",
            f"## 3. Deep-Dive Role & Skill-Gap Analysis: {selected_match.role_title}",
            f"- **Experience Level:** {selected_match.experience_level}",
            f"- **Hybrid Score:** {selected_match.hybrid_score:.1f}%",
            f"- **Matched Core Skills ({len(selected_match.matched_core_skills)}):** {', '.join(selected_match.matched_core_skills) or 'None'}",
            f"- **Missing Core Skills ({len(selected_match.missing_core_skills)}):** {', '.join(selected_match.missing_core_skills) or 'None'}",
            f"- **Matched Preferred Skills ({len(selected_match.matched_preferred_skills)}):** {', '.join(selected_match.matched_preferred_skills) or 'None'}",
            f"- **Missing Preferred Skills ({len(selected_match.missing_preferred_skills)}):** {', '.join(selected_match.missing_preferred_skills) or 'None'}",
            "",
            "### Score Breakdown Factors",
        ]
    )
    for factor in selected_match.score_factors:
        lines.append(f"- {factor}")

    if match_explanation:
        lines.extend(["", "## 4. Grounded Match Explanation", match_explanation])
    if resume_feedback:
        lines.extend(["", "## 5. Actionable Resume Improvement Feedback", resume_feedback])
    if learning_roadmap:
        lines.extend(["", "## 6. Personalized Learning Roadmap", learning_roadmap])

    return "\n".join(lines).strip() + "\n"


class _ReportPDF(FPDF):
    def header(self) -> None:
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(90, 100, 115)
        self.cell(0, 8, "IT Career Matchmaker & Resume Analyzer Report", align="R")
        self.ln(10)

    def footer(self) -> None:
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


def generate_pdf_report(
    resume: ParsedResume,
    ranked_matches: List[RoleMatchResult],
    selected_match: RoleMatchResult,
    match_explanation: Optional[str] = None,
    resume_feedback: Optional[str] = None,
    learning_roadmap: Optional[str] = None,
) -> bytes:
    """Render an exportable PDF career analysis report in memory using fpdf2."""
    pdf = _ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    def add_heading(title: str) -> None:
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(20, 55, 110)
        pdf.cell(0, 8, _pdf_safe(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_draw_color(200, 210, 225)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
        pdf.ln(3)

    def add_body(text: str, bold_prefix: str = "") -> None:
        pdf.set_text_color(30, 35, 45)
        if bold_prefix:
            pdf.set_font("Helvetica", "B", 10)
            pdf.write(5.5, _pdf_safe(bold_prefix))
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 5.5, _pdf_safe(text))
        pdf.ln(1.5)

    # Title
    pdf.set_font("Helvetica", "B", 17)
    pdf.set_text_color(15, 35, 75)
    pdf.cell(
        0, 10, "IT Career Matchmaker & Resume Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT
    )
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(100, 110, 125)
    pdf.cell(
        0,
        6,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | In-Memory Analysis",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(2)

    # Disclaimer Box
    pdf.set_fill_color(242, 246, 252)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(60, 70, 85)
    pdf.multi_cell(0, 4.8, _pdf_safe(DISCLAIMER_TEXT), fill=True)
    pdf.ln(3)

    add_heading("1. Extracted Resume Summary")
    add_body(
        f"{resume.page_count} page(s) parsed via {resume.extraction_method}.",
        bold_prefix="Document: ",
    )
    add_body(
        ", ".join(resume.sections.keys()) or "Unstructured text",
        bold_prefix="Detected Sections: ",
    )
    add_body(
        ", ".join(resume.extracted_skills) or "None detected",
        bold_prefix=f"Extracted Skills ({len(resume.extracted_skills)}): ",
    )

    add_heading("2. Top Ranked IT Roles")
    for idx, m in enumerate(ranked_matches[:5], start=1):
        add_body(
            f"{m.role_title} - Hybrid: {m.hybrid_score:.1f}% "
            f"(Skill Coverage: {m.skill_coverage_score:.1f}%, "
            f"Semantic Similarity: {m.semantic_similarity_score:.1f}%)",
            bold_prefix=f"#{idx} ",
        )

    add_heading(f"3. Skill-Gap Analysis: {selected_match.role_title}")
    add_body(
        ", ".join(selected_match.matched_core_skills) or "None",
        bold_prefix="Matched Core Skills: ",
    )
    add_body(
        ", ".join(selected_match.missing_core_skills) or "None",
        bold_prefix="Missing Core Skills: ",
    )
    add_body(
        ", ".join(selected_match.matched_preferred_skills) or "None",
        bold_prefix="Matched Preferred Skills: ",
    )
    add_body(
        ", ".join(selected_match.missing_preferred_skills) or "None",
        bold_prefix="Missing Preferred Skills: ",
    )
    for factor in selected_match.score_factors:
        add_body(f"- {factor}")

    if match_explanation:
        add_heading("4. Grounded Match Explanation")
        add_body(match_explanation)

    if resume_feedback:
        add_heading("5. Resume Improvement Suggestions")
        add_body(resume_feedback)

    if learning_roadmap:
        add_heading("6. Personalized Learning Roadmap")
        add_body(learning_roadmap)

    return bytes(pdf.output())
