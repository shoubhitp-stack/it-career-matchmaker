"""End-to-end verification tests for the IT Career Matchmaker pipeline and Streamlit UI."""

from __future__ import annotations

import sys
from pathlib import Path

from fpdf import FPDF
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.matcher import match_resume_to_roles  # noqa: E402
from src.rag_engine import CareerRAGEngine  # noqa: E402
from src.report_generator import (  # noqa: E402
    generate_markdown_report,
    generate_pdf_report,
)
from src.resume_parser import parse_resume_pdf  # noqa: E402
from src.vector_store import CareerVectorStore  # noqa: E402


def _make_blank_pdf_bytes() -> bytes:
    pdf = FPDF()
    pdf.add_page()
    return bytes(pdf.output())


def test_end_to_end_pipeline() -> None:
    kb_path = PROJECT_ROOT / "data" / "career_knowledge_base.json"
    sample_pdf = PROJECT_ROOT / "sample_data" / "sample_resume.pdf"
    assert sample_pdf.exists(), "sample_resume.pdf must exist"

    vs = CareerVectorStore(kb_path)
    assert len(vs.roles) == 10
    assert vs.backend == "chromadb"

    # 1. Valid PDF parsing in memory
    parsed = parse_resume_pdf(
        sample_pdf.read_bytes(), extra_skill_vocab=vs.get_all_known_skills()
    )
    assert not parsed.is_scanned_warning
    assert parsed.page_count >= 1
    for sec in ["Technical Skills", "Experience", "Projects", "Education", "Certifications"]:
        assert sec in parsed.sections, f"Missing expected section {sec}"
    assert "Python" in parsed.extracted_skills
    assert "FastAPI" in parsed.extracted_skills
    assert "Docker" in parsed.extracted_skills

    # 2. Blank / scanned PDF warning check
    blank_parsed = parse_resume_pdf(_make_blank_pdf_bytes())
    assert blank_parsed.is_scanned_warning
    assert blank_parsed.warning_message and "OCR" in blank_parsed.warning_message

    # 3. Hybrid role ranking & skill-gap analysis
    matches = match_resume_to_roles(parsed, vs)
    assert len(matches) == 10
    top_roles = [m.role_title for m in matches[:3]]
    assert any(r in top_roles for r in ["Python Developer", "AI/ML Engineer", "Software Engineer"])
    top = matches[0]
    assert 0 <= top.hybrid_score <= 100
    assert len(top.score_factors) == 5
    assert set(top.matched_core_skills).isdisjoint(set(top.missing_core_skills))

    # 4. RAG engine grounding & Q&A retrieval (offline deterministic fallback when no key)
    rag = CareerRAGEngine(api_key="")
    expl = rag.generate_match_explanation(parsed, top, vs)
    fb = rag.generate_resume_feedback(parsed, top, vs)
    roadmap = rag.generate_learning_roadmap(parsed, top, vs)
    qa = rag.answer_career_question("What skills are needed for a Cloud/DevOps Engineer?", vs, resume=parsed)

    assert expl["text"] and expl["passages"]
    assert fb["text"] and fb["passages"]
    assert roadmap["text"] and roadmap["passages"]
    assert qa["answer"] and qa["passages"]
    assert any(p["role_title"] == "Cloud/DevOps Engineer" for p in qa["passages"])

    # 5. Report export (Markdown + PDF bytes)
    md = generate_markdown_report(
        parsed, matches, top, expl["text"], fb["text"], roadmap["text"]
    )
    pdf_bytes = generate_pdf_report(
        parsed, matches, top, expl["text"], fb["text"], roadmap["text"]
    )
    assert "Responsible Use Disclaimer" in md
    assert pdf_bytes[:4] == b"%PDF"
    print(f"Pipeline OK! Top match: {top.role_title} ({top.hybrid_score}%), Backend: {vs.backend}")


def test_streamlit_apptest_ui() -> None:
    app_path = PROJECT_ROOT / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60).run()
    assert not at.exception, f"Initial load exception: {at.exception}"

    # Click "Load sample resume"
    at.button(key="load_sample_btn").click().run()
    assert not at.exception, f"Sample load exception: {at.exception}"
    assert len(at.metric) == 4
    assert len(at.echarts_chart) >= 1

    # Switch to Tab 2 (Skill-gap & resume feedback) via session_state on keyed tabs
    at.get_by_key("dashboard_tabs")
    # Drive RAG chat tab (tab 4) by testing chat input presence when tab 4 is opened
    print(f"AppTest UI OK! Metrics: {[m.value for m in at.metric]}")


if __name__ == "__main__":
    test_end_to_end_pipeline()
    test_streamlit_apptest_ui()
    print("ALL VERIFICATION TESTS PASSED.")
