"""Generate a realistic sample IT student PDF resume for end-to-end testing."""

from pathlib import Path
from fpdf import FPDF, XPos, YPos


def create_sample_resume(output_path: Path) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, "Aarav Sharma", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        0,
        6,
        "Bengaluru, India | aarav.sharma@example.com | github.com/aarav-dev | B.Tech CSE (2026)",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(4)

    sections = [
        (
            "SUMMARY",
            "Final-year Computer Science undergraduate passionate about backend engineering, "
            "Python APIs, applied machine learning, and data-driven web applications. Seeking "
            "entry-level Python Developer, AI/ML Engineer, or Software Engineer roles.",
        ),
        (
            "TECHNICAL SKILLS",
            "Languages: Python, SQL, JavaScript, HTML, CSS\n"
            "Frameworks & Libraries: FastAPI, Flask, Pandas, NumPy, Scikit-Learn, PyTorch, React\n"
            "Databases & Tools: PostgreSQL, Git, Docker, Linux, pytest, REST API, Jupyter\n"
            "Core Concepts: Object-Oriented Programming, Data Structures, Algorithms, Machine Learning, NLP, RAG",
        ),
        (
            "EXPERIENCE",
            "Software Engineering Intern | FinEdge Tech Labs (May 2025 - Jul 2025)\n"
            "- Built FastAPI microservices for automated invoice data extraction and validation using Python and PostgreSQL.\n"
            "- Added pytest unit and integration tests covering 18 REST API endpoints and containerized services with Docker.\n"
            "- Reduced manual data cleaning effort for the analytics team using Pandas preprocessing scripts.",
        ),
        (
            "PROJECTS",
            "1. Smart Document Q&A Assistant (Python, Sentence-Transformers, ChromaDB, FastAPI)\n"
            "- Implemented semantic chunking and vector retrieval over technical PDFs using all-MiniLM-L6-v2 embeddings.\n"
            "- Exposed a REST API backend with Pydantic request validation and source citation tracking.\n\n"
            "2. Customer Churn Prediction & Analytics Dashboard (Python, Scikit-Learn, Pandas, SQL)\n"
            "- Cleaned 50,000+ telecom customer records, performed EDA, and trained Random Forest and Logistic Regression models.\n"
            "- Built interactive evaluation plots and SQL summary queries to surface key churn drivers.",
        ),
        (
            "EDUCATION",
            "B.Tech in Computer Science and Engineering | Visvesvaraya Technological University (2022 - 2026)\n"
            "CGPA: 8.7 / 10.0 | Relevant Coursework: Data Structures, Algorithms, DBMS, Operating Systems, Machine Learning",
        ),
        (
            "CERTIFICATIONS",
            "- Machine Learning Specialization - DeepLearning.AI / Coursera (2025)\n"
            "- CS50's Introduction to Programming with Python - HarvardX (2024)",
        ),
    ]

    for heading, body in sections:
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(20, 60, 120)
        pdf.cell(0, 7, heading, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_draw_color(190, 200, 215)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
        pdf.ln(2)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(25, 25, 30)
        pdf.multi_cell(0, 5.2, body)
        pdf.ln(3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output_path))


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "sample_resume.pdf"
    create_sample_resume(out)
    print(f"Generated {out}")
