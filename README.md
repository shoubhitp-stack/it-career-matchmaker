# RAG-Based IT Career Matchmaker & Resume Analyzer

An end-to-end Python & Streamlit web application that analyzes candidate PDF resumes in memory, ranks matching IT career paths using a transparent hybrid scoring engine (explicit skill coverage + Sentence-BERT semantic similarity), identifies skill gaps, and delivers grounded explanations, ethical resume feedback, personalized learning roadmaps, and interactive Career Q&A powered by **ChromaDB** and the **Google Gemini API (`google-genai`)**.

---

## Architecture

```
PDF Resume (In-Memory Bytes)
   │
   ▼
src/resume_parser.py  ──► PyMuPDF (fitz) + pdfplumber fallback + Section & Skill Extraction
   │
   ├─────────────────────────────────────────────┐
   ▼                                             ▼
src/vector_store.py                       src/matcher.py
(all-MiniLM-L6-v2 + ChromaDB)      Hybrid Ranker & Skill-Gap Analyzer
   │                               (Skill Coverage + Cosine Similarity)
   └──────────────────┬──────────────────────────┘
                      ▼
               src/rag_engine.py
   (Google Gemini API strictly grounded in retrieved KB passages + resume)
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
       app.py            src/report_generator.py
  (4-Tab Dashboard)       (PDF & Markdown Export)
```

## Project Structure

```
it-career-matchmaker/
├── app.py                              # Main Streamlit UI & 4-tab dashboard
├── data/
│   └── career_knowledge_base.json      # Curated dataset of 10 IT career roles
├── sample_data/
│   ├── generate_sample_resume.py       # Reproducible dummy resume PDF script
│   └── sample_resume.pdf               # Sample resume for end-to-end testing
├── src/
│   ├── __init__.py
│   ├── resume_parser.py                # In-memory PDF text, section & skill parser
│   ├── vector_store.py                 # Sentence-Transformers + ChromaDB retrieval
│   ├── matcher.py                      # Transparent hybrid role matcher & skill-gap analyzer
│   ├── rag_engine.py                   # Grounded Gemini RAG generation & Career Q&A
│   └── report_generator.py             # Exportable PDF (fpdf2) & Markdown reports
├── .env.example                        # Environment template for GEMINI_API_KEY
├── requirements.txt
└── README.md
```

## Setup & Installation

1. **Create and activate a virtual environment**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   Copy `.env.example` to `.env` and add your Google Gemini API key:
   ```powershell
   Copy-Item .env.example .env
   ```
   *(Optional: You can also paste your `GEMINI_API_KEY` directly in the Streamlit sidebar at runtime, or test offline deterministic summaries without an API key.)*

4. **Run the application**
   ```powershell
   streamlit run app.py
   ```

## Key Features & Design Principles

- **Privacy-First Resume Processing:** Uploaded PDF resumes are parsed strictly in memory (`bytes` / `BytesIO`) and are never saved to disk.
- **Scanned PDF Detection:** Image-only or scanned PDFs with no selectable text trigger a clear warning noting that OCR is a planned future enhancement.
- **Transparent Hybrid Scoring:** Combines weighted Explicit Skill Coverage (70% Core Skills, 30% Preferred Skills) with `all-MiniLM-L6-v2` semantic cosine similarity, displaying exact score factors.
- **Grounded & Ethical RAG:** Prompts enforce strict grounding in `career_knowledge_base.json` passages and extracted resume content, prohibiting fabrication of experience or credentials and citing source roles (`[Role Title]`).
- **Responsible Use Disclaimer:** Match scores and feedback are indicative decision-support tools, not hiring probabilities or a replacement for human career counselling.
