"""Main Streamlit dashboard for the RAG-Based IT Career Matchmaker & Resume Analyzer."""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.matcher import RoleMatchResult, match_resume_to_roles
from src.rag_engine import CareerRAGEngine
from src.report_generator import (
    DISCLAIMER_TEXT,
    generate_markdown_report,
    generate_pdf_report,
)
from src.resume_parser import ParsedResume, parse_resume_pdf
from src.vector_store import CareerVectorStore

load_dotenv()

APP_DIR = Path(__file__).resolve().parent
KB_PATH = APP_DIR / "data" / "career_knowledge_base.json"
SAMPLE_RESUME_PATH = APP_DIR / "sample_data" / "sample_resume.pdf"

CHAT_SUGGESTIONS: Dict[str, str] = {
    ":blue[:material/code:] Skills for Python Developer": "What core and preferred skills are required for a Python Developer?",
    ":green[:material/psychology:] AI/ML Engineer roadmap": "What projects and certifications help me become an AI/ML Engineer?",
    ":orange[:material/security:] Cybersecurity vs Cloud/DevOps": "Compare Cybersecurity Analyst and Cloud/DevOps Engineer responsibilities and skills.",
}

st.set_page_config(
    page_title="IT career matchmaker & resume analyzer",
    page_icon=":material/work:",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading Sentence-BERT embeddings & career knowledge base...")
def get_vector_store() -> CareerVectorStore:
    """Initialize and cache the career knowledge base vector store."""
    return CareerVectorStore(KB_PATH)


@st.cache_data(show_spinner=False)
def parse_resume_cached(pdf_bytes: bytes, vocab: tuple[str, ...]) -> ParsedResume:
    """Parse PDF bytes in memory without retaining files on disk."""
    return parse_resume_pdf(pdf_bytes, extra_skill_vocab=list(vocab))


def _init_session_state() -> None:
    st.session_state.setdefault("sample_pdf_bytes", None)
    st.session_state.setdefault("sample_pdf_name", None)
    st.session_state.setdefault("rag_cache", {})
    st.session_state.setdefault("chat_messages", [])
    st.session_state.setdefault("selected_role", None)


def _select_role_callback(role_title: str) -> None:
    st.session_state["selected_role"] = role_title


def _load_sample_resume_callback() -> None:
    if SAMPLE_RESUME_PATH.exists():
        st.session_state["sample_pdf_bytes"] = SAMPLE_RESUME_PATH.read_bytes()
        st.session_state["sample_pdf_name"] = SAMPLE_RESUME_PATH.name


def _clear_sample_resume_callback() -> None:
    st.session_state["sample_pdf_bytes"] = None
    st.session_state["sample_pdf_name"] = None


def _clear_chat_callback() -> None:
    st.session_state["chat_messages"] = []


def _get_or_generate_rag(
    cache_key: tuple[str, str, str, bool],
    generator_fn,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    rag_cache: Dict[Any, Dict[str, Any]] = st.session_state["rag_cache"]
    if force_refresh or cache_key not in rag_cache:
        rag_cache[cache_key] = generator_fn()
    return rag_cache[cache_key]


def _render_citations_expander(passages: List[Dict[str, Any]], key_prefix: str) -> None:
    if not passages:
        return
    with st.expander(
        f"Retrieved knowledge base sources ({len(passages)})",
        icon=":material/library_books:",
    ):
        for idx, p in enumerate(passages, start=1):
            st.markdown(
                f"**Source {idx}: [{p['role_title']}]** · `{p['chunk_type']}` · "
                f"Similarity: `{p['similarity']:.2f}`"
            )
            st.caption(p["text"])
            if idx < len(passages):
                st.divider()


_init_session_state()
vector_store = get_vector_store()
known_skills_vocab = tuple(vector_store.get_all_known_skills())

# --- Sidebar Controls ---
with st.sidebar:
    st.subheader("Resume & scoring settings", icon=":material/tune:")
    uploaded_file = st.file_uploader(
        "Upload resume (PDF)",
        type=["pdf"],
        key="resume_uploader",
        help="Processed strictly in memory. Uploaded resumes are never saved to disk.",
    )

    if SAMPLE_RESUME_PATH.exists():
        col_s1, col_s2 = st.columns([3, 1], vertical_alignment="center")
        with col_s1:
            st.button(
                "Load sample resume",
                icon=":material/description:",
                width="stretch",
                key="load_sample_btn",
                on_click=_load_sample_resume_callback,
            )
        with col_s2:
            st.button(
                "",
                icon=":material/close:",
                help="Clear sample resume",
                key="clear_sample_btn",
                on_click=_clear_sample_resume_callback,
                disabled=st.session_state["sample_pdf_bytes"] is None,
            )

    st.caption(":material/lock: Privacy: resumes are parsed in memory and never retained on disk.")

    st.divider()
    skill_weight = st.slider(
        "Explicit skill coverage weight",
        min_value=0.0,
        max_value=1.0,
        value=0.60,
        step=0.05,
        key="skill_weight_slider",
        help="Balances explicit skill match against Sentence-BERT semantic similarity.",
    )
    semantic_weight = round(1.0 - skill_weight, 2)
    st.caption(
        f"Hybrid blend: **{skill_weight:.0%}** Skill coverage + **{semantic_weight:.0%}** Semantic similarity"
    )

    st.divider()
    api_key_override = st.text_input(
        "Gemini API key (optional)",
        type="password",
        key="gemini_api_key_input",
        placeholder="Uses GEMINI_API_KEY secret/env if blank",
        help="Used only for the current session; never saved to disk.",
    )
    secret_api_key: Optional[str] = None
    secret_model: Optional[str] = None
    try:
        if "GEMINI_API_KEY" in st.secrets:
            secret_api_key = str(st.secrets["GEMINI_API_KEY"])
        if "GEMINI_MODEL" in st.secrets:
            secret_model = str(st.secrets["GEMINI_MODEL"])
    except Exception:
        pass

    rag_engine = CareerRAGEngine(
        api_key=(api_key_override or secret_api_key or None),
        model_name=secret_model,
    )
    if rag_engine.is_configured:
        st.caption(f":green[:material/check_circle:] Gemini RAG active (`{rag_engine.model_name}`)")
    else:
        st.caption(
            ":orange[:material/offline_bolt:] No `GEMINI_API_KEY` set — running grounded offline mode"
        )
    st.caption(f"Vector backend: `{vector_store.backend}` · Roles indexed: `{len(vector_store.roles)}`")

# Resolve active resume bytes (uploaded file takes precedence over sample button)
active_pdf_bytes: Optional[bytes] = None
active_pdf_name: Optional[str] = None
if uploaded_file is not None:
    active_pdf_bytes = uploaded_file.getvalue()
    active_pdf_name = uploaded_file.name
elif st.session_state["sample_pdf_bytes"] is not None:
    active_pdf_bytes = st.session_state["sample_pdf_bytes"]
    active_pdf_name = st.session_state["sample_pdf_name"]

parsed_resume: Optional[ParsedResume] = None
ranked_matches: List[RoleMatchResult] = []
resume_hash = "no_resume"

if active_pdf_bytes is not None:
    resume_hash = hashlib.sha256(active_pdf_bytes).hexdigest()[:16]
    parsed_resume = parse_resume_cached(active_pdf_bytes, known_skills_vocab)
    if not parsed_resume.is_scanned_warning and parsed_resume.raw_text:
        ranked_matches = match_resume_to_roles(
            parsed_resume,
            vector_store,
            skill_weight=skill_weight,
            semantic_weight=semantic_weight,
        )

# Sync selected role in sidebar once matches are computed
role_options = (
    [m.role_title for m in ranked_matches]
    if ranked_matches
    else [r["role_title"] for r in vector_store.roles]
)
if st.session_state["selected_role"] not in role_options:
    st.session_state["selected_role"] = role_options[0]

with st.sidebar:
    st.divider()
    selected_role_title = st.selectbox(
        "Target role for deep dive",
        options=role_options,
        key="selected_role",
    )

selected_match: Optional[RoleMatchResult] = next(
    (m for m in ranked_matches if m.role_title == selected_role_title),
    None,
)

# Download Report controls in sidebar when a valid resume is analyzed
if parsed_resume is not None and not parsed_resume.is_scanned_warning and selected_match is not None:
    cached_expl = st.session_state["rag_cache"].get(
        (resume_hash, selected_match.role_title, "explanation", rag_engine.is_configured),
        {},
    ).get("text")
    cached_feedback = st.session_state["rag_cache"].get(
        (resume_hash, selected_match.role_title, "feedback", rag_engine.is_configured),
        {},
    ).get("text")
    cached_roadmap = st.session_state["rag_cache"].get(
        (resume_hash, selected_match.role_title, "roadmap", rag_engine.is_configured),
        {},
    ).get("text")

    md_report = generate_markdown_report(
        resume=parsed_resume,
        ranked_matches=ranked_matches,
        selected_match=selected_match,
        match_explanation=cached_expl,
        resume_feedback=cached_feedback,
        learning_roadmap=cached_roadmap,
    )
    pdf_report = generate_pdf_report(
        resume=parsed_resume,
        ranked_matches=ranked_matches,
        selected_match=selected_match,
        match_explanation=cached_expl,
        resume_feedback=cached_feedback,
        learning_roadmap=cached_roadmap,
    )

    with st.sidebar:
        st.divider()
        st.subheader("Export report", icon=":material/download:")
        st.download_button(
            "Download PDF report",
            data=pdf_report,
            file_name=f"career_analysis_{selected_match.role_title.lower().replace('/', '_').replace(' ', '_')}.pdf",
            mime="application/pdf",
            icon=":material/picture_as_pdf:",
            width="stretch",
            key="download_pdf_btn",
        )
        st.download_button(
            "Download Markdown report",
            data=md_report.encode("utf-8"),
            file_name=f"career_analysis_{selected_match.role_title.lower().replace('/', '_').replace(' ', '_')}.md",
            mime="text/markdown",
            icon=":material/markdown:",
            width="stretch",
            key="download_md_btn",
        )

# --- Main Header & Responsible Use Disclaimer ---
st.title("IT career matchmaker & resume analyzer", icon=":material/work_history:", anchor=False)
st.caption(
    "Semantic career matching, transparent skill-gap diagnostics, and grounded Gemini RAG guidance."
)

st.info(
    DISCLAIMER_TEXT,
    title="Responsible use disclaimer",
    icon=":material/policy:",
)

# Handle scanned / warning PDF state clearly
if parsed_resume is not None and parsed_resume.is_scanned_warning:
    st.warning(
        parsed_resume.warning_message
        or "Could not extract selectable text from the uploaded PDF.",
        title="No selectable text detected (OCR future enhancement)",
        icon=":material/document_scanner:",
    )

# Parsed Resume Summary Banner
if parsed_resume is not None and not parsed_resume.is_scanned_warning:
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**Active resume:** `{active_pdf_name}`")
            st.caption(
                f"{parsed_resume.page_count} page(s) · Extracted via {parsed_resume.extraction_method} · "
                f"{len(parsed_resume.extracted_skills)} technical skills detected · "
                f"{len(parsed_resume.sections)} structured sections"
            )
        exp_sections = st.expander(
            "Inspect extracted resume sections & detected skills",
            icon=":material/fact_check:",
            on_change="rerun",
            key="resume_inspect_expander",
        )
        if exp_sections.open:
            with exp_sections:
                st.markdown("**Detected technical skills:**")
                if parsed_resume.extracted_skills:
                    st.markdown(
                        " ".join(f"`{s}`" for s in parsed_resume.extracted_skills)
                    )
                else:
                    st.caption("No canonical IT skills matched automatically.")

                target_sections = [
                    "Technical Skills",
                    "Education",
                    "Projects",
                    "Certifications",
                    "Experience",
                ]
                sec_cols = st.columns(2)
                for i, sec_name in enumerate(target_sections):
                    with sec_cols[i % 2]:
                        st.markdown(f"**{sec_name}**")
                        if sec_name in parsed_resume.sections:
                            st.text(parsed_resume.sections[sec_name])
                        else:
                            st.caption("Section heading not explicitly detected.")

# --- 4-Tab Dashboard ---
tab1, tab2, tab3, tab4 = st.tabs(
    [
        ":material/leaderboard: Overview & ranked roles",
        ":material/checklist: Skill-gap & resume feedback",
        ":material/route: Personalized learning roadmap",
        ":material/chat: RAG career assistant",
    ],
    key="dashboard_tabs",
    on_change="rerun",
)

# ==============================================================================
# TAB 1: Overview & Ranked Roles
# ==============================================================================
with tab1:
    if tab1.open:
        if not ranked_matches:
            with st.container(border=True):
                st.subheader("Get started", anchor=False)
                st.markdown(
                    "Upload a text-based PDF resume in the left sidebar (or click **Load sample resume**) "
                    "to compute hybrid career match scores, skill gaps, resume improvement feedback, and a "
                    "staged learning roadmap. You can also explore the **RAG career assistant** tab right away."
                )
            kb_overview = pd.DataFrame(
                [
                    {
                        "Role title": r["role_title"],
                        "Experience level": r["experience_level"],
                        "Core skills": ", ".join(r["core_skills"][:6]),
                        "Summary": r["summary"],
                    }
                    for r in vector_store.roles
                ]
            )
            st.subheader("Indexed IT career knowledge base", anchor=False)
            st.dataframe(
                kb_overview,
                hide_index=True,
                width="stretch",
                alt="Curated IT career roles indexed in the knowledge base",
            )
        else:
            top_match = ranked_matches[0]
            with st.container(horizontal=True):
                st.metric(
                    "Top matched role",
                    top_match.role_title,
                    border=True,
                    help="Highest-ranked role by transparent hybrid score.",
                )
                st.metric(
                    "Best hybrid score",
                    f"{top_match.hybrid_score:.1f}%",
                    border=True,
                    help="Weighted blend of explicit skill coverage and semantic similarity.",
                )
                st.metric(
                    "Explicit skill coverage",
                    f"{top_match.skill_coverage_score:.1f}%",
                    border=True,
                    help="70% Core skill match + 30% Preferred skill match.",
                )
                st.metric(
                    "Semantic similarity",
                    f"{top_match.semantic_similarity_score:.1f}%",
                    border=True,
                    help=f"all-MiniLM-L6-v2 cosine similarity: {top_match.raw_cosine_similarity:.3f}",
                )

            chart_df = pd.DataFrame(
                [
                    {
                        "Role": m.role_title,
                        "Hybrid score": m.hybrid_score,
                        "Skill coverage": m.skill_coverage_score,
                        "Semantic similarity": m.semantic_similarity_score,
                    }
                    for m in ranked_matches
                ]
            )
            with st.container(border=True):
                st.subheader("Role ranking comparison", anchor=False)
                st.caption(
                    "Transparent comparison of explicit skill coverage, Sentence-BERT semantic similarity, and hybrid score (%)."
                )
                st.echarts_chart(
                    {
                        "legend": {"top": 0},
                        "tooltip": {"trigger": "axis"},
                        "grid": {"left": "3%", "right": "4%", "bottom": "3%", "containLabel": True},
                        "dataset": {"source": chart_df},
                        "xAxis": {"type": "value", "min": 0, "max": 100, "name": "%"},
                        "yAxis": {"type": "category", "inverse": True},
                        "series": [
                            {
                                "type": "bar",
                                "name": "Hybrid score",
                                "encode": {"x": "Hybrid score", "y": "Role"},
                            },
                            {
                                "type": "bar",
                                "name": "Skill coverage",
                                "encode": {"x": "Skill coverage", "y": "Role"},
                            },
                            {
                                "type": "bar",
                                "name": "Semantic similarity",
                                "encode": {"x": "Semantic similarity", "y": "Role"},
                            },
                        ],
                    },
                    height=60 + 36 * len(ranked_matches),
                    alt=f"Ranked IT role scores comparison, highest match is {top_match.role_title} at {top_match.hybrid_score:.1f}%",
                )

            st.subheader("Ranked career match cards", anchor=False)
            for rank, m in enumerate(ranked_matches, start=1):
                with st.container(border=True):
                    with st.container(horizontal=True, vertical_alignment="center"):
                        with st.container(gap=None):
                            badge = " :blue-badge[Selected]" if m.role_title == selected_role_title else ""
                            st.markdown(f"**#{rank} · {m.role_title}**{badge}")
                            st.caption(f"{m.experience_level} — {m.summary}")
                        st.button(
                            "Select for deep dive",
                            key=f"select_role_btn_{m.role_title}",
                            type="secondary" if m.role_title != selected_role_title else "primary",
                            on_click=_select_role_callback,
                            args=(m.role_title,),
                        )

                    st.progress(
                        min(100, max(0, int(round(m.hybrid_score)))),
                        text=(
                            f"Hybrid score: {m.hybrid_score:.1f}%  |  "
                            f"Skill coverage: {m.skill_coverage_score:.1f}%  |  "
                            f"Semantic similarity: {m.semantic_similarity_score:.1f}% (cosine {m.raw_cosine_similarity:.3f})"
                        ),
                    )
                    with st.expander("Transparent score factors", key=f"factors_{m.role_title}"):
                        for factor in m.score_factors:
                            st.markdown(f"- {factor}")

# ==============================================================================
# TAB 2: Skill-Gap Analysis & Resume Feedback
# ==============================================================================
with tab2:
    if tab2.open:
        if selected_match is None:
            st.info(
                "Upload a PDF resume (or load the sample resume) to inspect skill gaps and personalized resume feedback.",
                icon=":material/upload_file:",
            )
        else:
            st.subheader(f"Skill-gap analysis: {selected_match.role_title}", anchor=False)
            st.caption(selected_match.summary)

            gap_col1, gap_col2 = st.columns(2, border=True)
            with gap_col1:
                st.markdown("#### :green[:material/check_circle:] Matched / existing skills")
                st.markdown(
                    f"**Core skills matched ({len(selected_match.matched_core_skills)}/{len(selected_match.matched_core_skills) + len(selected_match.missing_core_skills)}):**"
                )
                if selected_match.matched_core_skills:
                    st.markdown(" ".join(f":green-badge[{s}]" for s in selected_match.matched_core_skills))
                else:
                    st.caption("None of the core skills were detected in the resume.")

                st.markdown(
                    f"**Preferred skills matched ({len(selected_match.matched_preferred_skills)}/{len(selected_match.matched_preferred_skills) + len(selected_match.missing_preferred_skills)}):**"
                )
                if selected_match.matched_preferred_skills:
                    st.markdown(" ".join(f":blue-badge[{s}]" for s in selected_match.matched_preferred_skills))
                else:
                    st.caption("None of the preferred skills were detected yet.")

            with gap_col2:
                st.markdown("#### :orange[:material/trending_up:] Missing skills / skills to improve")
                st.markdown(f"**Missing core skills — high priority ({len(selected_match.missing_core_skills)}):**")
                if selected_match.missing_core_skills:
                    st.markdown(" ".join(f":red-badge[{s}]" for s in selected_match.missing_core_skills))
                else:
                    st.success("All core skills for this role were detected in your resume!")

                st.markdown(f"**Missing preferred skills — growth areas ({len(selected_match.missing_preferred_skills)}):**")
                if selected_match.missing_preferred_skills:
                    st.markdown(" ".join(f":orange-badge[{s}]" for s in selected_match.missing_preferred_skills))
                else:
                    st.caption("All preferred skills detected.")

            st.divider()
            with st.container(horizontal=True, vertical_alignment="center"):
                st.subheader("Grounded match explanation & resume feedback", anchor=False)
                regen_tab2 = st.button(
                    "Regenerate AI insights",
                    icon=":material/refresh:",
                    key="regen_tab2_btn",
                )

            expl_key = (resume_hash, selected_match.role_title, "explanation", rag_engine.is_configured)
            fb_key = (resume_hash, selected_match.role_title, "feedback", rag_engine.is_configured)

            with st.spinner("Retrieving role context and generating grounded explanation..."):
                expl_result = _get_or_generate_rag(
                    expl_key,
                    lambda: rag_engine.generate_match_explanation(
                        parsed_resume, selected_match, vector_store
                    ),
                    force_refresh=regen_tab2,
                )
                fb_result = _get_or_generate_rag(
                    fb_key,
                    lambda: rag_engine.generate_resume_feedback(
                        parsed_resume, selected_match, vector_store
                    ),
                    force_refresh=regen_tab2,
                )

            col_e, col_f = st.columns(2, border=True)
            with col_e:
                st.markdown("#### :material/analytics: Why this role matches")
                st.markdown(expl_result["text"])
                _render_citations_expander(expl_result.get("passages", []), "expl")

            with col_f:
                st.markdown("#### :material/edit_document: Resume improvement suggestions")
                st.markdown(fb_result["text"])
                _render_citations_expander(fb_result.get("passages", []), "fb")

# ==============================================================================
# TAB 3: Personalized Learning Roadmap
# ==============================================================================
with tab3:
    if tab3.open:
        if selected_match is None:
            st.info(
                "Upload a PDF resume (or load the sample resume) to generate a personalized learning roadmap.",
                icon=":material/route:",
            )
        else:
            with st.container(horizontal=True, vertical_alignment="center"):
                st.subheader(f"Personalized learning roadmap: {selected_match.role_title}", anchor=False)
                regen_tab3 = st.button(
                    "Regenerate roadmap",
                    icon=":material/refresh:",
                    key="regen_tab3_btn",
                )

            roadmap_key = (resume_hash, selected_match.role_title, "roadmap", rag_engine.is_configured)
            with st.spinner("Building staged learning roadmap from retrieved resources..."):
                roadmap_result = _get_or_generate_rag(
                    roadmap_key,
                    lambda: rag_engine.generate_learning_roadmap(
                        parsed_resume, selected_match, vector_store
                    ),
                    force_refresh=regen_tab3,
                )

            with st.container(border=True):
                st.markdown(roadmap_result["text"])
                _render_citations_expander(roadmap_result.get("passages", []), "roadmap")

            st.subheader("Curated knowledge base learning resources", anchor=False)
            resources = selected_match.role_data.get("learning_resources", {})
            stage_specs = [
                ("fundamentals", "Phase 1: Fundamentals", ":material/foundation:"),
                ("intermediate", "Phase 2: Intermediate & tools", ":material/build:"),
                ("projects_and_certifications", "Phase 3: Projects & certifications", ":material/workspace_premium:"),
            ]
            res_cols = st.columns(3, border=True)
            for col, (stage_key, stage_label, icon) in zip(res_cols, stage_specs):
                with col:
                    st.markdown(f"#### {icon} {stage_label}")
                    items = resources.get(stage_key, [])
                    if not items:
                        st.caption("No resources listed for this stage.")
                    for item in items:
                        st.markdown(f"**{item['title']}**")
                        st.caption(f"{item['provider']} — {item['focus']}")
                        if item.get("url"):
                            st.link_button("Open resource", item["url"], icon=":material/open_in_new:")

# ==============================================================================
# TAB 4: RAG Career Assistant
# ==============================================================================
with tab4:
    if tab4.open:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("RAG career assistant", anchor=False)
            st.button(
                "Clear chat",
                icon=":material/delete_sweep:",
                type="tertiary",
                on_click=_clear_chat_callback,
                key="clear_chat_btn",
            )
        st.caption(
            "Ask questions about IT roles, skills, responsibilities, or learning paths. "
            "Answers are strictly grounded in retrieved passages from `career_knowledge_base.json` with role citations."
        )

        role_filter_choice = st.selectbox(
            "Filter retrieval by role (optional)",
            options=["All IT roles"] + [r["role_title"] for r in vector_store.roles],
            key="chat_role_filter",
        )
        role_filter = None if role_filter_choice == "All IT roles" else role_filter_choice

        for msg in st.session_state["chat_messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("passages"):
                    _render_citations_expander(msg["passages"], f"chat_{msg['id']}")

        prompt = st.chat_input(
            "Ask about IT roles, required skills, projects, or your resume match...",
            key="career_chat_input",
        )

        if not st.session_state["chat_messages"]:
            suggestions_slot = st.empty()
            picked = suggestions_slot.pills(
                "Suggested career questions",
                list(CHAT_SUGGESTIONS.keys()),
                label_visibility="collapsed",
                key="chat_suggestion_pills",
            )
            if picked:
                prompt = CHAT_SUGGESTIONS[picked]
            if prompt:
                suggestions_slot.empty()

        if prompt:
            user_msg = {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
            st.session_state["chat_messages"].append(user_msg)
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Searching career knowledge base and generating cited answer..."):
                    qa_result = rag_engine.answer_career_question(
                        question=prompt,
                        vector_store=vector_store,
                        resume=parsed_resume,
                        role_filter=role_filter,
                    )
                st.markdown(qa_result["answer"])
                _render_citations_expander(qa_result.get("passages", []), "chat_live")

            st.session_state["chat_messages"].append(
                {
                    "id": uuid.uuid4().hex,
                    "role": "assistant",
                    "content": qa_result["answer"],
                    "passages": qa_result.get("passages", []),
                }
            )
