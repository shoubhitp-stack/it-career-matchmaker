"""Gemini-powered RAG engine grounded in the IT career knowledge base and resume text."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types

from src.matcher import RoleMatchResult
from src.resume_parser import ParsedResume
from src.vector_store import CareerVectorStore

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


class CareerRAGEngine:
    """Generates grounded match explanations, resume feedback, roadmaps, and Q&A."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> None:
        self.api_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        self.model_name = (
            model_name or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        ).strip()
        self._client = genai.Client(api_key=self.api_key) if self.api_key else None

    @property
    def is_configured(self) -> bool:
        """Return True when a Gemini API key is configured."""
        return self._client is not None and bool(self.api_key)

    def _call_gemini(self, system_instruction: str, user_prompt: str) -> str:
        """Invoke the Gemini API with strict grounding system instructions."""
        if not self._client:
            raise RuntimeError("GEMINI_API_KEY is not configured.")

        response = self._client.models.generate_content(
            model=self.model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.3,
            ),
        )
        return (response.text or "").strip()

    @staticmethod
    def _format_retrieved_context(passages: List[Dict[str, Any]]) -> str:
        """Format retrieved vector store passages with explicit role source headers."""
        blocks = []
        for idx, p in enumerate(passages, start=1):
            blocks.append(
                f"[Source {idx} | Role: {p['role_title']} | Section: {p['chunk_type']} | Similarity: {p['similarity']:.2f}]\n"
                f"{p['text']}"
            )
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def _format_resume_snippet(resume: ParsedResume, max_chars: int = 4500) -> str:
        """Prepare parsed resume sections and text for prompt context."""
        sections_summary = []
        for sec_name, content in resume.sections.items():
            sections_summary.append(f"### {sec_name}\n{content}")
        joined = "\n\n".join(sections_summary) if sections_summary else resume.raw_text
        if len(joined) > max_chars:
            joined = joined[:max_chars] + "\n...[truncated]"
        skills_str = ", ".join(resume.extracted_skills) or "None detected"
        return f"Extracted Skills: {skills_str}\n\nResume Content:\n{joined}"

    def generate_match_explanation(
        self,
        resume: ParsedResume,
        match: RoleMatchResult,
        vector_store: CareerVectorStore,
    ) -> Dict[str, Any]:
        """Explain why the candidate fits the role, grounded in resume + retrieved KB passages."""
        query = f"{match.role_title} responsibilities skills fit: {' '.join(match.matched_core_skills[:6])}"
        passages = vector_store.retrieve_passages(
            query=query, top_k=3, role_filter=match.role_title
        )
        kb_context = self._format_retrieved_context(passages)
        resume_context = self._format_resume_snippet(resume)

        if not self.is_configured:
            return {
                "text": self._fallback_match_explanation(match),
                "passages": passages,
                "used_llm": False,
            }

        system_instruction = (
            "You are a transparent IT career advisor. Ground every claim strictly in the "
            "provided Retrieved Knowledge Base Passages and Candidate Resume Content. "
            "Never invent projects, degrees, certifications, job titles, or skills that are not "
            "explicitly in the resume. Cite role requirements using [Role Title]."
        )
        user_prompt = (
            f"Target Role: {match.role_title}\n"
            f"Hybrid Match Score: {match.hybrid_score}% "
            f"(Skill Coverage: {match.skill_coverage_score}%, Semantic Similarity: {match.semantic_similarity_score}%)\n"
            f"Matched Core Skills: {', '.join(match.matched_core_skills) or 'None'}\n"
            f"Missing Core Skills: {', '.join(match.missing_core_skills) or 'None'}\n"
            f"Matched Preferred Skills: {', '.join(match.matched_preferred_skills) or 'None'}\n\n"
            f"=== RETRIEVED KNOWLEDGE BASE PASSAGES ===\n{kb_context}\n\n"
            f"=== CANDIDATE RESUME ===\n{resume_context}\n\n"
            "Write a concise, clear match explanation (3-5 bullet points or 2 short paragraphs) covering:\n"
            "1. Specific alignment between the candidate's actual resume skills/projects/experience and the retrieved role responsibilities.\n"
            "2. Why the hybrid score landed where it did, highlighting key strengths and primary gaps.\n"
            "3. End with a brief realistic readiness summary."
        )
        try:
            text = self._call_gemini(system_instruction, user_prompt)
            return {"text": text, "passages": passages, "used_llm": True}
        except Exception as exc:
            return {
                "text": self._fallback_match_explanation(match, error_note=str(exc)),
                "passages": passages,
                "used_llm": False,
            }

    def generate_resume_feedback(
        self,
        resume: ParsedResume,
        match: RoleMatchResult,
        vector_store: CareerVectorStore,
    ) -> Dict[str, Any]:
        """Provide actionable, honest resume improvement tips without fabricating credentials."""
        passages = vector_store.retrieve_passages(
            query=f"{match.role_title} core skills responsibilities",
            top_k=2,
            role_filter=match.role_title,
        )
        kb_context = self._format_retrieved_context(passages)
        resume_context = self._format_resume_snippet(resume)

        if not self.is_configured:
            return {
                "text": self._fallback_resume_feedback(resume, match),
                "passages": passages,
                "used_llm": False,
            }

        system_instruction = (
            "You are an ethical technical resume reviewer. Analyze the candidate's resume against "
            "the retrieved target role requirements. STRICT RULE: NEVER invent, fabricate, or suggest "
            "adding fake experience, fake projects, fake metrics, or unearned certifications. "
            "Only advise on how to better present existing work, highlight genuine skills, and identify "
            "real skill/project gaps to build before claiming them."
        )
        user_prompt = (
            f"Target Role: {match.role_title}\n"
            f"Matched Core Skills: {', '.join(match.matched_core_skills) or 'None'}\n"
            f"Missing Core Skills: {', '.join(match.missing_core_skills) or 'None'}\n"
            f"Missing Preferred Skills: {', '.join(match.missing_preferred_skills) or 'None'}\n\n"
            f"=== RETRIEVED ROLE REQUIREMENTS ===\n{kb_context}\n\n"
            f"=== CANDIDATE RESUME ===\n{resume_context}\n\n"
            "Provide structured, actionable resume feedback with these exact headings:\n"
            "1. **Clarity & Structure** (based on the detected sections and formatting)\n"
            "2. **Highlighting Existing Relevant Skills** (skills/projects already in the resume that deserve stronger emphasis)\n"
            "3. **Strengthening Project Descriptions & Measurable Outcomes** (how to reframe existing bullets using action-impact-result phrasing without inventing numbers)\n"
            "4. **Priority Gaps to Build Next** (skills/projects to learn and build genuinely before adding to the resume)"
        )
        try:
            text = self._call_gemini(system_instruction, user_prompt)
            return {"text": text, "passages": passages, "used_llm": True}
        except Exception as exc:
            return {
                "text": self._fallback_resume_feedback(
                    resume, match, error_note=str(exc)
                ),
                "passages": passages,
                "used_llm": False,
            }

    def generate_learning_roadmap(
        self,
        resume: ParsedResume,
        match: RoleMatchResult,
        vector_store: CareerVectorStore,
    ) -> Dict[str, Any]:
        """Generate a 3-phase learning roadmap grounded in retrieved KB learning resources."""
        passages = vector_store.retrieve_passages(
            query=f"{match.role_title} learning resources fundamentals intermediate projects certifications",
            top_k=4,
            role_filter=match.role_title,
        )
        kb_context = self._format_retrieved_context(passages)

        if not self.is_configured:
            return {
                "text": self._fallback_learning_roadmap(match),
                "passages": passages,
                "used_llm": False,
            }

        system_instruction = (
            "You are a technical mentor building a personalized study plan. Ground every recommended "
            "topic, project, and URL strictly in the Retrieved Knowledge Base Passages below. "
            "Tailor the pacing to the candidate's already matched skills vs. missing skills."
        )
        user_prompt = (
            f"Target Role: {match.role_title} ({match.experience_level})\n"
            f"Candidate Already Has: {', '.join(match.matched_core_skills + match.matched_preferred_skills) or 'Minimal overlap'}\n"
            f"Missing Core Skills (Priority): {', '.join(match.missing_core_skills) or 'None — focus on depth'}\n"
            f"Missing Preferred Skills: {', '.join(match.missing_preferred_skills) or 'None'}\n\n"
            f"=== RETRIEVED ROLE & LEARNING RESOURCES ===\n{kb_context}\n\n"
            "Create a practical, staged learning roadmap with:\n"
            "- **Phase 1: Foundations & Core Gap Closure** (focusing on missing core skills first)\n"
            "- **Phase 2: Core Tools, Applied Practice & Preferred Skills**\n"
            "- **Phase 3: Portfolio Projects, Certifications & Placement Prep**\n"
            "Reference the exact resource titles and links from the retrieved passages and cite `[Role Title]`."
        )
        try:
            text = self._call_gemini(system_instruction, user_prompt)
            return {"text": text, "passages": passages, "used_llm": True}
        except Exception as exc:
            return {
                "text": self._fallback_learning_roadmap(match, error_note=str(exc)),
                "passages": passages,
                "used_llm": False,
            }

    def answer_career_question(
        self,
        question: str,
        vector_store: CareerVectorStore,
        resume: Optional[ParsedResume] = None,
        role_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Answer a student's career question strictly using retrieved KB passages with citations."""
        passages = vector_store.retrieve_passages(
            query=question, top_k=5, role_filter=role_filter
        )
        kb_context = self._format_retrieved_context(passages)
        resume_note = (
            self._format_resume_snippet(resume, max_chars=2200)
            if resume is not None and not resume.is_scanned_warning
            else "No candidate resume uploaded."
        )

        if not self.is_configured:
            return {
                "answer": self._fallback_qa_answer(question, passages),
                "passages": passages,
                "used_llm": False,
            }

        system_instruction = (
            "You are a grounded IT Career Assistant. Answer questions STRICTLY using the "
            "Retrieved Knowledge Base Passages (and the candidate's resume if provided and relevant). "
            "Always cite the source role inline using square brackets, e.g., `[Python Developer]` or "
            "`[Cloud/DevOps Engineer]`. If the retrieved passages do not contain the answer, clearly "
            "state what is missing from the curated knowledge base instead of guessing."
        )
        user_prompt = (
            f"Student Question: {question}\n\n"
            f"=== RETRIEVED KNOWLEDGE BASE PASSAGES ===\n{kb_context}\n\n"
            f"=== OPTIONAL CANDIDATE RESUME CONTEXT ===\n{resume_note}\n\n"
            "Provide a clear, helpful, well-cited response."
        )
        try:
            answer = self._call_gemini(system_instruction, user_prompt)
            return {"answer": answer, "passages": passages, "used_llm": True}
        except Exception as exc:
            return {
                "answer": self._fallback_qa_answer(question, passages, error_note=str(exc)),
                "passages": passages,
                "used_llm": False,
            }

    @staticmethod
    def _fallback_match_explanation(
        match: RoleMatchResult, error_note: Optional[str] = None
    ) -> str:
        prefix = (
            f"*Note: Running in offline summary mode ({error_note}). Add a valid `GEMINI_API_KEY` for AI-authored narrative explanations.*\n\n"
            if error_note
            else "*Note: `GEMINI_API_KEY` is not set. Showing deterministic grounded match summary.*\n\n"
        )
        matched = ", ".join(match.matched_core_skills) or "none of the core skills yet"
        missing = ", ".join(match.missing_core_skills) or "none (all core skills covered)"
        return (
            f"{prefix}"
            f"- **Role Alignment [{match.role_title}]**: Your resume achieved a **{match.hybrid_score}%** hybrid match "
            f"(**{match.skill_coverage_score}%** explicit skill coverage and **{match.semantic_similarity_score}%** semantic similarity).\n"
            f"- **Matched Core Strengths**: Detected `{matched}` in your resume.\n"
            f"- **Primary Core Gaps**: Focus next on `{missing}` to strengthen alignment with {match.role_title} responsibilities."
        )

    @staticmethod
    def _fallback_resume_feedback(
        resume: ParsedResume,
        match: RoleMatchResult,
        error_note: Optional[str] = None,
    ) -> str:
        prefix = (
            f"*Note: Offline grounded feedback mode ({error_note}).*\n\n"
            if error_note
            else "*Note: `GEMINI_API_KEY` is not set. Showing deterministic grounded resume checklist.*\n\n"
        )
        missing_sections = [
            sec
            for sec in ["Technical Skills", "Projects", "Experience", "Education", "Certifications"]
            if sec not in resume.sections
        ]
        sec_tip = (
            f"Consider adding or clearly labeling standard headings for: {', '.join(missing_sections)}."
            if missing_sections
            else "All major resume sections (Skills, Education, Projects, Certifications, Experience) were detected clearly."
        )
        missing_core = ", ".join(match.missing_core_skills[:5]) or "None"
        return (
            f"{prefix}"
            f"1. **Clarity & Structure**: {sec_tip}\n"
            f"2. **Highlighting Existing Relevant Skills**: Ensure matched skills ({', '.join(match.matched_core_skills) or 'N/A'}) appear prominently in both your Technical Skills section and project bullets.\n"
            f"3. **Strengthening Project Descriptions & Measurable Outcomes**: For each existing project, describe the problem, tools used, and concrete outcomes (e.g., latency, dataset size, test coverage) based strictly on your real work.\n"
            f"4. **Priority Gaps to Build Next**: Build hands-on practice or projects covering missing core skills for [{match.role_title}]: {missing_core}."
        )

    @staticmethod
    def _fallback_learning_roadmap(
        match: RoleMatchResult, error_note: Optional[str] = None
    ) -> str:
        prefix = (
            f"*Note: Offline grounded roadmap mode ({error_note}).*\n\n"
            if error_note
            else "*Note: `GEMINI_API_KEY` is not set. Showing curated staged roadmap from the knowledge base.*\n\n"
        )
        res = match.role_data.get("learning_resources", {})

        def fmt(items: List[Dict[str, Any]]) -> str:
            if not items:
                return "- Refer to role documentation."
            return "\n".join(
                f"- **{i['title']}** ({i['provider']}) — {i['focus']} ([Link]({i['url']}))"
                for i in items
            )

        return (
            f"{prefix}"
            f"### Phase 1: Foundations & Core Gap Closure [{match.role_title}]\n"
            f"Priority missing core skills: {', '.join(match.missing_core_skills) or 'All core skills matched — deepen fundamentals'}.\n"
            f"{fmt(res.get('fundamentals', []))}\n\n"
            f"### Phase 2: Core Skills & Applied Tools\n"
            f"Priority preferred skills: {', '.join(match.missing_preferred_skills) or 'All preferred skills matched'}.\n"
            f"{fmt(res.get('intermediate', []))}\n\n"
            f"### Phase 3: Portfolio Projects, Certifications & Placement Prep\n"
            f"{fmt(res.get('projects_and_certifications', []))}"
        )

    @staticmethod
    def _fallback_qa_answer(
        question: str, passages: List[Dict[str, Any]], error_note: Optional[str] = None
    ) -> str:
        prefix = (
            f"*Note: Offline retrieval mode ({error_note}).*\n\n"
            if error_note
            else "*Note: `GEMINI_API_KEY` is not set. Showing top retrieved knowledge base excerpts for your question:*\n\n"
        )
        if not passages:
            return prefix + "No matching passages were found in the curated career knowledge base."
        lines = [prefix, f"Relevant passages retrieved for *\"{question}\"*:"]
        for p in passages[:3]:
            lines.append(f"**[{p['role_title']}]** (Similarity: {p['similarity']:.2f})\n{p['text']}")
        return "\n\n".join(lines)
