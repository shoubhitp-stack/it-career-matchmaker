"""Hybrid role matching engine and skill-gap analyzer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

from src.resume_parser import ParsedResume
from src.vector_store import CareerVectorStore


@dataclass
class RoleMatchResult:
    """Transparent hybrid match and skill-gap evaluation for one IT career role."""

    role_title: str
    summary: str
    experience_level: str
    hybrid_score: float
    skill_coverage_score: float
    semantic_similarity_score: float
    raw_cosine_similarity: float
    core_coverage_pct: float
    preferred_coverage_pct: float
    matched_core_skills: List[str] = field(default_factory=list)
    missing_core_skills: List[str] = field(default_factory=list)
    matched_preferred_skills: List[str] = field(default_factory=list)
    missing_preferred_skills: List[str] = field(default_factory=list)
    score_factors: List[str] = field(default_factory=list)
    role_data: Dict[str, Any] = field(default_factory=dict)


def _partition_skills(
    required_skills: List[str], resume_skill_set_lower: set[str]
) -> tuple[List[str], List[str]]:
    """Split role skills into matched and missing lists using case-insensitive lookup."""
    matched: List[str] = []
    missing: List[str] = []
    for skill in required_skills:
        if skill.lower() in resume_skill_set_lower:
            matched.append(skill)
        else:
            missing.append(skill)
    return matched, missing


def match_resume_to_roles(
    resume: ParsedResume,
    vector_store: CareerVectorStore,
    skill_weight: float = 0.60,
    semantic_weight: float = 0.40,
) -> List[RoleMatchResult]:
    """Rank all IT roles in the knowledge base using transparent hybrid scoring."""
    total_w = skill_weight + semantic_weight
    if total_w <= 0:
        skill_w, sem_w = 0.60, 0.40
    else:
        skill_w = skill_weight / total_w
        sem_w = semantic_weight / total_w

    resume_skill_set = {s.lower() for s in resume.extracted_skills}
    resume_embedding = vector_store.embed_text(resume.raw_text)
    role_embeddings = vector_store.get_role_embeddings()

    results: List[RoleMatchResult] = []
    for role in vector_store.roles:
        title = role["role_title"]
        core_skills = role.get("core_skills", [])
        preferred_skills = role.get("preferred_skills", [])

        matched_core, missing_core = _partition_skills(core_skills, resume_skill_set)
        matched_pref, missing_pref = _partition_skills(preferred_skills, resume_skill_set)

        core_ratio = (len(matched_core) / len(core_skills)) if core_skills else 0.0
        pref_ratio = (len(matched_pref) / len(preferred_skills)) if preferred_skills else 0.0

        if core_skills and preferred_skills:
            skill_coverage = (0.70 * core_ratio + 0.30 * pref_ratio) * 100.0
        elif core_skills:
            skill_coverage = core_ratio * 100.0
        else:
            skill_coverage = pref_ratio * 100.0

        role_emb = role_embeddings[title]
        raw_cos = float(np.dot(resume_embedding, role_emb))
        clamped_cos = max(0.0, min(1.0, raw_cos))
        semantic_score = clamped_cos * 100.0

        hybrid_score = (skill_w * skill_coverage) + (sem_w * semantic_score)

        core_pct = core_ratio * 100.0
        pref_pct = pref_ratio * 100.0

        factors = [
            f"Core skills matched: {len(matched_core)}/{len(core_skills)} ({core_pct:.1f}%)",
            f"Preferred skills matched: {len(matched_pref)}/{len(preferred_skills)} ({pref_pct:.1f}%)",
            f"Explicit Skill Coverage = 0.70 x Core ({core_pct:.1f}%) + 0.30 x Preferred ({pref_pct:.1f}%) = {skill_coverage:.1f}%",
            f"Semantic Cosine Similarity (all-MiniLM-L6-v2) = {clamped_cos:.3f} ({semantic_score:.1f}%)",
            f"Hybrid Score = {skill_w:.0%} Skill Coverage + {sem_w:.0%} Semantic Similarity = {hybrid_score:.1f}%",
        ]

        results.append(
            RoleMatchResult(
                role_title=title,
                summary=role.get("summary", ""),
                experience_level=role.get("experience_level", ""),
                hybrid_score=round(hybrid_score, 1),
                skill_coverage_score=round(skill_coverage, 1),
                semantic_similarity_score=round(semantic_score, 1),
                raw_cosine_similarity=round(clamped_cos, 4),
                core_coverage_pct=round(core_pct, 1),
                preferred_coverage_pct=round(pref_pct, 1),
                matched_core_skills=matched_core,
                missing_core_skills=missing_core,
                matched_preferred_skills=matched_pref,
                missing_preferred_skills=missing_pref,
                score_factors=factors,
                role_data=role,
            )
        )

    results.sort(key=lambda r: (r.hybrid_score, r.skill_coverage_score), reverse=True)
    return results
