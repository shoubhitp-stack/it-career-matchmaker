"""Vector indexing and semantic retrieval over the curated IT career knowledge base."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

try:
    import chromadb
    from chromadb.config import Settings

    HAS_CHROMADB = True
except Exception:
    HAS_CHROMADB = False


DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def load_career_knowledge_base(kb_path: str | Path) -> List[Dict[str, Any]]:
    """Load the curated IT career JSON knowledge base from disk."""
    path = Path(kb_path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        raise ValueError(f"Career knowledge base at {path} must be a non-empty JSON list.")
    return data


def _format_role_profile_text(role: Dict[str, Any]) -> str:
    """Create a rich semantic text representation of an IT role for embedding & RAG."""
    responsibilities = "\n".join(f"- {item}" for item in role.get("responsibilities", []))
    core_skills = ", ".join(role.get("core_skills", []))
    preferred_skills = ", ".join(role.get("preferred_skills", []))
    return (
        f"Role Title: {role['role_title']}\n"
        f"Experience Level: {role.get('experience_level', 'N/A')}\n"
        f"Summary: {role.get('summary', '')}\n"
        f"Core Skills: {core_skills}\n"
        f"Preferred Skills: {preferred_skills}\n"
        f"Key Responsibilities:\n{responsibilities}"
    )


def _format_learning_stage_text(
    role_title: str, stage_key: str, resources: List[Dict[str, Any]]
) -> str:
    """Format a staged learning resource block as a retrievable RAG chunk."""
    stage_label = stage_key.replace("_", " ").title()
    lines = [f"Role Title: {role_title}", f"Learning Stage: {stage_label}"]
    for res in resources:
        lines.append(
            f"- {res.get('title', '')} ({res.get('provider', '')}): "
            f"{res.get('focus', '')} | URL: {res.get('url', '')}"
        )
    return "\n".join(lines)


class CareerVectorStore:
    """Manages Sentence-BERT embeddings and ChromaDB vector retrieval for IT career roles."""

    def __init__(
        self,
        kb_path: str | Path,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        use_chromadb: bool = True,
    ) -> None:
        self.kb_path = Path(kb_path)
        self.model_name = model_name
        self.roles: List[Dict[str, Any]] = load_career_knowledge_base(self.kb_path)
        self.roles_by_title: Dict[str, Dict[str, Any]] = {
            r["role_title"]: r for r in self.roles
        }
        try:
            self.encoder = SentenceTransformer(self.model_name, local_files_only=True)
        except Exception:
            self.encoder = SentenceTransformer(self.model_name)

        self._documents: List[Dict[str, Any]] = []
        self._role_embeddings: Dict[str, np.ndarray] = {}
        self._fallback_matrix: Optional[np.ndarray] = None
        self.backend = "chromadb" if (use_chromadb and HAS_CHROMADB) else "numpy"
        self._collection = None

        self._build_index()

    def _build_index(self) -> None:
        """Build role profile and learning-stage chunks and index them in ChromaDB."""
        docs: List[Dict[str, Any]] = []
        for idx, role in enumerate(self.roles):
            title = role["role_title"]
            profile_text = _format_role_profile_text(role)
            docs.append(
                {
                    "id": f"role_{idx}_profile",
                    "text": profile_text,
                    "metadata": {
                        "role_title": title,
                        "chunk_type": "role_profile",
                        "experience_level": role.get("experience_level", ""),
                    },
                }
            )

            learning_resources = role.get("learning_resources", {})
            for stage_key, res_list in learning_resources.items():
                if not res_list:
                    continue
                docs.append(
                    {
                        "id": f"role_{idx}_learn_{stage_key}",
                        "text": _format_learning_stage_text(title, stage_key, res_list),
                        "metadata": {
                            "role_title": title,
                            "chunk_type": f"learning_{stage_key}",
                            "experience_level": role.get("experience_level", ""),
                        },
                    }
                )

        self._documents = docs
        texts = [d["text"] for d in docs]
        embeddings = self.encoder.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True
        )

        # Store normalized role profile embeddings for transparent cosine similarity scoring
        for doc, emb in zip(docs, embeddings):
            if doc["metadata"]["chunk_type"] == "role_profile":
                self._role_embeddings[doc["metadata"]["role_title"]] = emb

        if self.backend == "chromadb":
            try:
                client = chromadb.EphemeralClient(
                    settings=Settings(anonymized_telemetry=False)
                )
                collection_name = "it_career_knowledge_base"
                # Recreate collection cleanly on init
                existing = [c.name for c in client.list_collections()]
                if collection_name in existing:
                    client.delete_collection(collection_name)

                self._collection = client.create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
                self._collection.add(
                    ids=[d["id"] for d in docs],
                    documents=texts,
                    embeddings=[emb.tolist() for emb in embeddings],
                    metadatas=[d["metadata"] for d in docs],
                )
                return
            except Exception:
                self.backend = "numpy"
                self._collection = None

        self._fallback_matrix = embeddings

    def embed_text(self, text: str) -> np.ndarray:
        """Return an L2-normalized embedding vector for arbitrary input text."""
        vec = self.encoder.encode(
            [text], normalize_embeddings=True, convert_to_numpy=True
        )[0]
        return vec

    def get_role_embeddings(self) -> Dict[str, np.ndarray]:
        """Return normalized profile embeddings keyed by role_title."""
        return self._role_embeddings

    def get_all_known_skills(self) -> List[str]:
        """Return deduplicated list of all core and preferred skills in the knowledge base."""
        skills = set()
        for role in self.roles:
            skills.update(role.get("core_skills", []))
            skills.update(role.get("preferred_skills", []))
        return sorted(skills, key=str.lower)

    def retrieve_passages(
        self,
        query: str,
        top_k: int = 5,
        role_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k semantically relevant knowledge base chunks with role citations."""
        query_emb = self.embed_text(query)

        if self.backend == "chromadb" and self._collection is not None:
            where_clause = {"role_title": role_filter} if role_filter else None
            count = self._collection.count()
            n_results = min(top_k, count) if count > 0 else 1
            res = self._collection.query(
                query_embeddings=[query_emb.tolist()],
                n_results=n_results,
                where=where_clause,
                include=["documents", "metadatas", "distances"],
            )
            passages: List[Dict[str, Any]] = []
            docs = res.get("documents", [[]])[0]
            metas = res.get("metadatas", [[]])[0]
            dists = res.get("distances", [[]])[0]
            for doc, meta, dist in zip(docs, metas, dists):
                similarity = max(0.0, min(1.0, 1.0 - float(dist)))
                passages.append(
                    {
                        "text": doc,
                        "role_title": meta.get("role_title", "Unknown Role"),
                        "chunk_type": meta.get("chunk_type", "general"),
                        "similarity": round(similarity, 4),
                        "metadata": meta,
                    }
                )
            return passages

        # NumPy cosine similarity fallback
        assert self._fallback_matrix is not None
        sims = self._fallback_matrix @ query_emb
        candidates = []
        for doc, sim in zip(self._documents, sims):
            if role_filter and doc["metadata"].get("role_title") != role_filter:
                continue
            candidates.append(
                {
                    "text": doc["text"],
                    "role_title": doc["metadata"].get("role_title", "Unknown Role"),
                    "chunk_type": doc["metadata"].get("chunk_type", "general"),
                    "similarity": round(max(0.0, min(1.0, float(sim))), 4),
                    "metadata": doc["metadata"],
                }
            )
        candidates.sort(key=lambda x: x["similarity"], reverse=True)
        return candidates[:top_k]
