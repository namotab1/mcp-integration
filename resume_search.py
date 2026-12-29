"""RAG search over resumes, plus the deterministic scoring the agent ranks with.

Retrieval is BM25 keyword search. If an ``embed`` function is given, semantic search is
added and the two rankings are merged with reciprocal rank fusion. Scores used for
ranking are calculated here in code, never by the LLM.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable

from rank_bm25 import BM25Okapi

Embed = Callable[[list[str]], list[list[float]]]


@dataclass(frozen=True)
class Candidate:
    id: str
    name: str
    years: int
    skills: tuple[str, ...]
    text: str


def _field(text: str, label: str) -> str:
    match = re.search(rf"^{label}:[ \t]*(.+)$", text, re.MULTILINE | re.IGNORECASE)
    if not match:
        raise ValueError(f"Resume is missing the '{label}:' line")
    return match.group(1).strip()


def load_candidates(files, skipped: list[str] | None = None) -> list[Candidate]:
    """Read every resume through the MCP client. A bad file is skipped and reported."""
    entries = files.list_files("resumes")
    candidates = []
    for entry, result in zip(entries, files.read_many([e["path"] for e in entries])):
        try:
            if not result["success"]:
                raise ValueError(result["error"])
            text = result["content"]
            candidates.append(Candidate(
                id=entry["name"].rsplit(".", 1)[0],
                name=_field(text, "Name"),
                years=int(_field(text, "Years of experience")),
                skills=tuple(s.strip() for s in _field(text, "Skills").split(",") if s.strip()),
                text=text,
            ))
        except ValueError as exc:
            if skipped is not None:
                skipped.append(f"{entry['path']}: {exc}")
    return candidates


def _tokens(text: str) -> list[str]:
    return [t.rstrip(".") for t in re.findall(r"[a-z0-9+#.]+", text.lower())]


def _cosine(a: list[float], b: list[float]) -> float:
    norm = math.hypot(*a) * math.hypot(*b)
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


class ResumeIndex:
    def __init__(self, candidates: list[Candidate], embed: Embed | None = None, rrf_k: int = 60):
        if not candidates:
            raise ValueError("No resumes to index. Run scripts/generate_resumes.py first.")
        self.candidates, self.embed, self.rrf_k = candidates, embed, rrf_k
        self.bm25 = BM25Okapi([_tokens(c.text) for c in candidates])
        self.vectors = embed([c.text for c in candidates]) if embed else None

    def search(self, query: str) -> dict[str, float]:
        """Relevance of every candidate to the query, scaled so the best is 1.0."""
        rankings = [list(self.bm25.get_scores(_tokens(query)))]
        if self.embed and query.strip():  # Gemini rejects empty text
            q = self.embed([query])[0]
            rankings.append([_cosine(q, v) for v in self.vectors])
        fused = {c.id: 0.0 for c in self.candidates}
        for scores in rankings:
            order = sorted(range(len(scores)), key=lambda i: -scores[i])
            for rank, i in enumerate(order, start=1):
                if scores[i] > 0:
                    fused[self.candidates[i].id] += 1 / (self.rrf_k + rank)
        best = max(fused.values()) or 1.0
        return {cid: value / best for cid, value in fused.items()}


def score(candidate: Candidate, requirements: dict, relevance: float) -> dict:
    """60 points must-have skills, 20 experience, 10 nice-to-have, 10 search relevance."""
    have = {s.lower() for s in candidate.skills}
    must = requirements.get("must_have", [])
    nice = requirements.get("nice_to_have", [])
    min_years = requirements.get("min_years", 0)

    matched = [s for s in must if s.lower() in have]
    nice_matched = [s for s in nice if s.lower() in have]
    breakdown = {
        "must_have": 60 * (len(matched) / len(must) if must else 1),
        "experience": 20 * (min(candidate.years / min_years, 1) if min_years else 1),
        "nice_to_have": 10 * (len(nice_matched) / len(nice) if nice else 0),
        "relevance": 10 * relevance,
    }
    return {
        "id": candidate.id,
        "name": candidate.name,
        "years": candidate.years,
        "score": round(sum(breakdown.values()), 2),
        "breakdown": {k: round(v, 2) for k, v in breakdown.items()},
        "strengths": matched + nice_matched,
        "gaps": [s for s in must if s.lower() not in have]
                + ([f"{min_years - candidate.years} more year(s) of experience"]
                   if candidate.years < min_years else []),
    }


def rank(index: ResumeIndex, requirements: dict, top_n: int = 10) -> list[dict]:
    query = " ".join(requirements.get("must_have", []) + requirements.get("nice_to_have", []))
    relevance = index.search(query)
    results = [score(c, requirements, relevance[c.id]) for c in index.candidates]
    return sorted(results, key=lambda r: (len(r["gaps"]), -r["score"], r["id"]))[:top_n]
