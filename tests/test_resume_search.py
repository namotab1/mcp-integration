import pytest

import filesystem_mcp_server as server
import fs_tools
from mcp_files import McpFiles
from resume_search import Candidate, ResumeIndex, load_candidates, rank, score
from scripts.generate_resumes import generate

REQ = {"must_have": ["React", "TypeScript"], "nice_to_have": ["Redux"], "min_years": 4}


def person(cid, skills, years):
    return Candidate(cid, cid, years, tuple(skills), f"Skills: {', '.join(skills)}")


def test_score_breakdown_and_gaps():
    result = score(person("A", ["React", "Redux"], 2), REQ, relevance=0.5)
    assert result["breakdown"] == {"must_have": 30, "experience": 10, "nice_to_have": 10, "relevance": 5}
    assert result["score"] == 55
    assert result["gaps"] == ["TypeScript", "2 more year(s) of experience"]


def test_extra_experience_is_capped():
    assert score(person("A", ["React"], 10), REQ, 0)["breakdown"]["experience"] == 20


def test_changing_requirements_changes_ranking():
    index = ResumeIndex([person("A", ["React", "TypeScript"], 4), person("B", ["Python", "Django"], 4),
                         person("C", ["Java"], 4)])
    assert rank(index, REQ)[0]["id"] == "A"
    assert rank(index, {"must_have": ["Django"]})[0]["id"] == "B"


def test_semantic_search_is_fused_when_embed_is_given():
    people = [person("A", ["Java"], 1), person("B", ["Go"], 1), person("C", ["Rust"], 1)]
    fake = lambda texts: [[1.0, 0.0] if ("Go" in t or "cloud" in t) else [0.0, 1.0] for t in texts]
    scores = ResumeIndex(people, embed=fake).search("cloud")
    assert scores["B"] == 1.0 and scores["A"] == 0.0


def test_loads_100_generated_resumes_and_returns_top_10(tmp_path):
    fs_tools.set_root(tmp_path)
    try:
        generate(tmp_path / "resumes")
        with McpFiles(server.mcp) as files:
            candidates = load_candidates(files)
        top = rank(ResumeIndex(candidates), REQ)
        assert len(candidates) == 100 and len(top) == 10
        order = [(len(r["gaps"]), -r["score"]) for r in top]
        assert order == sorted(order)
    finally:
        fs_tools.set_root(None)


def test_empty_index_is_rejected():
    with pytest.raises(ValueError):
        ResumeIndex([])


def test_blank_query_is_never_sent_to_the_embedder():
    def embed(texts):
        assert all(t.strip() for t in texts), "empty text sent to the embedding API"
        return [[1.0] for _ in texts]
    index = ResumeIndex([person("A", ["Go"], 1)], embed=embed)
    assert index.search("  ") == {"A": 0.0}


def test_meeting_every_requirement_beats_a_higher_score():
    req = {"must_have": ["React"], "nice_to_have": ["Redux"], "min_years": 3}
    index = ResumeIndex([person("A", ["React", "Redux"], 2), person("B", ["React"], 3)])
    top = rank(index, req)
    assert [r["id"] for r in top] == ["B", "A"] and top[0]["score"] < top[1]["score"]
