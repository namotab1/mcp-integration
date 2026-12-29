"""Six recruiter conversations run through the whole graph, with a scripted LLM (no API key)."""
import json

import filesystem_mcp_server as server
import fs_tools
from matching_agent import Command, build_agent
from mcp_files import McpFiles
from resume_search import ResumeIndex
from tests.test_agent import INDEX

REQ = {"must_have": ["React", "TypeScript"], "nice_to_have": [], "min_years": 3}


def run(steps, index=INDEX, files=None):
    """steps: (message, intent the model returns). Returns each reply and the final state."""
    intents = dict(steps)

    def llm(system, user):
        if system.startswith("TASK: extract"):
            return json.dumps(REQ)
        if system.startswith("TASK: intent"):
            return json.dumps(intents[user.rsplit("Message: ", 1)[1]])
        if system.startswith("TASK: questions"):
            return json.dumps({"questions": ["Q one", "Q two"]})
        return json.dumps({"C1": "note one"})

    agent, config = build_agent(llm, index, files=files), {"configurable": {"thread_id": "s"}}
    state = agent.invoke({"jd": "React developer"}, config)
    replies = []
    for message, _ in steps:
        state = agent.invoke(Command(resume=message), config)
        replies.append(state["reply"])
    return replies, state


def test_flow_1_find_then_compare():
    replies, _ = run([("compare top 2", {"action": "compare", "names": [], "top": 2})])
    assert "John Shah (C1) | Jane Rao (C2)" in replies[0] and "Sara" not in replies[0]


def test_flow_2_why_then_interview_questions():
    replies, _ = run([("why", {"action": "why", "names": ["John", "Jane"]}),
                      ("ask", {"action": "questions", "names": ["Jane Rao"]})])
    assert "Fewer unmet requirements" in replies[0]
    assert replies[1] == "1. Q one\n2. Q two"


def test_flow_3_refine_twice_keeps_earlier_changes():
    _, state = run([("django", {"action": "refine", "add_must": ["Django"]}),
                    ("no ts", {"action": "refine", "remove": ["typescript"], "min_years": 1})])
    assert state["requirements"] == {"must_have": ["React", "Django"], "nice_to_have": [], "min_years": 1}


def test_flow_4_screen_then_done():
    replies, state = run([("screen", {"action": "screen"}), ("bye", {"action": "done"})])
    assert "Round 3" in replies[0] and "add a project that shows TypeScript" in replies[0]
    assert "__interrupt__" not in state


def test_flow_5_unclear_message_keeps_the_conversation_open():
    replies, state = run([("weather?", {"action": "unknown"})])
    assert replies[0].startswith("I can ") and "__interrupt__" in state


def test_flow_6_file_tools_read_search_and_save(tmp_path):
    fs_tools.set_root(tmp_path)
    try:
        (tmp_path / "resumes").mkdir()
        for c in INDEX.candidates:
            (tmp_path / "resumes" / f"{c.id}.txt").write_text(c.text, encoding="utf-8")
        with McpFiles(server.mcp) as files:
            replies, _ = run([("read", {"action": "read", "names": ["C1"]}),
                              ("find", {"action": "find", "names": ["C1"], "keyword": "typescript"}),
                              ("screen", {"action": "screen"}), ("save", {"action": "save"})],
                             ResumeIndex(INDEX.candidates), files)
        assert replies[0].startswith("Name: John Shah") and "TypeScript" in replies[1]
        saved = (tmp_path / "reports" / "match_report.md").read_text(encoding="utf-8")
        assert "John Shah" in saved and "Round 3" in saved and "Strengths:" in saved
    finally:
        fs_tools.set_root(None)
