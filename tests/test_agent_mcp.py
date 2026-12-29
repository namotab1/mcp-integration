"""The agent working through a real MCP server process over stdio."""
import json
from pathlib import Path

from matching_agent import Command, build_agent
from mcp_files import McpFiles

ROOT = Path(__file__).resolve().parents[1]


def resume(name, skills):
    return f"Name: {name}\nYears of experience: 5\nSkills: {skills}\n"


def llm(system, user):
    if system.startswith("TASK: extract"):
        return json.dumps({"must_have": ["React"], "nice_to_have": ["Redux"], "min_years": 3})
    message = user.rsplit("Message: ", 1)[1]
    return json.dumps({"action": message})


def test_new_resume_is_found_ranked_and_saved_through_mcp(tmp_path, monkeypatch):
    monkeypatch.setenv("FS_ASSISTANT_ROOT", str(tmp_path))
    folder = tmp_path / "resumes"
    folder.mkdir()
    (folder / "C1.txt").write_text(resume("John Shah", "React"), encoding="utf-8")
    with McpFiles() as files:
        agent, config = build_agent(llm, files=files), {"configurable": {"thread_id": "m"}}
        say = lambda text: agent.invoke(Command(resume=text), config)
        agent.invoke({"jd": "React developer"}, config)
        assert say("check_new")["reply"].startswith("No new")

        (folder / "C2.txt").write_text(resume("Jane Rao", "React, Redux"), encoding="utf-8")
        (folder / "bad.txt").write_text("not a resume", encoding="utf-8")
        state = say("check_new")
        assert state["shortlist"] == ["C2", "C1"]
        assert "added: resumes/C2.txt" in state["reply"] and "Skipped resumes/bad.txt" in state["reply"]

        say("save")
    assert "Jane Rao" in (tmp_path / "reports" / "match_report.md").read_text(encoding="utf-8")


def test_agent_code_does_not_import_the_file_tools():
    for name in ("matching_agent.py", "resume_search.py", "cli.py", "mcp_files.py"):
        assert "fs_tools" not in (ROOT / name).read_text(encoding="utf-8"), name
