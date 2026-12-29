import json

from matching_agent import Command, build_agent
from mcp_files import McpDb, McpFiles
from tests.test_agent import INDEX


def llm(system, user):
    if system.startswith("TASK: extract"):
        return json.dumps({"must_have": ["React"], "nice_to_have": [], "min_years": 0})
    if system.startswith("TASK: analyse"):
        return "{}"
    message = user.rsplit("Message: ", 1)[1]
    return json.dumps({"action": message, "names": ["C1"]})


def row(cid, decision="HIRE"):
    return {"candidate_id": cid, "name": cid, "score": 1.0, "decision": decision}


def test_saving_twice_adds_nothing_and_a_bad_row_saves_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("SCREENING_DB", str(tmp_path / "s.db"))
    with McpDb() as db:
        assert db.save_screening({}, [row("A")])["added"] == 1
        assert db.save_screening({}, [row("A")])["added"] == 0
        try:
            db.save_screening({}, [row("B"), row("C", "MAYBE")])
            raise AssertionError("an invalid decision was accepted")
        except ValueError as exc:
            assert "nothing was saved" in str(exc)
        assert db.history("B") == [] and len(db.history("A")) == 1


def test_agent_uses_both_mcp_servers(tmp_path, monkeypatch):
    monkeypatch.setenv("SCREENING_DB", str(tmp_path / "s.db"))
    monkeypatch.setenv("FS_ASSISTANT_ROOT", str(tmp_path))
    (tmp_path / "resumes").mkdir()
    with McpFiles() as files, McpDb() as db:
        agent, config = build_agent(llm, INDEX, files=files, db=db), {"configurable": {"thread_id": "d"}}
        agent.invoke({"jd": "React developer"}, config)
        say = lambda text: agent.invoke(Command(resume=text), config)["reply"]
        assert "Stored in the database" in say("screen")
        assert "John Shah: HIRE" in say("history")
        assert "Saved to" in say("save")
        latest = json.loads(db.resource("screenings://latest"))
    assert [r["candidate_id"] for r in latest] == ["C1", "C2", "C3"]
