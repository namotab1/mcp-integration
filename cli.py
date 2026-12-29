"""Chat with the matching agent: python cli.py"""
from gemini import Gemini
from matching_agent import Command, build_agent
from mcp_files import McpDb, McpFiles


def chat(files, db):
    gemini = Gemini()
    print("Loading and indexing resumes...")
    agent = build_agent(gemini.llm, embed=gemini.embed, files=files, db=db)
    config = {"configurable": {"thread_id": "cli"}}
    prompt = "Paste a one-line job description (or a file in workspace/):\n> "
    payload = {"jd": input(prompt).strip()}
    while True:
        try:
            state = agent.invoke(payload, config)
        except ValueError as exc:
            if not isinstance(payload, dict):
                raise
            print(exc)
            payload = {"jd": input(prompt).strip()}
            continue
        except Exception as exc:
            raise SystemExit(f"Error: {type(exc).__name__}: {exc}")
        if "__interrupt__" not in state:
            break
        print("\n" + state["__interrupt__"][0].value)
        message = input("\n> ").strip()
        while not message:
            message = input("> ").strip()
        payload = Command(resume=message)
    print("Goodbye.")


def main():
    with McpFiles() as files, McpDb() as db:  # starts both MCP servers as child processes
        chat(files, db)


if __name__ == "__main__":
    main()
