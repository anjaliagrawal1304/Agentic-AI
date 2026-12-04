import os
import sqlite3
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import create_react_agent

# 1. Load GOOGLE_API_KEY from .env
load_dotenv()

NOTES_FILE = "my_notes.txt"

@tool
def save_note(note: str) -> str:
    """Save a personal note or reminder to a local text file."""
    with open(NOTES_FILE, "a", encoding="utf-8") as f:
        f.write(f"- {note}\n")
    return f"Saved: {note}"

@tool
def read_notes() -> str:
    """Read all saved personal notes from the local text file."""
    if not os.path.exists(NOTES_FILE):
        return "No notes saved yet."
    with open(NOTES_FILE, "r", encoding="utf-8") as f:
        return f.read()

# 2. Persistent memory stored in a tiny SQLite database on your Mac
conn = sqlite3.connect("chat_memory.db", check_same_thread=False)
memory = SqliteSaver(conn)

# 3. Free-tier Gemini model (0 GB model storage on your Mac)
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

agent = create_react_agent(
    llm,
    tools=[save_note, read_notes],
    checkpointer=memory,
    prompt="You are a helpful personal assistant with persistent memory.",
)

# 4. Thread ID links this conversation to its saved SQLite history
config = {"configurable": {"thread_id": "anjali-session-1"}}

print("Agent Ready (Free Gemini API + Persistent Memory)! Type 'exit' to quit.")
while True:
    user_input = input("\nYou: ")
    if user_input.lower() in ["exit", "quit"]:
        break

    result = agent.invoke(
        {"messages": [("user", user_input)]},
        config=config,
    )
    print("Agent:", result["messages"][-1].content)