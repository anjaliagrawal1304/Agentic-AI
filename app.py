import os
import sqlite3
import uuid
import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import create_react_agent

# 1. Load API keys silently from local .env OR Streamlit Cloud Secrets
load_dotenv()
for secret_key in ("GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
    if not os.getenv(secret_key):
        try:
            if secret_key in st.secrets:
                os.environ[secret_key] = st.secrets[secret_key]
        except Exception:
            pass

NOTES_FILE = "my_notes.txt"
DB_FILE = "chat_memory.db"

def extract_text(content) -> str:
    """Cleanly extract readable text whether content is a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts).strip()
    return str(content)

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

def get_saved_threads() -> list[str]:
    if not os.path.exists(DB_FILE):
        return ["anjali-session-1"]
    conn = sqlite3.connect(DB_FILE)
    try:
        rows = conn.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()
        threads = [r[0] for r in rows]
        return threads if threads else ["anjali-session-1"]
    except sqlite3.OperationalError:
        return ["anjali-session-1"]
    finally:
        conn.close()

@st.cache_resource
def get_agent(provider: str, model_name: str):
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    memory = SqliteSaver(conn)
    llm = init_chat_model(model=model_name, model_provider=provider, temperature=0)

    return create_react_agent(
        llm,
        tools=[save_note, read_notes],
        checkpointer=memory,
        prompt="You are a helpful AI assistant with persistent memory. Use your tools to save or read notes when asked.",
    )

st.set_page_config(page_title="Universal AI Agent", layout="wide")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = "anjali-session-1"

# --- CLEAN SIDEBAR (No API Key Field Shown) ---
with st.sidebar:
    st.title("Universal AI Agent")

    if st.button("＋ New chat", use_container_width=True):
        new_id = f"chat-{str(uuid.uuid4())[:6]}"
        st.session_state.thread_id = new_id
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("Model")
    provider_label = st.selectbox(
        "Provider",
        ["Google Gemini", "Local Ollama", "OpenAI", "Anthropic Claude"],
    )

    provider_map = {
        "Google Gemini": ("google_genai", ["gemini-3.5-flash-lite", "gemini-3.8-flash"]),
        "Local Ollama": ("ollama", ["llama3.2", "qwen3:8b", "gemma4"]),
        "OpenAI": ("openai", ["gpt-4o-mini", "gpt-4o"]),
        "Anthropic Claude": ("anthropic", ["claude-sonnet-4-5", "claude-haiku-4-5"]),
    }

    provider, models = provider_map[provider_label]
    model_name = st.selectbox("Version", models)

    st.divider()
    st.subheader("Chats")
    saved_threads = get_saved_threads()
    if st.session_state.thread_id not in saved_threads:
        saved_threads.insert(0, st.session_state.thread_id)

    for tid in saved_threads:
        is_active = tid == st.session_state.thread_id
        label = f"💬 {tid}" if is_active else tid
        if st.button(label, key=f"btn_{tid}", use_container_width=True):
            st.session_state.thread_id = tid
            st.session_state.pop("messages", None)
            st.rerun()

# --- MAIN CHAT AREA ---
st.header(f"Chat: `{st.session_state.thread_id}`")

try:
    agent = get_agent(provider, model_name)
except Exception as e:
    st.error(f"Could not start `{provider}` ({model_name}). Make sure its API key is set in `.env` or Streamlit Secrets.\n\nDetails: {e}")
    st.stop()

config = {"configurable": {"thread_id": st.session_state.thread_id}}

if "messages" not in st.session_state or st.session_state.get("loaded_thread") != st.session_state.thread_id:
    st.session_state.loaded_thread = st.session_state.thread_id
    saved_state = agent.get_state(config)
    loaded_msgs = []
    if saved_state and "messages" in saved_state.values:
        for m in saved_state.values["messages"]:
            clean_text = extract_text(m.content)
            if m.type == "human" and clean_text:
                loaded_msgs.append({"role": "user", "content": clean_text})
            elif m.type == "ai" and clean_text:
                loaded_msgs.append({"role": "assistant", "content": clean_text})
    st.session_state.messages = loaded_msgs

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Message your AI agent..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner(f"Thinking with {model_name}..."):
            result = agent.invoke({"messages": [("user", prompt)]}, config=config)
            reply = extract_text(result["messages"][-1].content)
            st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()