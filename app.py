import os
import sqlite3
import uuid
import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import create_react_agent

load_dotenv()

NOTES_FILE = "my_notes.txt"
DB_FILE = "chat_memory.db"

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

# Helper: List all saved conversation thread_ids from SQLite (like ChatGPT/Gemini sidebar)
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

# Provider-independent agent builder
@st.cache_resource
def get_agent(provider: str, model_name: str, api_key: str):
    if api_key:
        if provider == "google_genai":
            os.environ["GOOGLE_API_KEY"] = api_key
        elif provider == "openai":
            os.environ["OPENAI_API_KEY"] = api_key
        elif provider == "anthropic":
            os.environ["ANTHROPIC_API_KEY"] = api_key

    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    memory = SqliteSaver(conn)

    # Unified model loader: swap any brain without changing agent/tool/memory code
    llm = init_chat_model(model=model_name, model_provider=provider, temperature=0)

    return create_react_agent(
        llm,
        tools=[save_note, read_notes],
        checkpointer=memory,
        prompt="You are a helpful AI assistant with persistent memory. Use your tools to save or read notes when asked.",
    )

st.set_page_config(page_title="Universal AI Agent", layout="wide")

# Initialize active chat thread
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "anjali-session-1"

# --- LEFT SIDEBAR (ChatGPT / Gemini Style) ---
with st.sidebar:
    st.title("Universal AI Agent")

    # 1. "+ New chat" button
    if st.button("＋ New chat", use_container_width=True):
        new_id = f"chat-{str(uuid.uuid4())[:6]}"
        st.session_state.thread_id = new_id
        st.session_state.messages = []
        st.rerun()

    st.divider()

    # 2. Provider-Independent Model Switcher (Bring Your Own Key or Local Ollama)
    st.subheader("AI Brain (Provider)")
    provider_label = st.selectbox(
        "Choose Provider",
        ["Google Gemini (Cloud)", "Local Ollama (Offline)", "OpenAI (Cloud)", "Anthropic Claude (Cloud)"],
    )

    provider_map = {
        "Google Gemini (Cloud)": ("google_genai", ["gemini-3.5-flash-lite", "gemini-3.8-flash"], "GOOGLE_API_KEY"),
        "Local Ollama (Offline)": ("ollama", ["llama3.2", "qwen3:8b", "gemma4"], ""),
        "OpenAI (Cloud)": ("openai", ["gpt-4o-mini", "gpt-4o"], "OPENAI_API_KEY"),
        "Anthropic Claude (Cloud)": ("anthropic", ["claude-sonnet-4-5", "claude-haiku-4-5"], "ANTHROPIC_API_KEY"),
    }

    provider, models, env_var = provider_map[provider_label]
    model_name = st.selectbox("Model", models)

    api_key = ""
    if env_var:
        default_key = os.getenv(env_var, "")
        api_key = st.text_input(f"{env_var}", value=default_key, type="password")

    st.divider()

    # 3. Saved Chat History List (like Gemini/ChatGPT left sidebar)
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
    agent = get_agent(provider, model_name, api_key)
except Exception as e:
    st.error(f"Could not initialize `{provider}` ({model_name}). Check that the provider package is installed and your API key or Ollama service is running.\n\nDetails: {e}")
    st.stop()

config = {"configurable": {"thread_id": st.session_state.thread_id}}

# Load messages from SQLite whenever switching threads or refreshing browser
if "messages" not in st.session_state or st.session_state.get("loaded_thread") != st.session_state.thread_id:
    st.session_state.loaded_thread = st.session_state.thread_id
    saved_state = agent.get_state(config)
    loaded_msgs = []
    if saved_state and "messages" in saved_state.values:
        for m in saved_state.values["messages"]:
            if m.type == "human":
                loaded_msgs.append({"role": "user", "content": m.content})
            elif m.type == "ai" and m.content:
                loaded_msgs.append({"role": "assistant", "content": m.content})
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
            reply = result["messages"][-1].content
            st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()