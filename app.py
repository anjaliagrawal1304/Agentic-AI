import base64
import io
import os
import re
import sqlite3
import uuid
import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import create_react_agent
from pypdf import PdfReader

# 1. Load API keys silently from local .env OR Streamlit Cloud Secrets
load_dotenv()
for secret_key in ("GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
    if not os.getenv(secret_key):
        try:
            if secret_key in st.secrets:
                os.environ[secret_key] = st.secrets[secret_key]
        except Exception:
            pass

DB_FILE = "chat_memory.db"
st.set_page_config(page_title="Universal AI Agent", layout="wide")

# --- HIDE STREAMLIT HOST TOOLBAR ---
st.markdown(
    """
    <style>
    [data-testid="stToolbarActions"],
    [data-testid="stAppDeployButton"],
    #MainMenu,
    footer,
    .viewerBadge_container__r5tak,
    .styles_viewerBadge__CvC9N {
        display: none !important;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- 2. LOGIN GATE ---
def get_current_user_email() -> str:
    try:
        if hasattr(st, "user") and st.user.is_logged_in:
            return st.user.email
        elif hasattr(st, "user") and not st.user.is_logged_in:
            st.title("Universal AI Agent")
            st.write("Sign in with your Google account to access your private AI workspace.")
            if st.button("Sign in with Google", type="primary"):
                st.login()
            st.stop()
    except Exception:
        return "local-dev@MacBookPro"
    return "local-dev@MacBookPro"

user_email = get_current_user_email()
safe_user_slug = re.sub(r"[^a-zA-Z0-9]", "_", user_email)
USER_NOTES_FILE = f"notes_{safe_user_slug}.txt"

def extract_text(content) -> str:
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

def extract_images(content) -> list[str]:
    """Pull data-URL images out of saved multimodal HumanMessages so they render on reload."""
    if not isinstance(content, list):
        return []
    images = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "image_url":
            url = block.get("image_url", {}).get("url", "")
            if url:
                images.append(url)
    return images

def extract_pdf_text(raw_bytes: bytes) -> str:
    """Extract readable text from all pages of an uploaded PDF."""
    reader = PdfReader(io.BytesIO(raw_bytes))
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(f"--- Page {idx} ---\n{page_text}")
    return "\n\n".join(pages)[:25000]

@tool
def save_note(note: str) -> str:
    """Save a personal note or reminder to the current user's private notes."""
    with open(USER_NOTES_FILE, "a", encoding="utf-8") as f:
        f.write(f"- {note}\n")
    return f"Saved to your private notes: {note}"

@tool
def read_notes() -> str:
    """Read all saved personal notes for the current user."""
    if not os.path.exists(USER_NOTES_FILE):
        return "You have no saved notes yet."
    with open(USER_NOTES_FILE, "r", encoding="utf-8") as f:
        return f.read()

def get_user_threads(email: str) -> list[str]:
    prefix = f"{email}::"
    default_chat = "general-chat"
    if not os.path.exists(DB_FILE):
        return [default_chat]
    conn = sqlite3.connect(DB_FILE)
    try:
        rows = conn.execute(
            "SELECT DISTINCT thread_id FROM checkpoints WHERE thread_id LIKE ?",
            (f"{prefix}%",),
        ).fetchall()
        chats = [r[0].replace(prefix, "", 1) for r in rows]
        return chats if chats else [default_chat]
    except sqlite3.OperationalError:
        return [default_chat]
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
        prompt="You are a helpful multimodal AI assistant with persistent memory. Analyze images, PDFs, files, and text accurately, and use your tools to save or read notes when asked.",
    )

if "chat_name" not in st.session_state:
    st.session_state.chat_name = "general-chat"

# --- SIDEBAR ---
with st.sidebar:
    st.title("Universal AI Agent")
    st.caption(f"Signed in as **{user_email}**")
    if hasattr(st, "user") and getattr(st.user, "is_logged_in", False):
        if st.button("Log out", use_container_width=True):
            st.logout()

    st.divider()

    if st.button("＋ New chat", use_container_width=True):
        st.session_state.chat_name = f"chat-{str(uuid.uuid4())[:6]}"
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
        "Local Ollama": ("ollama", ["llama3.2-vision", "gemma4", "llama3.2"]),
        "OpenAI": ("openai", ["gpt-4o-mini", "gpt-4o"]),
        "Anthropic Claude": ("anthropic", ["claude-sonnet-4-5", "claude-haiku-4-5"]),
    }

    provider, models = provider_map[provider_label]
    model_name = st.selectbox("Version", models)

    st.divider()
    st.subheader("Your Chats")
    user_chats = get_user_threads(user_email)
    if st.session_state.chat_name not in user_chats:
        user_chats.insert(0, st.session_state.chat_name)

    for cname in user_chats:
        is_active = cname == st.session_state.chat_name
        label = f"💬 {cname}" if is_active else cname
        if st.button(label, key=f"btn_{cname}", use_container_width=True):
            st.session_state.chat_name = cname
            st.session_state.pop("messages", None)
            st.rerun()

# --- MAIN CHAT AREA ---
st.header(f"Chat: `{st.session_state.chat_name}`")

try:
    agent = get_agent(provider, model_name)
except Exception as e:
    st.error(f"Could not start `{provider}` ({model_name}).\n\nDetails: {e}")
    st.stop()

scoped_thread_id = f"{user_email}::{st.session_state.chat_name}"
config = {"configurable": {"thread_id": scoped_thread_id}}

if "messages" not in st.session_state or st.session_state.get("loaded_thread") != scoped_thread_id:
    st.session_state.loaded_thread = scoped_thread_id
    saved_state = agent.get_state(config)
    loaded_msgs = []
    if saved_state and "messages" in saved_state.values:
        for m in saved_state.values["messages"]:
            clean_text = extract_text(m.content)
            imgs = extract_images(m.content) if m.type == "human" else []
            if m.type == "human" and (clean_text or imgs):
                loaded_msgs.append({"role": "user", "content": clean_text, "images": imgs})
            elif m.type == "ai" and clean_text:
                loaded_msgs.append({"role": "assistant", "content": clean_text, "images": []})
    st.session_state.messages = loaded_msgs

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        for img_url in msg.get("images", []):
            st.image(img_url, width=320)
        if msg["content"]:
            st.markdown(msg["content"])

# --- MULTIMODAL CHAT INPUT (+ Paperclip Button for Images, PDFs & Files) ---
submission = st.chat_input(
    "Message your AI agent or attach images, PDFs, or files...",
    accept_file="multiple",
    file_type=["png", "jpg", "jpeg", "webp", "pdf", "txt", "md", "csv", "json", "py", "log"],
)

if submission:
    user_text = submission.text.strip()
    uploaded_files = submission.files or []

    content_blocks = []
    preview_images = []
    display_labels = []

    for f in uploaded_files:
        raw_bytes = f.getvalue()
        mime = f.type or ""

        if mime.startswith("image/"):
            b64_data = base64.b64encode(raw_bytes).decode("utf-8")
            data_url = f"data:{mime};base64,{b64_data}"
            content_blocks.append({"type": "image_url", "image_url": {"url": data_url}})
            preview_images.append(data_url)
        elif mime == "application/pdf" or f.name.lower().endswith(".pdf"):
            pdf_text = extract_pdf_text(raw_bytes)
            if not pdf_text.strip():
                pdf_text = "[No extractable text found in PDF—it may be a scanned image PDF.]"
            content_blocks.append(
                {"type": "text", "text": f"\n[Attached PDF: {f.name}]\n{pdf_text}"}
            )
            display_labels.append(f"📄 `{f.name}`")
        else:
            text_body = raw_bytes.decode("utf-8", errors="replace")[:15000]
            content_blocks.append(
                {"type": "text", "text": f"\n[Attached File: {f.name}]\n```\n{text_body}\n```"}
            )
            display_labels.append(f"📎 `{f.name}`")

    prompt_text = user_text if user_text else "Please analyze the attached file(s)."
    content_blocks.insert(0, {"type": "text", "text": prompt_text})

    ui_text = "\n\n".join(display_labels + ([user_text] if user_text else []))
    st.session_state.messages.append(
        {"role": "user", "content": ui_text, "images": preview_images}
    )

    with st.chat_message("user"):
        for img_url in preview_images:
            st.image(img_url, width=320)
        if ui_text:
            st.markdown(ui_text)

    with st.chat_message("assistant"):
        with st.spinner(f"Analyzing with {model_name}..."):
            result = agent.invoke(
                {"messages": [HumanMessage(content=content_blocks)]},
                config=config,
            )
            reply = extract_text(result["messages"][-1].content)
            st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply, "images": []})
    st.rerun()