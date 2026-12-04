import base64
import io
import os
import re
import sqlite3
import uuid
from functools import lru_cache
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, session
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import create_react_agent
from pypdf import PdfReader

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-key-change-in-prod-2026")
DB_FILE = "chat_memory.db"


def get_user_id() -> str:
    if "user_email" not in session:
        session["user_email"] = "anjaliagrawal1304@gmail.com"
    return session["user_email"]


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
    if not isinstance(content, list):
        return []
    return [
        block.get("image_url", {}).get("url", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "image_url"
    ]


def extract_pdf_text(raw_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(raw_bytes))
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = page.extract_text() or ""
        if txt.strip():
            pages.append(f"--- Page {idx} ---\n{txt}")
    return "\n\n".join(pages)[:25000]


def build_user_tools(user_email: str):
    slug = re.sub(r"[^a-zA-Z0-9]", "_", user_email)
    notes_file = f"notes_{slug}.txt"

    @tool
    def save_note(note: str) -> str:
        """Save a personal note or reminder to the current user's private notes."""
        with open(notes_file, "a", encoding="utf-8") as f:
            f.write(f"- {note}\n")
        return f"Saved to private notes: {note}"

    @tool
    def read_notes() -> str:
        """Read all saved personal notes for the current user."""
        if not os.path.exists(notes_file):
            return "No notes saved yet."
        with open(notes_file, "r", encoding="utf-8") as f:
            return f.read()

    return [save_note, read_notes]


@lru_cache(maxsize=16)
def get_agent(provider: str, model_name: str, user_email: str):
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    memory = SqliteSaver(conn)
    llm = init_chat_model(model=model_name, model_provider=provider, temperature=0)
    tools = build_user_tools(user_email)
    return create_react_agent(
        llm,
        tools=tools,
        checkpointer=memory,
        prompt="You are a helpful multimodal AI assistant with persistent memory. Analyze text, images, PDFs, and code files accurately, and use your tools to save or read notes when asked.",
    )


@app.route("/")
def index():
    return render_template("index.html", user_email=get_user_id())


@app.route("/api/user", methods=["POST"])
def set_user():
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip()
    if not email:
        return jsonify({"error": "Email is required"}), 400
    session["user_email"] = email
    return jsonify({"user_email": email})


@app.route("/api/chats", methods=["GET"])
def list_chats():
    user_email = get_user_id()
    prefix = f"{user_email}::"
    if not os.path.exists(DB_FILE):
        return jsonify({"chats": ["general-chat"]})
    conn = sqlite3.connect(DB_FILE)
    try:
        rows = conn.execute(
            "SELECT DISTINCT thread_id FROM checkpoints WHERE thread_id LIKE ?",
            (f"{prefix}%",),
        ).fetchall()
        chats = [r[0].replace(prefix, "", 1) for r in rows]
        return jsonify({"chats": chats if chats else ["general-chat"]})
    except sqlite3.OperationalError:
        return jsonify({"chats": ["general-chat"]})
    finally:
        conn.close()


@app.route("/api/history/<chat_id>", methods=["GET"])
def get_history(chat_id: str):
    user_email = get_user_id()
    provider = request.args.get("provider", "google_genai")
    model_name = request.args.get("model", "gemini-3.5-flash-lite")

    agent = get_agent(provider, model_name, user_email)
    config = {"configurable": {"thread_id": f"{user_email}::{chat_id}"}}
    saved_state = agent.get_state(config)

    messages = []
    if saved_state and "messages" in saved_state.values:
        for m in saved_state.values["messages"]:
            clean_text = extract_text(m.content)
            imgs = extract_images(m.content) if m.type == "human" else []
            if m.type == "human" and (clean_text or imgs):
                messages.append({"role": "user", "content": clean_text, "images": imgs})
            elif m.type == "ai" and clean_text:
                messages.append({"role": "assistant", "content": clean_text, "images": []})
    return jsonify({"messages": messages})


@app.route("/api/chat", methods=["POST"])
def chat():
    user_email = get_user_id()
    chat_id = request.form.get("chat_id", "general-chat")
    provider = request.form.get("provider", "google_genai")
    model_name = request.form.get("model", "gemini-3.5-flash-lite")
    user_text = (request.form.get("message") or "").strip()
    uploaded_files = request.files.getlist("files")

    if not user_text and not uploaded_files:
        return jsonify({"error": "Empty message"}), 400

    content_blocks = []
    preview_images = []
    file_badges = []

    for f in uploaded_files:
        if not f or not f.filename:
            continue
        raw_bytes = f.read()
        mime = f.mimetype or ""

        if mime.startswith("image/"):
            b64_data = base64.b64encode(raw_bytes).decode("utf-8")
            data_url = f"data:{mime};base64,{b64_data}"
            content_blocks.append({"type": "image_url", "image_url": {"url": data_url}})
            preview_images.append(data_url)
        elif mime == "application/pdf" or f.filename.lower().endswith(".pdf"):
            pdf_text = extract_pdf_text(raw_bytes) or "[No extractable text found in PDF.]"
            content_blocks.append(
                {"type": "text", "text": f"\n[Attached PDF: {f.filename}]\n{pdf_text}"}
            )
            file_badges.append(f"📄 {f.filename}")
        else:
            text_body = raw_bytes.decode("utf-8", errors="replace")[:15000]
            content_blocks.append(
                {"type": "text", "text": f"\n[Attached File: {f.filename}]\n```\n{text_body}\n```"}
            )
            file_badges.append(f"📎 {f.filename}")

    prompt_text = user_text if user_text else "Please analyze the attached file(s)."
    content_blocks.insert(0, {"type": "text", "text": prompt_text})

    try:
        agent = get_agent(provider, model_name, user_email)
        config = {"configurable": {"thread_id": f"{user_email}::{chat_id}"}}
        result = agent.invoke({"messages": [HumanMessage(content=content_blocks)]}, config=config)
        reply = extract_text(result["messages"][-1].content)
        return jsonify({
            "reply": reply,
            "images": preview_images,
            "badges": file_badges,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 8000)), debug=True)