const MODEL_OPTIONS = {
  google_genai: ["gemini-3.5-flash-lite", "gemini-3.8-flash"],
  ollama: ["llama3.2-vision", "gemma4", "llama3.2"],
  openai: ["gpt-4o-mini", "gpt-4o"],
  anthropic: ["claude-sonnet-4-5", "claude-haiku-4-5"],
};

let activeChat = "general-chat";
let selectedFiles = [];

const providerSelect = document.getElementById("provider-select");
const modelSelect = document.getElementById("model-select");
const chatList = document.getElementById("chat-list");
const messagesContainer = document.getElementById("messages-container");
const promptInput = document.getElementById("prompt-input");
const fileInput = document.getElementById("file-input");
const attachmentPreview = document.getElementById("attachment-preview");
const sendBtn = document.getElementById("send-btn");

function populateModels() {
  const models = MODEL_OPTIONS[providerSelect.value] || [];
  modelSelect.innerHTML = models.map((m) => `<option value="${m}">${m}</option>`).join("");
}

function appendMessage(role, content, images = [], badges = []) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;

  images.forEach((src) => {
    const img = document.createElement("img");
    img.src = src;
    div.appendChild(img);
  });

  if (badges.length) {
    const badgeEl = document.createElement("div");
    badgeEl.style.marginBottom = "6px";
    badgeEl.style.fontSize = "0.85rem";
    badgeEl.textContent = badges.join("  ");
    div.appendChild(badgeEl);
  }

  if (content) {
    const body = document.createElement("div");
    body.innerHTML = role === "assistant" ? marked.parse(content) : content.replace(/\n/g, "<br>");
    div.appendChild(body);
  }

  messagesContainer.appendChild(div);
  messagesContainer.scrollTop = messagesContainer.scrollHeight;
  return div;
}

async function loadChats() {
  const res = await fetch("/api/chats");
  const data = await res.json();
  const chats = data.chats.includes(activeChat) ? data.chats : [activeChat, ...data.chats];

  chatList.innerHTML = "";
  chats.forEach((cid) => {
    const li = document.createElement("li");
    li.textContent = cid;
    if (cid === activeChat) li.classList.add("active");
    li.onclick = () => switchChat(cid);
    chatList.appendChild(li);
  });
}

async function switchChat(cid) {
  activeChat = cid;
  document.getElementById("active-chat-title").textContent = cid;
  await loadChats();

  const params = new URLSearchParams({
    provider: providerSelect.value,
    model: modelSelect.value,
  });
  const res = await fetch(`/api/history/${encodeURIComponent(cid)}?${params}`);
  const data = await res.json();

  messagesContainer.innerHTML = "";
  (data.messages || []).forEach((m) => appendMessage(m.role, m.content, m.images));
}

fileInput.addEventListener("change", () => {
  selectedFiles = Array.from(fileInput.files);
  attachmentPreview.innerHTML = selectedFiles
    .map((f) => `<span class="chip">📎 ${f.name}</span>`)
    .join("");
});

document.getElementById("chat-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = promptInput.value.trim();
  if (!text && selectedFiles.length === 0) return;

  const formData = new FormData();
  formData.append("chat_id", activeChat);
  formData.append("provider", providerSelect.value);
  formData.append("model", modelSelect.value);
  formData.append("message", text);
  selectedFiles.forEach((f) => formData.append("files", f));

  const localBadges = selectedFiles.map((f) => `📎 ${f.name}`);
  appendMessage("user", text, [], localBadges);

  promptInput.value = "";
  fileInput.value = "";
  selectedFiles = [];
  attachmentPreview.innerHTML = "";
  sendBtn.disabled = true;

  const thinkingEl = appendMessage("assistant", "_Thinking..._");

  try {
    const res = await fetch("/api/chat", { method: "POST", body: formData });
    const data = await res.json();
    thinkingEl.remove();

    if (data.error) {
      appendMessage("assistant", `**Error:** ${data.error}`);
    } else {
      appendMessage("assistant", data.reply);
      await loadChats();
    }
  } catch (err) {
    thinkingEl.remove();
    appendMessage("assistant", `**Network Error:** ${err.message}`);
  } finally {
    sendBtn.disabled = false;
  }
});

promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    document.getElementById("chat-form").requestSubmit();
  }
});

document.getElementById("new-chat-btn").onclick = () => {
  const newId = "chat-" + Math.random().toString(36).substring(2, 8);
  switchChat(newId);
};

document.getElementById("toggle-sidebar-btn").onclick = () => {
  document.getElementById("sidebar").classList.toggle("collapsed");
};

document.getElementById("switch-user-btn").onclick = async () => {
  const email = document.getElementById("user-email-input").value.trim();
  if (!email) return;
  await fetch("/api/user", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email }),
  });
  switchChat("general-chat");
};

providerSelect.addEventListener("change", populateModels);

// Initialize
populateModels();
switchChat("general-chat");