import os
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama

# ---------------- PATH SETUP ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "..", "db", "chroma_db")

# ---------------- APP INIT ----------------
app = FastAPI(title="SK Tech Forge AI Assistant")

# ---------------- LOAD VECTOR DB ----------------
embedding = OllamaEmbeddings(model="nomic-embed-text")

vector_db = Chroma(
    persist_directory=DB_PATH,
    embedding_function=embedding
)

llm = Ollama(model="llama3.2:3b")

# ---------------- DATA MODEL ----------------
class Query(BaseModel):
    question: str

# ---------------- CHAT API ----------------
@app.post("/chat")
def chat(query: Query):
    docs = vector_db.similarity_search(query.question, k=6)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a customer support assistant for SK Tech Forge.

Answer ONLY using the information given below.
If the answer is not present, say:
"Please contact SK Tech Forge directly for more details."

Information:
{context}

Question:
{query.question}

Answer:
"""

    answer = llm(prompt)
    return {"answer": answer}

# ---------------- SIMPLE CHAT UI ----------------
@app.get("/", response_class=HTMLResponse)
def home():
    return """
<!DOCTYPE html>
<html>
<head>
  <title>SK Tech Forge AI Assistant</title>

  <style>
    body {
      margin: 0;
      font-family: "Segoe UI", Arial, sans-serif;
      background: radial-gradient(circle at top, #0f172a, #020617);
      color: #e5e7eb;
    }

    #container {
      display: flex;
      flex-direction: column;
      height: 100vh;
      max-width: 900px;
      margin: auto;
    }

    header {
      padding: 18px;
      text-align: center;
      font-size: 22px;
      font-weight: 600;
      border-bottom: 1px solid #1e293b;
    }

    #chat {
      flex: 1;
      overflow-y: auto;
      padding: 24px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }

    .msg {
      max-width: 72%;
      padding: 14px 18px;
      border-radius: 16px;
      line-height: 1.6;
      animation: slideUp 0.25s ease-out;
      white-space: pre-line;
    }

    /* USER — RIGHT */
    .user {
      align-self: flex-end;
      background: linear-gradient(135deg, #1b4f9c, #2468c7);
      color: #ffffff;
      border-bottom-right-radius: 6px;
      box-shadow: 0 8px 18px rgba(36, 104, 199, 0.35);
    }

    /* BOT — LEFT */
    .bot {
      align-self: flex-start;
      background: linear-gradient(135deg, #0d2238, #163a5f);
      color: #e3f2fd;
      border-bottom-left-radius: 6px;
      box-shadow: 0 8px 18px rgba(15, 34, 56, 0.45);
    }

    /* Typing animation */
    .typing {
      font-style: italic;
      opacity: 0.9;
    }

    .dots::after {
      content: "";
      animation: dots 1.4s infinite;
    }

    @keyframes dots {
      0% { content: ""; }
      33% { content: "."; }
      66% { content: ".."; }
      100% { content: "..."; }
    }

    @keyframes slideUp {
      from {
        opacity: 0;
        transform: translateY(10px);
      }
      to {
        opacity: 1;
        transform: translateY(0);
      }
    }

    #inputArea {
      display: flex;
      padding: 18px;
      border-top: 1px solid #1e293b;
      background: #020617;
    }

    input {
      flex: 1;
      padding: 14px 16px;
      font-size: 16px;
      border-radius: 12px;
      border: none;
      outline: none;
      background: #020617;
      color: #ffffff;
    }

    input::placeholder {
      color: #94a3b8;
    }

    button {
      margin-left: 12px;
      padding: 14px 22px;
      font-size: 16px;
      border: none;
      border-radius: 12px;
      cursor: pointer;
      background: linear-gradient(135deg, #1b4f9c, #2468c7);
      color: white;
    }

    button:hover {
      opacity: 0.92;
    }
  </style>
</head>

<body>
<div id="container">
  <header>SK Tech Forge AI Assistant</header>

  <div id="chat"></div>

  <div id="inputArea">
    <input id="q" placeholder="Ask about internships, domains, address..." />
    <button onclick="send()">Send</button>
  </div>
</div>

<script>
const chat = document.getElementById("chat");
const input = document.getElementById("q");

input.addEventListener("keydown", e => {
  if (e.key === "Enter") send();
});

async function send() {
  const text = input.value.trim();
  if (!text) return;

  addMessage(text, "user");
  input.value = "";
  input.focus();

  const typing = addTyping();

  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: text })
    });

    const data = await res.json();
    typing.innerText = data.answer;
    typing.classList.remove("typing");
  } catch {
    typing.innerText = "Error getting response.";
  }
}

function addMessage(text, cls) {
  const div = document.createElement("div");
  div.className = "msg " + cls;
  div.innerText = text;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

function addTyping() {
  const div = document.createElement("div");
  div.className = "msg bot typing";
  div.innerHTML = "Typing<span class='dots'></span>";
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}
</script>
</body>
</html>
"""

