"""Groq API docs support bot - Streamlit chat UI.

A small support assistant for developers using the Groq API.
LangChain + Groq (openai/gpt-oss-120b), trimmed conversation memory,
streaming replies, and optional LangSmith tracing.

The look is a ChatGPT-style dark chat: near-black canvas, one centered
conversation column, a pinned rounded composer and a slim left sidebar.
All styling is plain CSS injected with st.markdown - no external assets.
"""

import os

import streamlit as st
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, trim_messages

SYSTEM_PROMPT = """You are a support assistant for developers using the Groq API.
- Role: friendly, precise technical support engineer.
- Be specific: answer in at most 4 sentences, with a code snippet only if asked.
- Format: short answer first, then one practical tip.
- Example: Q: "What does a 429 mean?" A: "You hit the rate limit. Wait and retry with exponential backoff. Tip: read the retry-after header."
- If you are not sure about a limit, price or setting, say "I'm not sure, check console.groq.com/docs". Never invent numbers."""

MODEL_NAME = "groq:openai/gpt-oss-120b"
MAX_MESSAGES = 11  # how many past turns get sent to the model

# --- secrets -> environment -------------------------------------------------
# On Streamlit Community Cloud the keys live in the app's Secrets box, not in
# the process environment, so copy them across before the model is created.
try:
    _secrets = st.secrets
except Exception:  # no secrets.toml when running locally
    _secrets = {}

for _key in ("GROQ_API_KEY", "LANGSMITH_API_KEY"):
    if _key in _secrets and not os.environ.get(_key):
        os.environ[_key] = str(_secrets[_key])

os.environ.setdefault("LANGSMITH_TRACING", str(_secrets.get("LANGSMITH_TRACING", "true")))
os.environ.setdefault("LANGSMITH_PROJECT", str(_secrets.get("LANGSMITH_PROJECT", "groq-docs-support")))

st.set_page_config(
    page_title="Groq API Support Bot",
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="auto",
)

THEME_CSS = """
<style>
:root {
  --bg: #212121;
  --bg-side: #171717;
  --bubble: #303030;
  --text: #ececec;
  --muted: #a6a6a6;
  --line: rgba(255, 255, 255, 0.10);
  --accent: #10a37f;
}

/* ---------- hide the Streamlit chrome ---------- */
#MainMenu, footer, [data-testid="stDecoration"],
[data-testid="stStatusWidget"], [data-testid="stAppDeployButton"] {display: none !important;}
[data-testid="stHeader"], [data-testid="stToolbar"] {background: transparent;}
[data-testid="stSidebarHeader"] {padding: 0.2rem 0.5rem 0 0.5rem; height: auto; min-height: 0;}
[data-testid="stLogoSpacer"] {height: 0 !important; min-height: 0 !important;}
[data-testid="stSidebarCollapseButton"] button span,
[data-testid="stExpandSidebarButton"] span {color: var(--muted) !important;}

/* ---------- canvas ---------- */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background: var(--bg) !important;
  color: var(--text);
}
[data-testid="stMainBlockContainer"], .block-container {
  max-width: 780px;
  padding-top: 2.4rem;
  padding-bottom: 7rem;
}
[data-testid="stAppViewContainer"] {font-size: 16px;}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
  background: var(--bg-side);
  border-right: 1px solid var(--line);
  width: 260px !important;
  min-width: 260px !important;
}
[data-testid="stSidebar"] > div {width: 260px !important;}
[data-testid="stSidebarUserContent"] {
  padding: 0.2rem 0.9rem 1rem 0.9rem;
  min-height: calc(100vh - 2.6rem);
  display: flex;
  flex-direction: column;
}
[data-testid="stSidebarUserContent"] > div {
  display: flex;
  flex-direction: column;
  flex: 1 1 auto;
}
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] {
  flex: 1 1 auto;
  gap: 0.75rem;
}
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:last-child {
  margin-top: auto;
}

.sb-brand {
  font-size: 1.02rem;
  font-weight: 600;
  letter-spacing: -0.01em;
  color: var(--text);
  padding: 0.15rem 0.35rem 0.9rem 0.35rem;
}
[data-testid="stSidebar"] .stButton > button {
  width: 100%;
  text-align: left;
  justify-content: flex-start;
  background: transparent;
  color: var(--text);
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 0.5rem 0.75rem;
  font-size: 0.9rem;
  box-shadow: none;
}
[data-testid="stSidebar"] .stButton > button:hover {
  background: rgba(255, 255, 255, 0.07);
  border-color: rgba(255, 255, 255, 0.18);
  color: var(--text);
}
.sb-model {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  font-size: 0.78rem;
  color: var(--muted);
  padding: 0.6rem 0.35rem;
  border-top: 1px solid var(--line);
}
.sb-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--accent);
  flex: 0 0 auto;
}
.sb-model span.name {color: #d4d4d4;}

/* ---------- empty state ---------- */
.hero {text-align: center; padding: 16vh 0 2.5rem 0;}
.hero h1 {
  font-size: 1.85rem;
  font-weight: 600;
  letter-spacing: -0.02em;
  color: var(--text);
  margin: 0 0 0.55rem 0;
}
.hero p {color: var(--muted); font-size: 0.98rem; margin: 0;}

/* ---------- conversation ---------- */
[data-testid="stChatMessage"] {
  background: transparent;
  padding: 0;
  gap: 0.9rem;
  margin-bottom: 1.5rem;
  align-items: flex-start;
}
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"] {
  width: 30px;
  height: 30px;
  min-width: 30px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  border: 1px solid var(--line);
  overflow: hidden;
  font-size: 0.9rem;
}
[data-testid="stChatMessageAvatarAssistant"] {background: #0d0d0d;}
[data-testid="stChatMessageAvatarAssistant"] span {color: #e8e8e8 !important;}
[data-testid="stChatMessageAvatarUser"] {background: var(--accent); border-color: transparent;}
[data-testid="stChatMessageAvatarUser"] span {color: #ffffff !important;}

[data-testid="stChatMessageContent"] {padding: 0; line-height: 1.6;}
[data-testid="stChatMessage"] [data-testid="stChatMessageContent"] {padding-top: 0.15rem;}
[data-testid="stChatMessageContent"] p {margin-bottom: 0.6rem;}
[data-testid="stChatMessageContent"] p:last-child {margin-bottom: 0;}
[data-testid="stChatMessageContent"] code {
  background: rgba(255, 255, 255, 0.09);
  color: #f0f0f0;
  padding: 0.12rem 0.35rem;
  border-radius: 5px;
  font-size: 0.88em;
}
[data-testid="stChatMessageContent"] pre {
  background: #0d0d0d !important;
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 0.9rem 1rem;
}
[data-testid="stChatMessageContent"] pre code {background: transparent; padding: 0;}

/* user: soft bubble on the right, avatar after it */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  flex-direction: row-reverse;
  justify-content: flex-start;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
  background: var(--bubble);
  border-radius: 18px;
  padding: 0.6rem 1rem;
  max-width: 75%;
  width: fit-content;
  flex: 0 1 auto;
  color: var(--text);
}

/* ---------- composer ---------- */
[data-testid="stBottom"] > div {background: transparent;}
[data-testid="stBottomBlockContainer"] {
  max-width: 780px;
  padding-bottom: 1.4rem;
  padding-top: 0.4rem;
  background: linear-gradient(180deg, rgba(33, 33, 33, 0) 0%, var(--bg) 45%);
}
[data-testid="stChatInput"] {
  border: 1px solid var(--line);
  border-radius: 26px;
  background: #2b2b2b;
  padding: 0.35rem 0.35rem 0.35rem 1.1rem;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.25);
}
[data-testid="stChatInput"]:focus-within {
  border-color: rgba(255, 255, 255, 0.28);
}
[data-testid="stChatInput"] > div {
  border: none !important;
  border-radius: inherit !important;
  background: transparent !important;
}
[data-testid="stChatInputTextArea"] {
  background: transparent !important;
  color: var(--text) !important;
  font-size: 0.97rem;
  caret-color: var(--text);
}
[data-testid="stChatInputTextArea"]::placeholder {color: #8e8e8e; opacity: 1;}
[data-testid="stChatInputSubmitButton"] {
  background: #ffffff !important;
  border: none !important;
  border-radius: 50% !important;
  width: 32px;
  height: 32px;
  min-height: 32px;
  display: flex;
  align-items: center;
  justify-content: center;
}
[data-testid="stChatInputSubmitButton"] svg {fill: #0d0d0d !important; color: #0d0d0d !important;}
[data-testid="stChatInputSubmitButton"]:disabled {background: #4a4a4a !important;}
[data-testid="stChatInputSubmitButton"]:disabled svg {fill: #1f1f1f !important;}

/* ---------- phone ---------- */
@media (max-width: 700px) {
  [data-testid="stMainBlockContainer"], .block-container {
    max-width: 100%;
    padding-left: 1rem;
    padding-right: 1rem;
    padding-top: 3.4rem;
  }
  [data-testid="stChatMessage"] {gap: 0.6rem; margin-bottom: 1.1rem;}
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
    max-width: 85%;
  }
  .hero {padding-top: 10vh;}
  .hero h1 {font-size: 1.5rem;}
  [data-testid="stBottomBlockContainer"] {
    max-width: 100%;
    padding-left: 0.8rem;
    padding-right: 0.8rem;
    padding-bottom: 0.9rem;
  }
}
</style>
"""

st.markdown(THEME_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_model():
    return init_chat_model(MODEL_NAME, temperature=0, max_tokens=1000)


def to_text(content):
    """Normalise message content: plain string, or a list of content blocks."""
    if isinstance(content, str):
        return content
    return " ".join(
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )


def trimmed(history):
    """System prompt + the last MAX_MESSAGES messages, starting on a human turn."""
    return [SystemMessage(content=SYSTEM_PROMPT)] + trim_messages(
        history,
        token_counter=len,
        max_tokens=MAX_MESSAGES,
        strategy="last",
        start_on="human",
    )


def stream_reply(history):
    for chunk in get_model().stream(trimmed(history)):
        text = to_text(chunk.content)
        if text:
            yield text


# --- sidebar ---------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sb-brand">Groq Docs Bot</div>', unsafe_allow_html=True)
    if st.button("+  New chat", use_container_width=True):
        st.session_state.history = []
        st.rerun()
    st.markdown(
        '<div class="sb-model"><span class="sb-dot"></span>'
        f'<span class="name">{MODEL_NAME.split(":", 1)[-1]}</span></div>',
        unsafe_allow_html=True,
    )

if "history" not in st.session_state:
    st.session_state.history = []

prompt = st.chat_input("Ask anything about the Groq API")
if prompt:
    st.session_state.history.append(HumanMessage(content=prompt))

if not st.session_state.history:
    st.markdown(
        '<div class="hero"><h1>Groq API support</h1>'
        "<p>Ask about rate limits, errors, models, pricing or SDK usage.</p></div>",
        unsafe_allow_html=True,
    )

for message in st.session_state.history:
    role = "user" if isinstance(message, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(to_text(message.content))

if prompt:
    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(stream_reply(st.session_state.history))
        except Exception as exc:  # missing key, bad key, network
            answer = ""
            st.error(f"Could not reach Groq: {exc}")

    if answer:
        st.session_state.history.append(AIMessage(content=answer))
