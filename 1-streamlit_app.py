"""Groq API docs support bot - Streamlit chat UI.

A small support assistant for developers using the Groq API.
LangChain + Groq (openai/gpt-oss-120b), trimmed conversation memory,
streaming replies, and optional LangSmith tracing.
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

st.set_page_config(page_title="Groq API Support Bot", page_icon="💬")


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
    st.subheader("Groq API Support Bot")
    st.caption("Model")
    st.code(MODEL_NAME, language=None)
    st.caption(f"Memory: last {MAX_MESSAGES} messages")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.history = []
        st.rerun()

st.title("Groq API support")
st.caption("Ask about rate limits, errors, models, pricing or SDK usage.")

if "history" not in st.session_state:
    st.session_state.history = []

for message in st.session_state.history:
    role = "user" if isinstance(message, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(to_text(message.content))

if prompt := st.chat_input("Ask a question about the Groq API"):
    st.session_state.history.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(stream_reply(st.session_state.history))
        except Exception as exc:  # missing key, bad key, network
            answer = ""
            st.error(f"Could not reach Groq: {exc}")

    if answer:
        st.session_state.history.append(AIMessage(content=answer))
