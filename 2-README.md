# Groq API Docs Support Bot

A support assistant for developers using the Groq API, built as a Streamlit chat app on top of LangChain and Groq. The interface is styled like ChatGPT: dark canvas, one centered conversation column, a pinned rounded composer and a slim left sidebar.

![Chat with the bot](screenshot.png)

## What it does

- Answers questions about the Groq API: rate limits, error codes, models, SDK usage.
- Streams the reply token by token into the chat, so the answer appears as it is written.
- Remembers the conversation. The last 11 messages are sent with each question, so it can follow up ("and how do I fix that?") without you repeating yourself.
- Says "I'm not sure, check console.groq.com/docs" instead of inventing limits or prices.
- Shows the model name at the bottom of the sidebar and has a **New chat** button that resets the conversation.

## Stack

| Piece | Choice |
| --- | --- |
| UI | Streamlit (`st.chat_message`, `st.chat_input`, `st.write_stream`) |
| Orchestration | LangChain `init_chat_model` + `trim_messages` |
| Model | `groq:openai/gpt-oss-120b` |
| Tracing | LangSmith (optional, env driven) |

## Files

- `streamlit_app.py` - the whole app: system prompt, model, memory trimming, chat UI and the CSS theme.
- `.streamlit/config.toml` - dark theme base, minimal toolbar (hides the Deploy button and dev menu).
- `requirements.txt` - `streamlit`, `langchain`, `langchain-groq`.

## Run locally

```bash
pip install -r requirements.txt
export GROQ_API_KEY="your-key"          # from console.groq.com/keys
streamlit run streamlit_app.py
```

Optional tracing:

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY="your-langsmith-key"
export LANGSMITH_PROJECT=groq-docs-support
```

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to share.streamlit.io, sign in with GitHub, and pick this repo with `streamlit_app.py` as the entry point.
3. In **Advanced settings -> Secrets**, paste:

```toml
GROQ_API_KEY = "your-key"
LANGSMITH_API_KEY = "your-langsmith-key"
LANGSMITH_TRACING = "true"
LANGSMITH_PROJECT = "groq-docs-support"
```

4. Deploy. The app reads those secrets into environment variables at startup, so no key ever lives in the code.

## How memory works

Each turn the app rebuilds the prompt as:

```
SystemMessage(system prompt) + trim_messages(history, token_counter=len, max_tokens=11, strategy="last", start_on="human")
```

So the system prompt always survives, and only the most recent turns are paid for. Starting a new chat empties the history and the next question starts fresh.
